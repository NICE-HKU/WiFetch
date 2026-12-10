"""Run live inference on a shared wireless link."""

from __future__ import annotations

import asyncio

import json

import time

from pathlib import Path

import numpy as np

from transport.common.backend import make_backend

from transport.common.slots import DrainConfig, SlotAllocator

from transport.harness.metrics import MetricsLog, _write_csv

from .channel import MeasuredChannelMixin

from .remote import CONFIG, Clients

def create_host(allocator):
    from transport.t1.host import T1Host
    return T1Host(allocator, (CONFIG['host'], CONFIG['ports']['t1']), stall_margin=.02)

async def ready(host,clients,n=3):
    await asyncio.to_thread(clients.start)
    start=time.perf_counter()
    while len(host.sources_ready())<n:
        host.poll_events()
        if time.perf_counter()-start>35:
            raise RuntimeError(f'Only {sorted(host.sources_ready())} connected; expected {n} sources')
        await asyncio.sleep(.05)
    await asyncio.sleep(.3)
    host.poll_events()

async def cleanup(host,clients,allocator,metrics=None):
    if metrics: metrics.close()
    await host.stop()
    allocator.quiesce_all(2.)
    allocator.close()
    await asyncio.to_thread(clients.stop)

def save_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,default=float),encoding='utf-8')

def measure_executor(ex,inst,recs,manifest):
    from transport.live.executor import Job
    task=inst.tasks[0];view=task.views[0]
    data=Path(manifest[view.vid]).read_bytes()
    samples=[]
    for _ in range(8):
        ex.set_records({-1:recs[task.tid]})
        ex.submit(Job('stage',-1,view.vid,'UAV1',data))
        ex.submit(Job('answer',-1,labels=['UAV1'],idx=(1,)))
        if not ex.wait_idle(60):raise RuntimeError('GPU warmup timed out')
        rs=ex.poll()
        if any(r.error for r in rs):raise RuntimeError(str([r.error for r in rs if r.error]))
        samples.append({r.kind:r.t_end-r.t_start for r in rs})
    ex.reset()
    return dict(g=float(np.median([r['stage'] for r in samples[2:]])),
                h=float(np.median([r['answer'] for r in samples[2:]])),samples=samples)

async def live_run(ex,kind,cond,method,seed,duration,out,timing,instance=None,radio=None,input_dir=None):
    from transport.live.engine import LiveEngine
    from transport.live.workload import make_instance,task_records,build_manifest,describe,selected_pools
    from transport.live.schedulers import make_scheduler
    from transport.live.measurements import task_rows,summarize
    from sim.wrsim.real_workload import load_pools,warm_start_gpu_price,warm_start_memory_price,warm_start_price
    class OTALiveEngine(MeasuredChannelMixin,LiveEngine):pass
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    prefix=f'live_{cond}_{method}_{kind}_s{seed}'
    from .workload import live_instance,input_records
    inst,cfg=live_instance(cond,seed,duration) if instance is None else instance
    cfg.g,cfg.h=timing['g'],timing['h']
    inst.meta['g'],inst.meta['h']=cfg.g,cfg.h
    inst.mbar=cfg.mbar=min(cfg.mbar,timing['mbar_A']) if not cfg.semantic_classes else cfg.mbar
    for task in inst.tasks:
        task.g=[cfg.g]*task.m;task.h=cfg.h
        task.answer_step.h0=cfg.h
    pools=selected_pools(cfg)
    nominal=inst.meta.get('nominal_rates_Bps',{s:c.mean_rate() for s,c in inst.channels.items()})
    inv_rate=float(np.mean([1/r for r in nominal.values()]))
    lam=inst.meta['lam_arr']
    inst.meta['lam0']=warm_start_price(pools,cfg,inv_rate,lam)
    inst.meta['lam_floor']=inst.meta['lam0']
    inst.meta['mu0']=warm_start_memory_price(pools,cfg,cfg.g,cfg.h,inv_rate,lam,cfg.kappa_st or 29e6,cfg.mbar)
    inst.meta['nu0']=warm_start_gpu_price(pools,cfg,cfg.g,cfg.h,lam)
    recs=task_records(inst);manifest=build_manifest(inst,recs)
    inputs=input_records(inst,recs,manifest)
    input_path=Path(input_dir or out)/f'inputs_{cond}_s{seed}.json'
    if input_path.exists():
        if json.loads(input_path.read_text(encoding='utf-8')) != inputs:
            raise RuntimeError(f'{input_path}: paired inputs differ')
    else:
        save_json(input_path,inputs)
    ex.set_records(recs)
    allocator=SlotAllocator(make_backend('cuda',128,128*1024),DrainConfig())
    inst.delta_g=allocator.drain.delta_g if hasattr(allocator,'drain') else .25
    host=create_host(allocator)
    source_map={v.vid:v.source for task in inst.tasks for v in task.views}
    clients=Clients(CONFIG['ports'][kind],out/(prefix+'_clients'),
                    {vid:(source_map[vid],path) for vid,path in manifest.items()})
    metrics=None;summary=None
    try:
        if radio: await asyncio.to_thread(radio.prepare)
        await host.start();await ready(host,clients)
        metrics=MetricsLog(time.perf_counter())
        scheduler,exec_mode=make_scheduler(method,inst,cfg,seed)
        eng=OTALiveEngine(inst,scheduler,host,metrics,ex,mbar=inst.mbar,exec_mode=exec_mode,quantum=10,seed=seed)
        eng.init_feedback()
        eng.measured_timing=True
        eng.nu_floor_fn=lambda g,h:warm_start_gpu_price(pools,cfg,g,h,lam)
        def on_start(wall):
            metrics.t0=eng.t0
            if radio:radio.start(wall)
        eng.on_t0=on_start
        await eng.run_live()
        rows=task_rows(eng,inst)
        summary=summarize(rows,eng,scheduler,host,metrics,allocator,eng.run_wall)
        from .delivery import percentiles
        summary.update(percentiles('task_completion_ms',[(r['answer_time']-r['arrival'])*1000 for r in rows if r['answered'] and r['answer_time']!='']))
        summary['task_completion_fraction']=sum(r['answered'] for r in rows)/max(1,len(rows))
        summary.update(cond=cond,method=method,seed=seed,transport=kind,duration_s=duration,
            channel=inst.meta.get('channel','measured_wifi'),timing='measured',g_est=eng.g_est,h_est=eng.h_est,
            mbar_mb=inst.mbar/1e6,initial_g=cfg.g,initial_h=cfg.h,
            actual_required_wireless_load=lam*inst.meta['pool']['mean_req_bytes']*inv_rate,
            target_required_wireless_load=cfg.load,n_sources=3,pool_tasks=550,
            nominal_workload_load=cfg.load,
            calibrated_rates_Bps={str(s):r for s,r in nominal.items()},
            task_arrival_rate=lam,source='live')
        if radio:
            summary.update(radio_condition=radio.condition,offered_gpu_load=inst.meta['gpu_occupancy'])
        summary['offered_required_bytes_by_source']={str(s):sum(v.size for t in inst.tasks for v in t.views if v.source==s and v.required) for s in inst.channels}
        summary['offered_candidate_bytes_by_source']={str(s):sum(v.size for t in inst.tasks for v in t.views if v.source==s) for s in inst.channels}
        tx=metrics.summary(kind,'live',eng.run_wall,host.grant_records(),host.bytes_received(),host.stats())
        metrics.write(str(out),prefix+'_transport',host.grant_records(),tx)
        summary['valid']=bool(summary['g_ms_n'] and summary['h_ms_n'] and
            not summary['job_errors'] and not tx['m_mismatch_epochs'] and not tx['n_quarantined'] and not tx['drain_violations'])
        _write_csv(str(out/(prefix+'_tasks.csv')),rows)
        _write_csv(str(out/(prefix+'_jobs.csv')),eng.job_rows)
        _write_csv(str(out/(prefix+'_epochs.csv')),metrics.epochs)
        _write_csv(str(out/(prefix+'_channel.csv')),eng.feedback.trace)
        save_json(out/(prefix+'_summary.json'),summary)
        print(prefix,json.dumps({k:summary.get(k) for k in ('valid','dca','wutil','g_ms_p50','h_ms_p50','gpu_busy')}),flush=True)
        if not summary['valid']:raise RuntimeError(f'{prefix}: invalid live run')
        return summary
    finally:
        try:
            await cleanup(host,clients,allocator,metrics)
            ex.reset()
        finally:
            if radio:
                execution=await asyncio.to_thread(radio.stop)
                if summary is not None:
                    summary['radio_valid']=execution['valid']
                    summary['valid']=summary['valid'] and execution['valid']
                    save_json(out/(prefix+'_summary.json'),summary)
                if not execution['valid']:
                    raise RuntimeError(f'{prefix}: PHY execution invalid: {execution["issues"]}')
