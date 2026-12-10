"""Fixed live inputs at a calibrated offered service load."""
import numpy as np

from transport.live.workload import make_instance
from .channel import calibrated_channels


def arrival_rate(target_load, mean_required_bytes, channels):
    inverse_rate = float(np.mean([1 / c.mean_rate() for c in channels.values()]))
    return target_load / (mean_required_bytes * inverse_rate)


def live_instance(cond, seed, duration):
    probe, _ = make_instance(cond, seed, 1)
    calibrated_channels(probe)
    lam = arrival_rate(1.2, probe.meta['pool']['mean_req_bytes'], probe.channels)
    span=duration+max(10.,duration*.25)
    inst, cfg = make_instance(cond, seed, span, lam_arr=lam)
    while inst.tasks[-1].arrival < duration:
        span*=2
        inst,cfg=make_instance(cond,seed,span,lam_arr=lam)
    inst.tasks=[t for t in inst.tasks if t.arrival<duration]
    cfg.n_tasks=len(inst.tasks)
    inst.n_slots=int(np.ceil((max(t.deadline for t in inst.tasks)+cfg.tail_slots*inst.delta)/inst.delta))+1
    inst.paths={s:path[:inst.n_slots] for s,path in inst.paths.items()}
    calibrated_channels(inst)
    inverse_rate = float(np.mean([1 / c.mean_rate() for c in inst.channels.values()]))
    inst.meta['load_eff'] = inst.meta['lam_arr'] * inst.meta['pool']['mean_req_bytes'] * inverse_rate
    inst.meta['arrival_window_s']=duration
    return inst, cfg


def input_records(inst, recs, manifest):
    return [dict(tid=t.tid, question_id=t.meta['id'], arrival=t.arrival, deadline=t.deadline,
                 value=t.meta.get('value', 1.), question=recs[t.tid],
                 views=[dict(vid=v.vid, source=v.source, bytes=v.size, image=manifest[v.vid]) for v in t.views])
            for t in inst.tasks]


def phy_instance(cond,seed,duration,profile,timing):
    """Build one immutable workload using the baseline PHY service budget."""
    from sim.wrsim.channel import MarkovChannel
    from .remote import CONFIG
    probe,probe_cfg=make_instance(cond,seed,1)
    nominal={s:profile['nominal_rates_Bps'][d['name']]
             for d in CONFIG['devices'] for s in d['sources']}
    channels={s:MarkovChannel.constant(r,.01) for s,r in nominal.items()}
    load=probe_cfg.load
    lam=arrival_rate(load,probe.meta['pool']['mean_req_bytes'],channels)
    span=duration+max(10.,duration*.25)
    inst,cfg=make_instance(cond,seed,span,lam_arr=lam)
    while inst.tasks[-1].arrival<duration:
        span*=2
        inst,cfg=make_instance(cond,seed,span,lam_arr=lam)
    inst.tasks=[t for t in inst.tasks if t.arrival<duration]
    cfg.n_tasks=len(inst.tasks)
    cfg.g,cfg.h=timing['g'],timing['h']
    if not cfg.semantic_classes:
        cfg.mbar=timing['mbar_A']
    inst.mbar=cfg.mbar
    for task in inst.tasks:
        task.g=[cfg.g]*task.m
        task.h=task.answer_step.h0=cfg.h
        if not cfg.semantic_classes:
            air=sum(v.size/nominal[v.source] for v in task.views)
            task.deadline=task.arrival+cfg.slack*(air+task.m*cfg.g+cfg.h)
    inst.n_slots=int(np.ceil((max(t.deadline for t in inst.tasks)+cfg.tail_slots*inst.delta)/inst.delta))+1
    for d in CONFIG['devices']:
        ch=profile['devices'][d['name']][str(inst.delta)]
        for s in d['sources']:
            inst.channels[s]=MarkovChannel(ch['rates_Bps'],np.array(ch['P']),inst.delta,d['name'])
            inst.paths[s]=np.zeros(inst.n_slots,dtype=int)
    inst.meta.update(channel='controlled_phy',g=cfg.g,h=cfg.h,arrival_window_s=duration,
                     nominal_rates_Bps=nominal,load_eff=load,
                     gpu_occupancy=lam*(probe.meta['pool']['mean_req']*cfg.g+cfg.h))
    return inst,cfg
