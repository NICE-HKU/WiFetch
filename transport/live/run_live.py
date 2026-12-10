"""Controlled uplink and live Qwen3-VL-8B inference with twelve logical sources.

The host runs the scheduler and loads one model for the batch. The link emulator
and the sources each run in a separate process.

  python -m transport.live.run_live --cond App256_20 App8000_20 --seeds 0-4 --duration 150

Per run (prefix live_<cond>_<method>_<transport>_s<seed>) under transport/results/live/:
  _tasks.csv    one row per task: class, value, arrival, deadline, answer time, on time, views used, the model's
                answer and correctness, the E0 table's u for the same used set
  _jobs.csv     one row per GPU job (stage / answer): dispatch, start, end, duration, decode / encode / prefill split
  _epochs.csv   per slot: epoch time, overrun, active tasks, memory (engine / allocator), prices, consistency flag
  _summary.json the run's figures (DCA, weighted utility, per-class on-time, g / h distributions, GPU busy, transport)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import socket
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np

from ..common.backend import make_backend
from ..common.slots import DrainConfig, SlotAllocator
from ..common.timing import raise_timer_resolution
from ..harness.metrics import MetricsLog
from .engine import LiveEngine
from .executor import Job, RemoteExecutor
from .schedulers import METHODS, make_scheduler
from .sim_predict import parse_ints, timeline
from .workload import DEFAULT_CACHE, GROUP, build_manifest, describe, make_instance, relay_schedule, task_records

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "transport", "results")
LIVE = os.path.join(RESULTS, "live")
HOST_PORT = {"t1": 31000, "quic_paced": 31300}
CLIENT_MOD = {"t1": "transport.t1.client", "quic_paced": "transport.quic_baseline.paced_client"}
RELAY_PORT = 31100
PORT_BASE = 32000
SLOT_BYTES = 128 * 1024           # >= the largest 448 px view (100.7 kB)
N_SLOTS = 128                     # pinned staging pool (16 MB); never the binding constraint


def _spawn(args, log_path):
    f = open(log_path, "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "-m"] + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    p._log = f
    return p


def _relay_ctrl(msg: dict, timeout=1.0, port: int = RELAY_PORT):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        s.sendto(json.dumps(msg).encode(), ("127.0.0.1", port + 1))
        data, _ = s.recvfrom(65536)
        return json.loads(data.decode())
    except Exception:
        return None
    finally:
        s.close()


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else math.nan


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def warmup(ex: RemoteExecutor, recs: Dict[int, dict], man: Dict[int, str], inst):
    """One stage + answer on the first task (kernels, allocator, tokenizer caches), then reset."""
    k = inst.tasks[0]
    ex.set_records({-1: recs[k.tid]})
    with open(man[k.views[0].vid], "rb") as f:
        data = f.read()
    for _ in range(2):
        ex.submit(Job("stage", -1, k.views[0].vid, "UAV1", data))
        ex.submit(Job("answer", -1, labels=["UAV1"], idx=(1,)))
        ex.wait_idle(60)
    ex.poll()
    ex.set_records(recs)


def task_rows(eng: LiveEngine, inst) -> List[dict]:
    rows = []
    for k in inst.tasks:
        tr = eng.runs.get(k.tid)
        vm = float(k.meta.get("value", 1.0))
        a = eng.answers.get(k.tid, {})
        on_time = int(bool(tr is not None and tr.on_time and tr.n_used > 0))
        correct = int(a.get("correct", 0)) if on_time else 0
        rows.append(dict(tid=k.tid, type=k.meta["type"], group=GROUP.get(k.meta["type"], ""),
                         fanin=int(k.meta.get("fanin_src") == "realfanin"), value=vm, id=k.meta["id"], m=k.m,
                         arrival=round(k.arrival, 4), deadline=round(k.deadline, 4),
                         answer_time=round(tr.answer_time, 4) if tr is not None and tr.answer_time is not None else "",
                         answered=int(bool(a)), on_time=on_time, n_used=int(tr.n_used) if tr is not None else 0,
                         used=a.get("used", ""), pred=a.get("pred", ""), correct_model=int(a.get("correct", 0)) if a else "",
                         timely_correct=correct, u=vm * correct, u_table=a.get("u_table", "") if a else "",
                         u_table_timely=(a.get("u_table", 0.0) if on_time else 0.0), late_ms=a.get("late_ms", ""),
                         terminated_by=tr.terminated_by if tr is not None else "not_arrived",
                         fallback=int(tr.fallback) if tr is not None else 0, revoked=tr.n_revoked if tr is not None else 0,
                         **({k2: v2 for k2, v2 in timeline(tr, k).items() if k2 not in ("terminated_by",)} if tr is not None else {})))
    return rows


def summarize(rows: List[dict], eng: LiveEngine, sch, host, metrics: MetricsLog, alloc, wall: float) -> dict:
    n = max(len(rows), 1)
    s = dict(n_tasks=len(rows), dca=sum(r["timely_correct"] for r in rows) / n, wutil=sum(r["u"] for r in rows) / n,
             ontime=sum(r["on_time"] for r in rows) / n,
             dca_table=sum(float(r["u_table_timely"]) for r in rows) / n,
             wutil_table=sum(float(r["u_table_timely"]) * r["value"] for r in rows) / n,
             model_vs_table=float(np.mean([r["correct_model"] - float(r["u_table"]) for r in rows if r["answered"]]))
             if any(r["answered"] for r in rows) else math.nan,
             views=float(np.mean([r["n_used"] for r in rows if r["on_time"]])) if any(r["on_time"] for r in rows) else math.nan,
             late_answers=sum(1 for r in rows if r["answered"] and not r["on_time"]))
    for g in ("safety", "fan-in", "background"):
        rs = [r for r in rows if r["group"] == g]
        if rs:
            s[f"ontime_{g}"] = sum(r["on_time"] for r in rs) / len(rs)
            s[f"dca_{g}"] = sum(r["timely_correct"] for r in rs) / len(rs)
            s[f"n_{g}"] = len(rs)
    st = [j["dur_ms"] for j in eng.job_rows if j["kind"] == "stage" and not j["error"]]
    an = [j["dur_ms"] for j in eng.job_rows if j["kind"] == "answer" and not j["error"]]
    for name, x in (("g_ms", st), ("h_ms", an)):
        s[f"{name}_mean"] = float(np.mean(x)) if x else math.nan
        for q in (5, 50, 95, 99):
            s[f"{name}_p{q}"] = _pct(x, q)
        s[f"{name}_n"] = len(x)
    for part in ("decode_ms", "encode_ms", "prefill_ms"):
        x = [j[part] for j in eng.job_rows if j["kind"] == "stage" and not j["error"]]
        s[f"stage_{part}_p50"] = _pct(x, 50)
    s["dispatch_gap_ms_p50"] = 1e3 * _pct(eng.dispatch_gaps, 50)
    s["dispatch_gap_ms_p95"] = 1e3 * _pct(eng.dispatch_gaps, 95)
    s["gpu_busy"] = eng.gpu_real_busy / wall if wall > 0 else math.nan
    s["gpu_dropped"] = eng.gpu_dropped
    s["gpu_late"] = eng.gpu_late
    s["job_errors"] = eng.n_job_errors
    s["pool_refusals"] = eng.n_pool_refusals
    s["regrants"] = eng.n_regrants
    s["sched_on_start_s"] = getattr(eng, "on_start_s", math.nan)
    s["dup_segments"] = host.allocator.rejected.get("dup", 0) + host.allocator.rejected.get("state", 0)
    s["mem_peak_frac"] = eng.mem_peak / eng.inst.mbar
    ep = eng.epoch_ms
    s.update(n_epochs=len(ep), epoch_ms_mean=float(np.mean(ep)) if ep else math.nan, epoch_ms_p95=_pct(ep, 95),
             epoch_ms_max=float(max(ep)) if ep else math.nan, overruns=eng.n_overruns, skipped_slots=eng.n_skipped,
             run_wall_s=wall)
    em = eng.metrics()
    s.update(waf=em.waf, revoked=em.revoked, terminated_early=em.terminated_early, fallbacks=em.fallbacks,
             lam_mean=float(em.extra.get("lam_mean", 0.0)), mu_mean=float(em.extra.get("mu_mean", 0.0)),
             nu_mean=float(em.extra.get("nu_mean", 0.0)))
    ts = metrics.summary("t1", "live", wall, host.grant_records(), host.bytes_received(), host.stats(), engine_metrics=None)
    for k in ("n_commits", "n_cancels", "lag_ms_p50", "lag_ms_p90", "vis_ms_p50", "vis_ms_p90", "c2r_ms_p50", "c2r_ms_max",
              "n_forced", "n_quarantined", "drain_violations", "late_segments", "m_mismatch_epochs", "gpu_idle_frac",
              "gpu_util_mean", "realized_ratio_mean", "in_window_ratio_mean", "bytes_rx", "rx_cpu_s_per_GB"):
        if k in ts:
            s[f"tx_{k}"] = ts[k]
    return s


async def one_run(ex: RemoteExecutor, cond: str, seed: int, method: str, transport: str, a, k: int = 0) -> dict:
    # ports rotate between runs (a closed socket's port is not always free again at once on Windows)
    host_port = HOST_PORT[transport] + 2 * (k % 20)
    relay_port = RELAY_PORT + 2 * (k % 20) + 40
    port_base = PORT_BASE + 16 * (k % 20)
    os.makedirs(LIVE, exist_ok=True)
    logs = os.path.join(LIVE, "logs")
    os.makedirs(logs, exist_ok=True)
    prefix = f"live_{cond}_{method}_{transport}_s{seed}{a.tag}"
    inst, cfg = make_instance(cond, seed, a.duration, a.delta, a.H)
    recs = task_records(inst)
    man = build_manifest(inst, recs, DEFAULT_CACHE)
    d = describe(inst, cfg)
    print(f"[run] {prefix}: {d['n_tasks']} tasks over {d['last_arrival']:.0f}s, rho_w {d['rho_wireless']:.2f}, "
          f"rho_gpu {d['rho_gpu']:.2f}, M-bar {d['mbar_mb']:.0f} MB, classes {d['classes']}", flush=True)
    run_dir = DEFAULT_CACHE / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    sched_path = str(run_dir / f"{prefix}_schedule.json")
    man_path = str(run_dir / f"{prefix}_manifest.json")
    with open(sched_path, "w", encoding="utf-8") as f:
        json.dump(relay_schedule(inst), f)
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in man.items()}, f)

    warmup(ex, recs, man, inst)
    drain = DrainConfig(0.05, 0.05, 0.15)
    be = make_backend("cuda", N_SLOTS, SLOT_BYTES)
    alloc = SlotAllocator(be, drain)
    if transport == "t1":
        from ..t1.host import T1Host
        host = T1Host(alloc, ("127.0.0.1", host_port), stall_margin=0.02)
    else:
        from ..quic_baseline.paced_host import PacedQuicHost
        host = PacedQuicHost(alloc, ("127.0.0.1", host_port))
    await host.start()
    procs = [_spawn(["transport.netem.relay", "--listen", str(relay_port), "--host", f"127.0.0.1:{host_port}",
                     "--schedule", sched_path, "--delay", str(a.relay_delay), "--queue-ms", "100", "--loss", "0",
                     "--port-base", str(port_base)], os.path.join(logs, f"{prefix}_relay.log"))]
    await asyncio.sleep(0.5)
    procs.append(_spawn([CLIENT_MOD[transport], "--sources", f"0-{len(inst.channels) - 1}", "--host", f"127.0.0.1:{relay_port}",
                         "--port-base", str(port_base), "--manifest", man_path], os.path.join(logs, f"{prefix}_clients.log")))
    t_wait = time.perf_counter()
    while len(host.sources_ready()) < len(inst.channels):
        host.poll_events()
        await asyncio.sleep(0.05)
        if time.perf_counter() - t_wait > 30:
            raise RuntimeError(f"only {len(host.sources_ready())} sources connected")
    await asyncio.sleep(0.5)
    host.poll_events()
    metrics = MetricsLog(time.perf_counter())
    sch, exec_mode = make_scheduler(method, inst, cfg, seed)
    eng = LiveEngine(inst, sch, host, metrics, ex, mbar=inst.mbar, exec_mode=exec_mode, quantum=a.quantum, seed=seed)
    if a.timing == "measured":
        from sim.wrsim.real_workload import load_pools, warm_start_gpu_price
        pools = load_pools(cfg.results_dir, cfg.uhat, cfg.min_group)
        pools = dict(pools, synth=pools["realfanin"])
        lam = inst.meta["lam_arr"]
        eng.measured_timing = True
        eng.nu_floor_fn = lambda g, h: warm_start_gpu_price(pools, cfg, g, h, lam)
    def _start(t0_wall):
        metrics.t0 = eng.t0
        _relay_ctrl({"m": "START", "t0": t0_wall}, port=relay_port)
    eng.on_t0 = _start
    metrics.t0 = time.perf_counter()
    await eng.run_live()
    wall = eng.run_wall
    relay_stats = _relay_ctrl({"m": "STATS"}, port=relay_port) or {}
    rows = task_rows(eng, inst)
    summ = summarize(rows, eng, sch, host, metrics, alloc, wall)
    summ.update(cond=cond, seed=seed, method=method, transport=transport, source="live", tag=a.tag,
                **{k: v for k, v in d.items() if k not in ("cfg", "classes")})
    summ["timing"] = a.timing
    summ["g_est"], summ["h_est"] = eng.g_est, eng.h_est
    summ["nu_floor_final"] = eng.timing_trace[-1][3] if eng.timing_trace else math.nan
    summ["n_timing_updates"] = len(eng.timing_trace)
    summ["relay_drop"] = sum(v.get("drop", 0) for v in relay_stats.values())
    summ["relay_n_out"] = sum(v.get("n_out", 0) for v in relay_stats.values())
    try:
        import psutil
        summ["host_rss_gb"] = psutil.Process().memory_info().rss / 2 ** 30
    except Exception:
        pass
    _write_csv(os.path.join(LIVE, f"{prefix}_tasks.csv"), rows)
    _write_csv(os.path.join(LIVE, f"{prefix}_jobs.csv"), eng.job_rows)
    _write_csv(os.path.join(LIVE, f"{prefix}_epochs.csv"), metrics.epochs)
    if a.debug:
        _write_csv(os.path.join(LIVE, f"{prefix}_grants.csv"), metrics.grant_rows(host.grant_records()))
        _write_csv(os.path.join(LIVE, f"{prefix}_commits.csv"), metrics.commits)
        _write_csv(os.path.join(LIVE, f"{prefix}_cancels.csv"), metrics.cancels)
    with open(os.path.join(LIVE, f"{prefix}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, default=float)
    metrics.close()
    await host.stop()
    await asyncio.sleep(0.3)
    alloc.quiesce_all(2.0)
    alloc.close()
    _relay_ctrl({"m": "QUIT"}, 0.3, port=relay_port)
    for p in procs:
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:
            p.kill()
        p._log.close()
    ex.reset()
    print(f"[run] {prefix}: DCA {summ['dca']:.3f} (table {summ['dca_table']:.3f}) wutil {summ['wutil']:.3f} on-time {summ['ontime']:.3f} "
          f"g p50 {summ['g_ms_p50']:.0f} ms h p50 {summ['h_ms_p50']:.0f} ms GPU busy {summ['gpu_busy']:.2f} epoch "
          f"{summ['epoch_ms_mean']:.1f}/{summ['epoch_ms_p95']:.1f} ms mismatches {summ.get('tx_m_mismatch_epochs')} "
          f"overruns {summ['overruns']} skipped {summ['skipped_slots']} wall {wall:.0f}s", flush=True)
    return summ


async def main_async(a):
    raise_timer_resolution()
    ex = RemoteExecutor()
    print(f"[batch] executor process ready (model load {ex.load_s:.0f}s)", flush=True)
    t0 = time.time()
    order = []
    for seed in parse_ints(a.seeds):
        for cond in a.cond:
            for method in a.methods:
                order.append((cond, seed, method))
    for i, (cond, seed, method) in enumerate(order):
        prefix = f"live_{cond}_{method}_{a.transport}_s{seed}{a.tag}"
        if a.skip_done and os.path.exists(os.path.join(LIVE, f"{prefix}_summary.json")):
            print(f"[run] {prefix} exists, skipped", flush=True)
            continue
        if a.gpu_guard:
            from ..common.gpu_guard import wait_gpu_idle
            wait_gpu_idle(prefix, os.path.join(os.path.dirname(LIVE), "gpu_guard.jsonl"))
        await one_run(ex, cond, seed, method, a.transport, a, k=i)
        print(f"[batch] {i + 1}/{len(order)} done, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
    ex.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="integrated live-VLM experiment")
    ap.add_argument("--cond", nargs="+", default=["App256_12"])
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--transport", choices=["t1", "quic_paced"], default="t1")
    ap.add_argument("--duration", type=float, default=150.0)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--H", type=int, default=400)
    ap.add_argument("--quantum", type=int, default=10, help="epoch quantum in slots (the simulator's Engine default)")
    ap.add_argument("--relay-delay", type=float, default=0.002, help="link emulator one-way delay (s)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--debug", action="store_true", help="also write the grant / commit / cancel records")
    ap.add_argument("--timing", choices=["nominal", "measured"], default="measured",
                    help="g, h the schedulers and the GPU queue reason with: E0 pipeline measurements, or the executor's "
                         "running median (LiveEngine.measured_timing); use a tag such as _mgh for the file names")
    ap.add_argument("--gpu-guard", action="store_true",
                    help="before each run wait until the GPU is idle (another user's job holds it otherwise); "
                         "pauses are logged to results/gpu_guard.jsonl")
    a = ap.parse_args(argv)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
