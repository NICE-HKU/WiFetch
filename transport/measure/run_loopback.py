"""Loopback measurement run: host (scheduler harness + transport) in this process, the link emulator
and the clients as two subprocesses (three processes in all).

  # closed loop: Algorithm 1 drives T1, the control sequence is recorded
  python -m transport.measure.run_loopback --transport t1 --mode closed --duration 150 --tag L08
  # open loop: the identical grant sequence replayed on QUIC (and on T1 for a paired comparison)
  python -m transport.measure.run_loopback --transport quic --mode replay --grants transport/results/loopback_t1_closed_L08_grants.jsonl --tag L08
  python -m transport.measure.run_loopback --transport t1   --mode replay --grants transport/results/loopback_t1_closed_L08_grants.jsonl --tag L08

Outputs transport/results/loopback_<transport>_<mode>_<tag>_{summary,grants,commits,consumed,cancels,epochs}.csv
(+ _summary.json, _grants.jsonl for closed runs, _schedule.json, relay/client logs under results/logs/).
All timestamps are taken on the host.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time

from sim.wrsim.wifetch import WiFetch, WiFetchConfig

from ..common.backend import make_backend
from ..common.slots import DrainConfig, SlotAllocator
from ..common.timing import raise_timer_resolution
from ..harness.driver import RealTimeEngine, Replayer
from ..harness.grantlog import GrantRecorder
from ..harness.metrics import MetricsLog
from ..harness.workload import WorkloadConfig, make_workload

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "transport", "results")
HOST_PORT = {"t1": 31000, "quic": 31200, "quic_paced": 31300}
RELAY_PORT = 31100
PORT_BASE = 32000


def _spawn(args, log_path):
    f = open(log_path, "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "-m"] + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    p._log = f
    return p


def _relay_ctrl(msg: dict, timeout=1.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        s.sendto(json.dumps(msg).encode(), ("127.0.0.1", RELAY_PORT + 1))
        data, _ = s.recvfrom(65536)
        return json.loads(data.decode())
    except Exception:
        return None
    finally:
        s.close()


async def main_async(a):
    raise_timer_resolution()
    os.makedirs(RESULTS, exist_ok=True)
    logs = os.path.join(RESULTS, "logs")
    os.makedirs(logs, exist_ok=True)
    prefix = f"loopback_{a.transport}_{a.mode}_{a.tag}"
    drain = DrainConfig(a.completion_timeout, a.force_budget, a.grace)
    cfg = WorkloadConfig(seed=a.seed, n_sources=a.n_sources, duration=a.duration, load=a.load, delta=a.delta,
                         n_slots_pool=a.pool, drain=drain, mode=a.workload_mode)
    inst, schedule, meta = make_workload(cfg)
    sched_path = os.path.join(RESULTS, f"{prefix}_schedule.json")
    with open(sched_path, "w", encoding="utf-8") as f:
        json.dump(schedule, f)
    print(f"[run] {prefix}: {meta['n_tasks']} tasks, {a.n_sources} sources at {meta['min_rate_mbps']:.1f}-"
          f"{meta['max_rate_mbps']:.1f} Mbit/s (mean {meta['mean_rate_mbps']:.1f}), pool {a.pool} x {cfg.slot_bytes/1e3:.0f} kB, "
          f"delta_g {drain.delta_g*1e3:.0f} ms", flush=True)

    be = make_backend(a.backend, cfg.n_slots_pool, cfg.slot_bytes)
    alloc = SlotAllocator(be, drain)
    if a.transport == "t1":
        from ..t1.host import T1Host
        host = T1Host(alloc, ("127.0.0.1", HOST_PORT["t1"]))
        client_mod = "transport.t1.client"
    elif a.transport == "quic":
        from ..quic_baseline.host import QuicHost
        host = QuicHost(alloc, ("127.0.0.1", HOST_PORT["quic"]))
        client_mod = "transport.quic_baseline.client"
    else:
        from ..quic_baseline.paced_host import PacedQuicHost
        host = PacedQuicHost(alloc, ("127.0.0.1", HOST_PORT["quic_paced"]))
        client_mod = "transport.quic_baseline.paced_client"
    await host.start()

    procs = []
    client_target = f"127.0.0.1:{HOST_PORT[a.transport]}"
    if not a.no_relay:
        procs.append(_spawn(["transport.netem.relay", "--listen", str(RELAY_PORT), "--host", client_target,
                             "--schedule", sched_path, "--delay", str(a.delay), "--queue-ms", str(a.queue_ms),
                             "--loss", str(a.loss), "--port-base", str(PORT_BASE)], os.path.join(logs, f"{prefix}_relay.log")))
        client_target = f"127.0.0.1:{RELAY_PORT}"
        await asyncio.sleep(0.5)
    procs.append(_spawn([client_mod, "--sources", f"0-{a.n_sources - 1}", "--host", client_target,
                         "--port-base", str(PORT_BASE)], os.path.join(logs, f"{prefix}_clients.log")))
    t_wait = time.perf_counter()
    while len(host.sources_ready()) < a.n_sources:
        host.poll_events()
        await asyncio.sleep(0.05)
        if time.perf_counter() - t_wait > 30:
            raise RuntimeError(f"only {len(host.sources_ready())}/{a.n_sources} sources connected")
    print(f"[run] {a.n_sources} sources connected in {time.perf_counter() - t_wait:.1f}s", flush=True)
    await asyncio.sleep(0.5)
    host.poll_events()

    metrics = MetricsLog(time.perf_counter())
    metrics.extra.update(dict(seed=a.seed, load=a.load, n_sources=a.n_sources, backend=be.name, csi=a.csi,
                              delta=a.delta, pool_slots=a.pool, delta_g_ms=drain.delta_g * 1e3, relay=not a.no_relay,
                              relay_delay_ms=a.delay * 1e3, relay_queue_ms=a.queue_ms, n_tasks=meta["n_tasks"],
                              mean_rate_mbps=meta["mean_rate_mbps"], tag=a.tag))
    t0_wall = time.time()
    if not a.no_relay:
        _relay_ctrl({"m": "START", "t0": t0_wall})
    engine_metrics = None
    sched_cpu = 0.0
    if a.mode == "closed":
        sch = WiFetch(WiFetchConfig(H=a.H, R=a.R, seed=a.seed, exec_mode="progressive"))
        rec = GrantRecorder(os.path.join(RESULTS, f"{prefix}_grants.jsonl"))
        eng = RealTimeEngine(inst, sch, host, metrics, recorder=rec, csi=a.csi, quantum=a.quantum, seed=a.seed)
        metrics.t0 = time.perf_counter()
        engine_metrics = await eng.run_rt(a.duration)
        rec.close()
        sched_cpu = engine_metrics.get("epoch_time", 0.0)
    else:
        if not a.grants:
            raise SystemExit("--mode replay needs --grants <file.jsonl>")
        rp = Replayer(host, a.grants, metrics)
        metrics.t0 = time.perf_counter()
        engine_metrics = await rp.run(delta_g=drain.delta_g)
    relay_stats = _relay_ctrl({"m": "STATS"}) if not a.no_relay else None
    summ = metrics.summary(a.transport, a.mode, a.duration, host.grant_records(), host.bytes_received(), host.stats(),
                           sched_cpu=sched_cpu, engine_metrics=engine_metrics)
    if relay_stats:
        summ["relay_drop_total"] = sum(v["drop"] for v in relay_stats.values())
        summ["relay_bytes_in"] = sum(v["bytes_in"] for v in relay_stats.values())
        summ["relay_bytes_out"] = sum(v["bytes_out"] for v in relay_stats.values())
        summ["relay_datagrams_out"] = sum(v["n_out"] for v in relay_stats.values())
        # link bytes delivered per payload byte received (headers, crypto tags, retransmissions, control)
        summ["wire_bytes_per_payload"] = summ["relay_bytes_out"] / host.bytes_received() if host.bytes_received() else float("nan")
    metrics.write(RESULTS, prefix, host.grant_records(), summ)
    metrics.close()
    await host.stop()
    alloc.quiesce_all(2.0)
    alloc.close()
    if not a.no_relay:
        _relay_ctrl({"m": "QUIT"}, 0.3)
    for p in procs:
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:
            p.kill()
        p._log.close()
    keys = ["n_commits", "lag_ms_p50", "lag_ms_p90", "lag_cold_ms_p50", "lag_cold_ms_p90", "realized_ratio_mean",
            "in_window_ratio_mean", "spread_over_window_p50",
            "vis_ms_p50", "vis_ms_p90", "n_cancels", "c2r_ms_p50", "c2r_ms_p90", "quiescence_ms_p50", "n_forced", "n_quarantined",
            "drain_violations", "late_segments", "late_last_ms_p50", "reset_ms_p50", "rx_cpu_s_per_GB", "app_cpu_s_per_GB",
            "cpu_s_per_GB", "gpu_idle_frac", "epoch_ms_mean",
            "epoch_ms_max", "m_mismatch_epochs", "eng_dca", "eng_coverage", "eng_waf"]
    print("[run] summary: " + ", ".join(f"{k}={summ[k]:.3g}" if isinstance(summ.get(k), float) else f"{k}={summ.get(k)}" for k in keys), flush=True)
    print(f"[run] wrote {os.path.join(RESULTS, prefix)}_*.csv", flush=True)
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description="E6 loopback measurement")
    ap.add_argument("--transport", choices=["t1", "quic", "quic_paced"], default="t1")
    ap.add_argument("--mode", choices=["closed", "replay"], default="closed")
    ap.add_argument("--grants", default=None, help="recorded control sequence (replay)")
    ap.add_argument("--tag", default="L08")
    ap.add_argument("--duration", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sources", type=int, default=12)
    ap.add_argument("--load", type=float, default=0.8)
    ap.add_argument("--workload-mode", choices=["optional", "fixed"], default="optional")
    ap.add_argument("--delta", type=float, default=0.025)
    ap.add_argument("--pool", type=int, default=48, help="pinned slots (M̄ = pool x 512 kB)")
    ap.add_argument("--backend", choices=["auto", "cuda", "host"], default="auto")
    ap.add_argument("--csi", choices=["oracle", "measured"], default="oracle")
    ap.add_argument("--quantum", type=int, default=20)
    ap.add_argument("--H", type=int, default=400)
    ap.add_argument("--R", type=int, default=24)
    ap.add_argument("--completion-timeout", type=float, default=0.05)
    ap.add_argument("--force-budget", type=float, default=0.05)
    ap.add_argument("--grace", type=float, default=0.15)
    ap.add_argument("--delay", type=float, default=0.005, help="relay one-way delay (s)")
    ap.add_argument("--queue-ms", type=float, default=100.0)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--no-relay", action="store_true")
    a = ap.parse_args(argv)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
