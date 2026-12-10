"""Scheduler harness on a real T1 loopback (no link emulator): Algorithm 1 drives the transport on
the wall clock; per-epoch consistency between the scheduler's memory state and the allocator, and
record -> replay of the grant sequence."""
from __future__ import annotations

import asyncio
import os
import tempfile
import time

import numpy as np
import pytest

from sim.wrsim.wifetch import WiFetch, WiFetchConfig

from transport.common.backend import make_backend
from transport.common.slots import DrainConfig, SlotAllocator
from transport.common.timing import raise_timer_resolution
from transport.harness.driver import RealTimeEngine, Replayer
from transport.harness.grantlog import GrantRecorder, read_log
from transport.harness.metrics import MetricsLog
from transport.harness.workload import WorkloadConfig, make_workload
from transport.t1.client import T1Client
from transport.t1.host import T1Host


def _cfg(seed=0):
    return WorkloadConfig(seed=seed, n_sources=4, duration=18.0, tail=8.0, warmup=0.5, load=1.0, m_choices=(2, 3),
                          size_lo=60e3, size_hi=150e3, rho_max=12e6, n_slots_pool=6, slot_bytes=200_000,
                          drain=DrainConfig(0.05, 0.05, 0.1), g=0.05, h=0.1)


async def _run_closed(kind, log_path, cfg):
    raise_timer_resolution()
    inst, sched, meta = make_workload(cfg)
    be = make_backend(kind, cfg.n_slots_pool, cfg.slot_bytes)
    alloc = SlotAllocator(be, cfg.drain)
    host = T1Host(alloc, ("127.0.0.1", 31050))
    await host.start()
    clients = [T1Client(s, ("127.0.0.1", 31050), local_port=0) for s in range(cfg.n_sources)]
    for c in clients:
        await c.start()
    while len(host.sources_ready()) < cfg.n_sources:
        await asyncio.sleep(0.01)
        host.poll_events()
    sch = WiFetch(WiFetchConfig(H=200, R=16, seed=0))
    metrics = MetricsLog(time.perf_counter())
    rec = GrantRecorder(log_path)
    eng = RealTimeEngine(inst, sch, host, metrics, recorder=rec, quantum=8, verbose=False)
    metrics.t0 = eng.t0 = time.perf_counter()
    res = await eng.run_rt(cfg.duration)
    rec.close()
    for c in clients:
        await c.stop()
    await host.stop()
    summ = metrics.summary("t1", "closed", cfg.duration, host.grant_records(), host.bytes_received(), host.stats(),
                           engine_metrics=res)
    metrics.close()
    alloc.close()
    return res, summ, metrics, meta


def test_closed_loop_t1_consistency(backend_kind):
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "grants.jsonl")
        res, summ, metrics, meta = asyncio.run(_run_closed(backend_kind, log, _cfg()))
        assert meta["n_tasks"] >= 3
        assert res["n_epochs"] > 10 and summ["n_commits"] >= 3, summ
        assert summ["m_mismatch_epochs"] == 0, "scheduler memory state diverged from the allocator"
        assert summ["drain_violations"] == 0 and summ["n_quarantined"] == 0
        assert summ["tx_peak_held"] <= summ["tx_mbar"]
        assert summ["n_sum_ok"] == summ["n_consumed"] and summ["n_consumed"] >= 1
        assert summ["lag_ms_p50"] < 50
        acts = read_log(log)
        assert any(a["a"] == "reserve" for a in acts) and any(a["a"] == "grant" for a in acts)


async def _run_replay(kind, log_path, cfg):
    be = make_backend(kind, cfg.n_slots_pool, cfg.slot_bytes)
    alloc = SlotAllocator(be, cfg.drain)
    host = T1Host(alloc, ("127.0.0.1", 31051))
    await host.start()
    clients = [T1Client(s, ("127.0.0.1", 31051), local_port=0) for s in range(cfg.n_sources)]
    for c in clients:
        await c.start()
    while len(host.sources_ready()) < cfg.n_sources:
        await asyncio.sleep(0.01)
        host.poll_events()
    metrics = MetricsLog(time.perf_counter())
    rp = Replayer(host, log_path, metrics, verbose=False)
    metrics.t0 = time.perf_counter()
    res = await rp.run(delta_g=cfg.drain.delta_g)
    for c in clients:
        await c.stop()
    await host.stop()
    summ = metrics.summary("t1", "replay", cfg.duration, host.grant_records(), host.bytes_received(), host.stats())
    metrics.close()
    alloc.close()
    return res, summ


def test_record_then_replay(backend_kind):
    cfg = _cfg()
    # Use the common-grant experiment's pool on both paths. An open-loop trace
    # cannot defer its next reservation when a previous transfer finishes late.
    cfg.n_slots_pool = WorkloadConfig().n_slots_pool
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "grants.jsonl")
        res, summ, _, _ = asyncio.run(_run_closed(backend_kind, log, cfg))
        actions = read_log(log)
        recorded_grants = sum(len(a["g"]) for a in actions if a["a"] == "grant")
        res2, summ2 = asyncio.run(_run_replay(backend_kind, log, cfg))
        assert res2["n_actions"] == len(actions)
        assert recorded_grants == summ["n_grants"]
        assert res2["reserve_fail"] == 0
        assert summ2["n_commits"] >= 1 and summ2["drain_violations"] == 0
        assert summ2["n_grants"] >= 0.9 * summ["n_grants"]      # same grant sequence (minus views already committed)
