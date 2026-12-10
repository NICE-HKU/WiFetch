"""Workload for the loopback runs: the synthetic optional-view workload of `sim/wrsim/workload.py`
scaled to Wi-Fi-client uplinks of 1-10 Mbit/s and to the GPU times measured in E0 (Qwen3-VL-8B NF4:
g = 0.20368 s per view, h = 0.12138 s), with kappa_st = m_ws = 0 (no VLM runs in phase A, so the only
physical memory is the slot pool) and M̄ = the pinned slot pool.

Also writes the relay's rate schedule (the realised channel path the scheduler's Markov model is
sampled from), so the emulated link and the scheduler's channel model are the same object.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple

import numpy as np

from sim.wrsim.channel import MarkovChannel, heterogeneous_ctmc
from sim.wrsim.engine import SlotInstance
from sim.wrsim.model import Task, View
from sim.wrsim.utility import AnswerStep, Utility
from sim.wrsim.real_workload import TIMING

from ..common.slots import DrainConfig


@dataclass
class WorkloadConfig:
    seed: int = 0
    n_sources: int = 12
    delta: float = 0.025               # harness slot (grant period), seconds
    duration: float = 120.0            # run length, seconds
    rho_max: float = 6.25e6            # nominal per-source rate (bit/s); states x(1.6, 1.0, 0.4) -> 1..10 Mbit/s
    rate_ratio: float = 2.5
    state_factors: Tuple[float, ...] = (1.6, 1.0, 0.4)
    hold: float = 1.0                  # mean channel-state holding time (s)
    size_lo: float = 100e3
    size_hi: float = 400e3
    m_choices: Tuple[int, ...] = (3, 4, 5)
    mode: str = "optional"             # 'fixed' | 'optional'
    g: float = TIMING["8b"]["g"]       # GPU time per view (E0, 8B NF4)
    h: float = TIMING["8b"]["h"]       # answer step
    slack: float = 2.0
    load: float = 0.8                  # offered airtime load
    warmup: float = 2.0                # first arrival after this many seconds
    tail: float = 20.0                 # no arrivals in the last `tail` seconds
    n_slots_pool: int = 48
    slot_bytes: int = 512_000
    u_req: Tuple[float, float] = (0.4, 0.7)
    u_max: Tuple[float, float] = (0.85, 0.98)
    decay: float = 0.5
    drain: DrainConfig = field(default_factory=DrainConfig)


def make_workload(cfg: WorkloadConfig):
    """-> (SlotInstance, schedule dict for the relay, meta)."""
    rng = np.random.default_rng([cfg.seed, 6])
    chans = heterogeneous_ctmc(rng, cfg.n_sources, cfg.delta, cfg.rho_max, cfg.rate_ratio, cfg.state_factors, cfg.hold)
    mean_rates = np.array([c.mean_rate() for c in chans])          # bit/s
    mean_size = 0.5 * (cfg.size_lo + cfg.size_hi)
    pbar = float(np.mean(mean_size * 8.0 / mean_rates))             # mean view airtime (s)
    m_mean = float(np.mean(cfg.m_choices))
    lam_arr = cfg.load / (m_mean * pbar)
    tasks: List[Task] = []
    vid, k, t = 0, 0, cfg.warmup
    while True:
        t += rng.exponential(1.0 / lam_arr)
        if t > cfg.duration - cfg.tail:
            break
        m = int(rng.choice(cfg.m_choices))
        srcs = rng.choice(cfg.n_sources, m, replace=False)
        sizes = rng.uniform(cfg.size_lo, cfg.size_hi, m)
        n_req = m if cfg.mode == "fixed" else int(rng.integers(1, m))
        req_idx = set(rng.choice(m, n_req, replace=False).tolist())
        views = [View(vid + j, k, int(srcs[j]), float(int(sizes[j])), required=(j in req_idx), pose=float(rng.random()))
                 for j in range(m)]
        vids = [v.vid for v in views]
        if cfg.mode == "fixed":
            ut = Utility.required_only(vids, float(rng.uniform(*cfg.u_max)))
        else:
            ut = Utility.mixed(vids, [v.vid for v in views if v.required], float(rng.uniform(*cfg.u_req)),
                               float(rng.uniform(*cfg.u_max)), cfg.decay)
        nominal_air = float(sum(sizes[j] * 8.0 / mean_rates[srcs[j]] for j in range(m)))
        D = t + cfg.slack * (nominal_air + m * cfg.g + cfg.h)
        tasks.append(Task(k, float(t), float(D), views, g=[cfg.g] * m, h=cfg.h, utility=ut,
                          answer_step=AnswerStep(cfg.h, 0.0), meta={"m": m, "n_req": n_req}, kappa_st=0.0, m_ws=0.0))
        vid += m
        k += 1
    n_slots = int(math.ceil((cfg.duration + 10.0) / cfg.delta)) + 1
    paths = {i: chans[i].sample_path(rng, n_slots) for i in range(cfg.n_sources)}
    # the scheduler reasons in bytes/s: channel rates in bytes per second
    channels = {i: MarkovChannel(chans[i].rates / 8.0, chans[i].P, cfg.delta, chans[i].name) for i in range(cfg.n_sources)}
    inst = SlotInstance(tasks, channels, paths, cfg.delta, n_slots, mbar=float(cfg.n_slots_pool * cfg.slot_bytes),
                        delta_g=cfg.drain.delta_g, name=f"loopback_{cfg.mode}_L{cfg.load}",
                        meta={"pbar": pbar, "lam_arr": lam_arr, "n_tasks": len(tasks)})
    schedule = {"delta": cfg.delta, "default_rate": float(np.mean(mean_rates)),
                "rates": {str(i): [float(chans[i].rates[s]) for s in paths[i]] for i in range(cfg.n_sources)}}
    meta = dict(n_tasks=len(tasks), pbar=pbar, lam_arr=lam_arr, mean_rate_mbps=float(mean_rates.mean() / 1e6),
                min_rate_mbps=float(min(c.rates.min() for c in chans) / 1e6),
                max_rate_mbps=float(max(c.rates.max() for c in chans) / 1e6), cfg=_cfg_dict(cfg))
    return inst, schedule, meta


def _cfg_dict(cfg: WorkloadConfig) -> dict:
    d = asdict(cfg)
    d["drain"] = asdict(cfg.drain)
    return d
