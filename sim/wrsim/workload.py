"""Synthetic optional-view workload for E4/E5 (Section 5.4 on synthetic instances).

Poisson arrivals of multi-view tasks over N heterogeneous 3-state Markov uplinks;
each task has m in {3,4,5} views from distinct sources, sizes U[100, 400] KB,
position-based GPU time g = gamma * (mean view airtime), answer step h, deadline
D = alpha + slack * (nominal bundle airtime + m g + h). In `fixed` mode every view
is required (all-or-nothing utility, fixed content); in `optional` mode a random
required subset is all-or-nothing and the remaining views are optional with
diminishing returns. Memory: kappa_st per consumed view, m_ws per task, capacity Mbar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

from .channel import MarkovChannel, heterogeneous_ctmc
from .engine import SlotInstance
from .model import Task, View
from .utility import AnswerStep, Utility

MB = 1e6


@dataclass
class SynthConfig:
    delta: float = 0.004
    n_sources: int = 12
    rho_max: float = 12.5e6            # 100 Mbit/s
    rate_ratio: float = 4.0
    state_factors: tuple = (1.6, 1.0, 0.4)
    hold: float = 0.05
    size_lo: float = 100e3
    size_hi: float = 400e3
    m_choices: tuple = (3, 4, 5)
    mode: str = "optional"             # 'fixed' | 'optional'
    gamma: float = 0.5                 # g / mean view airtime
    h_frac: float = 0.3                # h / mean view airtime
    h_per_view_frac: float = 0.0       # set-dependent answer step (mode E)
    slack: float = 2.0                 # deadline = slack * (bundle airtime + m g + h)
    load: float = 0.8                  # offered airtime load (arrival rate * mean bundle airtime)
    n_tasks: int = 30
    kappa_st: float = 24 * MB
    m_ws: float = 48 * MB
    mbar: float = 512 * MB
    delta_g_slots: int = 2
    u_req_lo: float = 0.4
    u_req_hi: float = 0.7
    u_max_lo: float = 0.85
    u_max_hi: float = 0.98
    decay: float = 0.5
    tail_slots: int = 50               # extra slots after the last deadline


def make_synth_instance(rng: np.random.Generator, cfg: SynthConfig, seed_tag: int = 0) -> SlotInstance:
    chans = heterogeneous_ctmc(rng, cfg.n_sources, cfg.delta, cfg.rho_max, cfg.rate_ratio,
                               cfg.state_factors, cfg.hold)
    mean_rates = np.array([c.mean_rate() for c in chans])
    mean_size = 0.5 * (cfg.size_lo + cfg.size_hi)
    pbar = float(np.mean(mean_size / mean_rates))            # mean view airtime at nominal rates
    g = cfg.gamma * pbar
    h = cfg.h_frac * pbar
    m_mean = float(np.mean(cfg.m_choices))
    bundle_air = m_mean * pbar
    lam_arr = cfg.load / bundle_air
    tasks: List[Task] = []
    vid = 0
    t = 0.0
    for k in range(cfg.n_tasks):
        t += rng.exponential(1.0 / lam_arr)
        m = int(rng.choice(cfg.m_choices))
        srcs = rng.choice(cfg.n_sources, m, replace=False)
        sizes = rng.uniform(cfg.size_lo, cfg.size_hi, m)
        if cfg.mode == "fixed":
            n_req = m
        else:
            n_req = int(rng.integers(1, m))                   # 1 .. m-1 required views
        req_idx = set(rng.choice(m, n_req, replace=False).tolist())
        views = [View(vid + j, k, int(srcs[j]), float(sizes[j]), required=(j in req_idx), pose=float(rng.random()))
                 for j in range(m)]
        vids = [v.vid for v in views]
        if cfg.mode == "fixed":
            ut = Utility.required_only(vids, float(rng.uniform(cfg.u_max_lo, cfg.u_max_hi)))
        else:
            u_req = float(rng.uniform(cfg.u_req_lo, cfg.u_req_hi))
            u_max = float(rng.uniform(cfg.u_max_lo, cfg.u_max_hi))
            ut = Utility.mixed(vids, [v.vid for v in views if v.required], u_req, u_max, cfg.decay)
        nominal_air = float(sum(sizes[j] / mean_rates[srcs[j]] for j in range(m)))
        D = t + cfg.slack * (nominal_air + m * g + h)
        tasks.append(Task(k, float(t), float(D), views, g=[g] * m, h=h, utility=ut,
                          answer_step=AnswerStep(h, cfg.h_per_view_frac * pbar),
                          meta={"type": int(rng.integers(3)), "m": m, "n_req": n_req},
                          kappa_st=cfg.kappa_st, m_ws=cfg.m_ws))
        vid += m
    horizon = max(k.deadline for k in tasks) + cfg.tail_slots * cfg.delta
    n_slots = int(math.ceil(horizon / cfg.delta)) + 1
    paths = {i: chans[i].sample_path(rng, n_slots) for i in range(cfg.n_sources)}
    channels = {i: chans[i] for i in range(cfg.n_sources)}
    return SlotInstance(tasks, channels, paths, cfg.delta, n_slots, mbar=cfg.mbar,
                        delta_g=cfg.delta_g_slots * cfg.delta, name=f"synth_{cfg.mode}_L{cfg.load}",
                        meta={"pbar": pbar, "g": g, "h": h, "lam_arr": lam_arr, "bundle_air": bundle_air})
