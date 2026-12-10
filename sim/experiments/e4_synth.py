"""Exact offline and priced scheduling on small instances (Table I)."""

from __future__ import annotations

import math

import time

import numpy as np

from sim.wrsim.baselines import make_baseline

from sim.wrsim.engine import Engine

from sim.wrsim.exact import DPPricedScheduler, lagrangian_bound, make_small_instance, offline_optimum, realised_value

from sim.wrsim.stats import mean_ci

from sim.wrsim.wifetch import WiFetch, WiFetchConfig

def gap_job(args):
    K, m, H, mode, size_hi, seed = args
    rng = np.random.default_rng([seed, K, m, H, 0 if mode == "fixed" else 1])
    inst = make_small_instance(rng, K=K, m=m, H=H, size_hi=size_hi, mode=mode)
    Ls, lam_s, _ = lagrangian_bound(inst)
    off = offline_optimum(inst)
    out = dict(K=K, m=m, mode=mode, seed=seed, Lstar=Ls, lam_star=lam_s, offline=off,
               umax=sum(k.utility.max_value() for k in inst.tasks))
    runs = {
        "WiFetch": lambda: WiFetch(WiFetchConfig(R=16, H=H + 2, seed=seed)),
        
        "DP-priced (λ*)": lambda: DPPricedScheduler(lam_s),


    }
    for name, mk in runs.items():
        e = Engine(inst, mk(), carry_over=False)
        e.run()
        out[name] = realised_value(e)
    return out

GAP_METHODS = ["WiFetch", "DP-priced (λ*)"]

GAP_SETTINGS = [(4, 2, 14, "optional", 6), (4, 2, 14, "fixed", 6), (3, 3, 14, "optional", 4), (3, 3, 14, "fixed", 4)]

def run_gap(n_inst: int, workers):
    import multiprocessing as mp
    args = [(K, m, H, mode, sh, s) for (K, m, H, mode, sh) in GAP_SETTINGS for s in range(n_inst)]
    t0 = time.time()
    if workers == 1:
        res = [gap_job(a) for a in args]
    else:
        with mp.Pool(workers) as pool:
            res = list(pool.imap_unordered(gap_job, args, chunksize=1))
    print(f"[E4 gap] {len(args)} small instances in {time.time() - t0:.0f}s")
    rows, summ = [], {}
    for (K, m, H, mode, sh) in GAP_SETTINGS:
        rs = [r for r in res if (r["K"], r["m"], r["mode"]) == (K, m, mode)]
        off = np.array([r["offline"] for r in rs]); Ls = np.array([r["Lstar"] for r in rs])
        key = f"K={K},m={m},{mode}"
        summ[key] = {}
        for name in ["offline optimum", "L* (Thm 3)"] + GAP_METHODS:
            if name == "offline optimum":
                v = off
            elif name == "L* (Thm 3)":
                v = Ls
            else:
                v = np.array([r[name] for r in rs])
            mu, c = mean_ci(v)
            r_off = mean_ci(v / np.maximum(off, 1e-9))
            r_L = mean_ci(v / np.maximum(Ls, 1e-9))
            summ[key][name] = (mu, c, r_off[0], r_off[1], r_L[0], r_L[1])
            rows.append([key, name, len(rs), mu, c, r_off[0], r_off[1], r_L[0], r_L[1]])
            print(f"[E4 gap] {key:18s} {name:16s} value={mu:.3f}±{c:.3f}  /offline={r_off[0]:.3f}  /L*={r_L[0]:.3f}")
        lam = np.array([r["lam_star"] for r in rs])
        rows.append([key, "lambda*", len(rs), float(lam.mean()), mean_ci(lam)[1], math.nan, math.nan, math.nan, math.nan])
    return rows, summ
