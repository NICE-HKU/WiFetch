"""Single-thread measurements of a scheduling epoch (Figure 13)."""

from __future__ import annotations

import time

import numpy as np

from sim.wrsim.baselines import make_baseline

from sim.wrsim.engine import Engine

from sim.wrsim.real_workload import RealConfig, make_real_instance

from sim.wrsim.wifetch import WiFetch, WiFetchConfig

NS = [10, 20, 40, 80]

B, R, H = 5, 32, 1000

SLOTS = 200

METHODS = ["WiFetch", "WiFetch (index-only)", "TCA-prog"]

def measure(method: str, N: int, seed: int = 0, slots: int = SLOTS) -> dict:
    cfg = RealConfig(kind="mixed", timing="2b", load=1.2, n_tasks=N, burst=True)
    rng = np.random.default_rng([seed, N, B, R, H])          # the instance of the E7 default row (N, 5, 32, 1000)
    inst = make_real_instance(rng, cfg)
    if method.startswith("WiFetch"):
        sch = WiFetch(WiFetchConfig(seed=seed, b=B, R=R, H=H, lam0=inst.meta.get("lam0", 0.0),
                                    lam_floor_optional=inst.meta.get("lam_floor", 0.0), record_epochs=True,
                                    joint_rollouts=(method == "WiFetch"), name=method))
    else:
        sch = make_baseline(method, view_select="solo", seed=seed)
        sch.record_epochs = True
    eng = Engine(inst, sch, horizon_slots=slots)
    t0 = time.perf_counter()
    eng.run()
    total = time.perf_counter() - t0
    rec = sch.epoch_records
    ms = np.array([r[3] for r in rec]) * 1e3
    act = np.array([r[1] for r in rec])
    roll = np.array([r[2] for r in rec])
    return dict(method=method, N=N, seed=seed, n_epochs=len(rec), mean_active=float(act.mean()) if len(act) else 0.0,
                median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)), max_ms=float(ms.max()),
                mean_rollouts=float(roll.mean()) if len(roll) else 0.0, sched_s=float(ms.sum() / 1e3), run_s=total)
