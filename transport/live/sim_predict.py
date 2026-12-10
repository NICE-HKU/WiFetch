"""The simulator's prediction for a live run: the same instance (arrivals, task draws, channel paths, deadlines),
the same scheduler configuration, `sim.wrsim.engine.Engine` with the shared GPU queue and fallback reserve
(gpu_mode='shared', gpu_reserve=True) and the E0-measured g = 203.68 ms, h = 121.38 ms; the executor's u is the E0
table (u in {0, 1} for real questions, the option-rotation mean for real fan-in).

  python -m transport.live.sim_predict --cond App256_20 App8000_20 --seeds 0-4 --duration 150    # -> transport/results/live_sim.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from typing import Dict, List

import numpy as np

from sim.wrsim.engine import Engine

from .schedulers import METHODS, SHARED_GPU, make_scheduler
from .workload import GROUP, make_instance

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def timeline(tr, k) -> dict:
    """Per-task timestamps relative to the arrival (s; '' if the step never happened) - the same fields for the live
    and the simulated run, so the two can be compared task by task."""
    def rel(x):
        return round(x - k.arrival, 4) if x is not None and math.isfinite(x) else ""
    c1 = tr.commits[0][0] if tr.commits else None
    se = [f for f in tr.stage_end.values() if math.isfinite(f)]
    return dict(t_commit1=rel(c1), n_commits=len(tr.commits), t_stage1=rel(min(se)) if se else "",
                t_ans_req=rel(tr.answer_req_t), t_ans_start=rel(tr.answer_start), t_term=rel(tr.term_time),
                terminated_by=tr.terminated_by, n_bundles=tr.n_bundles, n_revoked=tr.n_revoked)


def task_outcomes(inst, eng) -> List[dict]:
    rows = []
    for k in inst.tasks:
        tr = eng.runs.get(k.tid)
        vm = float(k.meta.get("value", 1.0))
        if tr is None:
            rows.append(dict(tid=k.tid, type=k.meta["type"], group=GROUP.get(k.meta["type"], ""), value=vm, on_time=0,
                             n_used=0, u=0.0, correct=0.0, latency=math.nan))
            continue
        timely = bool(tr.on_time and tr.n_used > 0)
        u = float(tr.u_real) if timely else 0.0
        rows.append(dict(tid=k.tid, type=k.meta["type"], group=GROUP.get(k.meta["type"], ""), value=vm,
                         on_time=int(timely), n_used=int(tr.n_used), u=u, correct=u / vm if vm > 0 else 0.0,
                         latency=(tr.answer_time - k.arrival) if timely else math.nan,
                         t_answer=round(tr.answer_time - k.arrival, 4) if tr.answer_time is not None else "",
                         **timeline(tr, k)))
    return rows


def summarize_tasks(rows: List[dict]) -> dict:
    n = max(len(rows), 1)
    out = dict(n_tasks=len(rows), dca=sum(r["correct"] for r in rows) / n, wutil=sum(r["u"] for r in rows) / n,
               ontime=sum(r["on_time"] for r in rows) / n,
               views=float(np.mean([r["n_used"] for r in rows if r["on_time"]])) if any(r["on_time"] for r in rows) else math.nan)
    for g in ("safety", "fan-in", "background"):
        rs = [r for r in rows if r["group"] == g]
        if rs:
            out[f"ontime_{g}"] = sum(r["on_time"] for r in rs) / len(rs)
            out[f"dca_{g}"] = sum(r["correct"] for r in rs) / len(rs)
    return out


def live_dec_table(cond: str, method: str, transport: str = "t1", tag: str = "") -> list:
    """R1 decision-latency table (N active, median s, P95 s) from the live runs' epoch logs of one condition and
    method (every seed pooled), for the 'sim + measured T_dec' prediction."""
    import glob
    import re
    from collections import defaultdict
    by = defaultdict(list)
    for f in glob.glob(os.path.join(RESULTS, "live", f"live_{cond}_{method}_{transport}_s*{tag}_epochs.csv")):
        if not re.fullmatch(re.escape(f'live_{cond}_{method}_{transport}_s') + r'\d+' + re.escape(f'{tag}_epochs.csv'), os.path.basename(f)):
            continue
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                e = float(r["epoch_ms"])
                if e > 0:
                    by[min(int(r["n_active"]), 30)].append(e / 1e3)
    tab = [(n, float(np.median(v)), float(np.percentile(v, 95))) for n, v in sorted(by.items()) if len(v) >= 5 and n > 0]
    return [(n, max(m, 1e-5), max(p, 1e-5)) for n, m, p in tab]


def live_gh(cond: str, seed: int, method: str, tag: str, transport: str = "t1"):
    """(g, h) the live run ended with (its estimator's final running medians)."""
    import json
    p = os.path.join(RESULTS, "live", f"live_{cond}_{method}_{transport}_s{seed}{tag}_summary.json")
    with open(p, encoding="utf-8") as f:
        s = json.load(f)
    if s.get("timing") == "measured":
        return float(s["g_est"]), float(s["h_est"])
    # a nominal-timing run: its measured medians (preview of what the estimator converges to)
    return float(s["g_ms_p50"]) / 1e3, float(s["h_ms_p50"]) / 1e3


def run_sim(cond: str, seed: int, method: str, duration: float, delta: float = 0.01, H: int = 400, g=None, h=None,
            dec_table=None, nu0_from_gh: bool = False) -> dict:
    inst, cfg = make_instance(cond, seed, duration, delta, H)
    if nu0_from_gh and (g is not None or h is not None):
        # the GPU warm start / optional-view floor from the same g, h (as the live run's floor follows its estimate)
        from sim.wrsim.real_workload import load_pools, warm_start_gpu_price
        pools = load_pools(cfg.results_dir, cfg.uhat, cfg.min_group)
        pools = dict(pools, synth=pools["realfanin"])
        inst.meta["nu0"] = warm_start_gpu_price(pools, cfg, g if g is not None else inst.meta["g"],
                                                h if h is not None else inst.meta["h"], inst.meta["lam_arr"])
    if g is not None or h is not None:
        # sensitivity: the executor's (and the scheduler's) g / h replaced by measured values
        for k in inst.tasks:
            if g is not None:
                k.g = [g] * k.m
            if h is not None:
                k.h = h
                from sim.wrsim.utility import AnswerStep
                k.answer_step = AnswerStep(h, 0.0)
    sch, exec_mode = make_scheduler(method, inst, cfg, seed)
    t0 = time.perf_counter()
    ekw = dict(SHARED_GPU)
    if dec_table:
        ekw["decision_latency"] = dict(kind="table", table=dec_table, mult=1.0)
    eng = Engine(inst, sch, exec_mode=exec_mode, seed=seed, quantum=10, **ekw)
    m = eng.run()
    rows = task_outcomes(inst, eng)
    s = summarize_tasks(rows)
    ep = [r[3] for r in getattr(sch, "epoch_records", [])]
    s.update(cond=cond, seed=seed, method=method, source="sim", sim_s=time.perf_counter() - t0,
             gpu_util=m.gpu.get("util", math.nan), gpu_dropped=m.gpu.get("dropped", 0), gpu_late=m.gpu.get("late", 0),
             waf=m.waf, n_epochs=eng.n_epochs, epoch_ms_mean=1e3 * float(np.mean(ep)) if ep else math.nan,
             epoch_ms_p95=1e3 * float(np.percentile(ep, 95)) if ep else math.nan,
             nu_mean=float(m.extra.get("nu_mean", 0.0)), lam_mean=float(m.extra.get("lam_mean", 0.0)),
             mu_mean=float(m.extra.get("mu_mean", 0.0)), g_used=g if g is not None else inst.meta["g"],
             h_used=h if h is not None else inst.meta["h"])
    s["_tasks"] = rows
    return s


def parse_ints(spec: str) -> List[int]:
    out = []
    for p in spec.split(","):
        if "-" in p:
            a, b = p.split("-")
            out += list(range(int(a), int(b) + 1))
        elif p:
            out.append(int(p))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", nargs="+", default=["App256_12"])
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--duration", type=float, default=150.0)
    ap.add_argument("--g", type=float, default=None)
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--variant", default="sim", help="label of this prediction ('sim', 'sim_dec', ...)")
    ap.add_argument("--dec-from-live", action="store_true", help="charge the decision latency measured in the live runs")
    ap.add_argument("--gh-from-live", default=None, metavar="TAG",
                    help="g, h (and nu0 / the GPU floor) = the final estimate of the live run with this tag (same seed, "
                         "condition, method)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "live_sim.csv"))
    ap.add_argument("--append", action="store_true", help="replace matching predictions and keep other runs in --out")
    a = ap.parse_args(argv)
    rows = []
    for cond in a.cond:
        for meth in a.methods:
            tab = live_dec_table(cond, meth) if a.dec_from_live else None
            if a.dec_from_live:
                print(f"[sim] {cond} {meth} live T_dec table (N, median ms, P95 ms): "
                      + ", ".join(f"({n}, {1e3 * m:.1f}, {1e3 * p:.1f})" for n, m, p in tab), flush=True)
            for seed in parse_ints(a.seeds):
                g, h = a.g, a.h
                if a.gh_from_live is not None:
                    g, h = live_gh(cond, seed, meth, a.gh_from_live)
                s = run_sim(cond, seed, meth, a.duration, g=g, h=h, dec_table=tab, nu0_from_gh=a.gh_from_live is not None)
                s.pop("_tasks")
                s["tag"] = a.tag
                s["variant"] = a.variant
                rows.append(s)
                print(f"[sim] {cond} seed {seed} {meth:11s} DCA {s['dca']:.3f} wutil {s['wutil']:.3f} on-time {s['ontime']:.3f} "
                      f"gpu {s['gpu_util']:.2f} epoch {s['epoch_ms_mean']:.1f}/{s['epoch_ms_p95']:.1f} ms ({s['sim_s']:.0f}s)", flush=True)
    old = []
    if a.append and os.path.exists(a.out):
        def run_key(row):
            return (row["cond"], row["method"], str(row["seed"]), row.get("tag", ""), row.get("variant", "sim"))

        updated = {run_key(row) for row in rows}
        with open(a.out, encoding="utf-8", newline="") as f:
            old = [row for row in csv.DictReader(f) if run_key(row) not in updated]
    rows = old + rows
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out, f"({len(rows)} rows)")


if __name__ == "__main__":
    main()
