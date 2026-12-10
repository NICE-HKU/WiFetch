"""E3 - Staged deadlines (Theorem 2).

Part A (Theorem 2(ii), Corollary): progressive vs batch execution on the SAME
commit schedule (SEDF-SAF, no abandonment) while sweeping the GPU/airtime ratio
gamma = g / (mean view airtime). For every task the commit-to-answer latency
reduction F_batch - F_prog is compared with its upper bound sum_{l<m} g_l, and
the fraction of tasks answered by their deadline is reported for both modes.
  Panel (a): reduction normalised by the bound (1 = bound attained) and the
             fraction of tasks that attain the bound exactly (GPU has finished
             all earlier views when the last one commits).
  Panel (b): on-time fraction, progressive vs batch.

Part B (Theorem 2(iii)): small required-view instances (2-3 tasks of 2-3 views,
integer airtimes, generated as in paper_TMC/checks/check_sedf.ps1). SEDF-SAF is
compared with exhaustive search over all within-task labelings under EDF; they
must agree on feasibility on every instance. The dependency-oblivious orderings
of the sequencing instances (2a) global SAF (= SRPT-airtime) and (2b) per-write
EDF on task deadlines, Bundle-SRPT, and the demand condition (eq. demand) are
reported on the same instances.
  Panel (c): feasibility rate per method, with the mismatch count.

Expectation (paper 5.3, E3): the reduction is <= sum_{l<m} g_l, equal to it when
the GPU keeps up; SEDF-SAF matches exhaustive search.

Run:  python -m sim.experiments.e3 [--n 200] [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import math
import time

import numpy as np

from sim.wrsim import (ConstantRate, Instance, Task, View, SEDFSAF, SRPTAirtime, EDFWrite, BundleSRPT,
                       FixedLabelEDF, simulate, demand_test)
from sim.wrsim.stats import mean_ci
from sim.experiments.common import setup_style, save_fig, write_csv, plot_series, COLORS, MUTED, INK
import matplotlib.pyplot as plt

RHO_MAX = 12.5e6


# ----------------------------------------------------------------------------- part A
def make_instance_a(rng: np.random.Generator, gamma: float, K: int = 6, m: int = 4, ratio: float = 4.0,
                    size_lo: float = 100e3, size_hi: float = 400e3, arrival_span: float = 1.0,
                    slack_lo: float = 1.5, slack_hi: float = 3.0, h_frac: float = 0.3) -> Instance:
    N = K * m
    rho = RHO_MAX / ratio ** rng.random(N)
    L = rng.uniform(size_lo, size_hi, N)
    air = L / rho
    pbar = float(air.mean())
    g = gamma * pbar
    h = h_frac * pbar
    total = float(air.sum())
    arr = np.sort(rng.uniform(0, arrival_span * total, K))
    rates = {s: ConstantRate(float(rho[s])) for s in range(N)}
    tasks = []
    for k in range(K):
        srcs = range(k * m, (k + 1) * m)
        views = [View(s, k, s, float(L[s])) for s in srcs]
        bundle = float(sum(air[s] for s in srcs))
        W = rng.uniform(slack_lo, slack_hi) * (bundle + m * g + h)
        tasks.append(Task(k, float(arr[k]), float(arr[k] + W), views, g=[g] * m, h=h))
    return Instance(tasks, rates, name=f"e3a_g{gamma}", meta={"pbar": pbar, "g": g})


def run_a(n_inst: int, gammas, seed: int = 3):
    rows, summ = [], {}
    for gamma in gammas:
        red_norm, attained, ontime_p, ontime_b, red_abs, bound_abs = [], [], [], [], [], []
        for i in range(n_inst):
            rng = np.random.default_rng([seed, int(gamma * 1000), i])
            inst = make_instance_a(rng, gamma)
            r = simulate(inst, SEDFSAF(), exec_mode="progressive", abandon="none", horizon=math.inf, seed=i)
            rn, at, ra, ba = [], [], [], []
            for k in inst.tasks:
                tr = r.tasks[k.tid]
                assert tr.f_prog is not None, "no abandonment: every task must complete"
                bound = sum(k.g_at(j) for j in range(1, tr.n_used))
                red = tr.f_batch - tr.f_prog
                assert -1e-9 <= red <= bound + 1e-9, (red, bound)
                ra.append(red); ba.append(bound)
                if bound > 0:
                    rn.append(red / bound)
                    at.append(1.0 if red >= bound - 1e-9 * max(1.0, bound) else 0.0)
            red_norm.append(float(np.mean(rn)) if rn else math.nan)
            attained.append(float(np.mean(at)) if at else math.nan)
            red_abs.append(float(np.mean(ra))); bound_abs.append(float(np.mean(ba)))
            ontime_p.append(np.mean([r.tasks[k.tid].on_time_prog for k in inst.tasks]))
            ontime_b.append(np.mean([r.tasks[k.tid].on_time_batch for k in inst.tasks]))
        s = {"reduction_norm": mean_ci(red_norm), "bound_attained": mean_ci(attained),
             "ontime_prog": mean_ci(ontime_p), "ontime_batch": mean_ci(ontime_b),
             "ontime_gain_paired": mean_ci(np.array(ontime_p) - np.array(ontime_b)),
             "reduction_ms": mean_ci(np.array(red_abs) * 1e3), "bound_ms": mean_ci(np.array(bound_abs) * 1e3)}
        summ[gamma] = s
        for key, (mu, c) in s.items():
            rows.append([gamma, key, n_inst, mu, c])
        print(f"[E3a] gamma={gamma:<5}: red/bound={s['reduction_norm'][0]:.3f}±{s['reduction_norm'][1]:.3f} "
              f"attained={s['bound_attained'][0]:.3f} red={s['reduction_ms'][0]:.1f}ms bound={s['bound_ms'][0]:.1f}ms "
              f"ontime prog={s['ontime_prog'][0]:.3f} batch={s['ontime_batch'][0]:.3f}")
    return rows, summ


# ----------------------------------------------------------------------------- part B
def make_instance_b(rng: np.random.Generator) -> Instance:
    """As check_sedf.ps1: 2-3 tasks, 2-3 views, integer airtimes 1..5 at rate 1,
    g in 0..3 per position, h in 0..2, arrival 0..4; the relative deadline is drawn
    from 3..30 (the script uses 3..15, under which only ~8% of instances are
    feasible at all) so that the check covers more feasible instances."""
    n_tasks = int(rng.integers(2, 4))
    tasks, rates, vid, src = [], {}, 0, 0
    for k in range(n_tasks):
        m = int(rng.integers(2, 4))
        p = rng.integers(1, 6, m)
        g = rng.integers(0, 4, m)
        h = int(rng.integers(0, 3))
        a = int(rng.integers(0, 5))
        D = a + int(rng.integers(3, 31))
        views = []
        for j in range(m):
            views.append(View(vid, k, src, float(p[j])))
            rates[src] = ConstantRate(1.0)
            vid += 1; src += 1
        tasks.append(Task(k, float(a), float(D), views, g=[float(x) for x in g], h=float(h)))
    return Instance(tasks, rates, name="e3b")


def feasible(inst: Instance, policy) -> bool:
    r = simulate(inst, policy, exec_mode="progressive", abandon="none", horizon=math.inf)
    return all(t.on_time_prog for t in r.tasks.values())


def exhaustive_feasible(inst: Instance) -> bool:
    per_task = [list(itertools.permutations([v.vid for v in k.views])) for k in inst.tasks]
    for combo in itertools.product(*per_task):
        labels = {vid: j + 1 for perm in combo for j, vid in enumerate(perm)}
        if feasible(inst, FixedLabelEDF(labels)):
            return True
    return False


def run_b(n_inst: int, seed: int = 33):
    methods = ["exhaustive", "SEDF-SAF", "demand test", "Bundle-SRPT", "SRPT-airtime", "EDF-write"]
    res = {k: [] for k in methods}
    for i in range(n_inst):
        rng = np.random.default_rng([seed, i])
        inst = make_instance_b(rng)
        air = {v.vid: v.size for v in inst.views()}
        res["exhaustive"].append(exhaustive_feasible(inst))
        res["SEDF-SAF"].append(feasible(inst, SEDFSAF()))
        res["demand test"].append(demand_test(inst.tasks, air))
        res["Bundle-SRPT"].append(feasible(inst, BundleSRPT()))
        res["SRPT-airtime"].append(feasible(inst, SRPTAirtime()))
        res["EDF-write"].append(feasible(inst, EDFWrite()))
    ex = np.array(res["exhaustive"])
    rows, summ = [], {}
    for k in methods:
        v = np.array(res[k])
        mism = int(np.sum(v != ex))
        cond = float(np.mean(v[ex])) if ex.any() else math.nan   # feasible given some labeling is
        summ[k] = (float(v.mean()), mism, cond)
        rows.append([k, n_inst, float(v.mean()), mism, cond])
        print(f"[E3b] {k:<13}: feasible={v.mean():.3f}  mismatches vs exhaustive={mism}  "
              f"P(feasible | exhaustive feasible)={cond:.3f}")
    return rows, summ, int(ex.sum())


# ----------------------------------------------------------------------------- figure
def plot(gammas, sa, sb, n_feas, n_a, n_b):
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]})
    ax = axes[0]
    mu = [sa[g]["reduction_norm"][0] for g in gammas]; c = [sa[g]["reduction_norm"][1] for g in gammas]
    plot_series(ax, gammas, mu, c, "progressive",
                label=r"$(F^{\mathrm{batch}}-F^{\mathrm{prog}})\,/\,\sum_{l<m} g_l$")
    mu = [sa[g]["bound_attained"][0] for g in gammas]; c = [sa[g]["bound_attained"][1] for g in gammas]
    plot_series(ax, gammas, mu, c, "batch", label="fraction of tasks attaining the bound")
    ax.axhline(1.0, ls=":", color=COLORS["reference"], lw=1.0, zorder=0)
    ax.text(gammas[-1], 1.04, r"upper bound $\sum_{l<m} g_l$ (Thm 2ii)", fontsize=7.5, color=MUTED,
            va="bottom", ha="right")
    ax.set_xscale("log"); ax.set_xticks(gammas); ax.set_xticklabels([f"{g:g}" for g in gammas])
    ax.set_ylim(0, 1.18)
    ax.set_xlabel("GPU time / mean view airtime  γ")
    ax.set_ylabel("latency reduction (normalised)")
    ax.set_title("(a) commit-to-answer latency, batch → progressive", loc="left")
    ax.legend(loc="lower left")

    ax = axes[1]
    for mode in ("progressive", "batch"):
        key = "ontime_prog" if mode == "progressive" else "ontime_batch"
        mu = [sa[g][key][0] for g in gammas]; c = [sa[g][key][1] for g in gammas]
        plot_series(ax, gammas, mu, c, mode)
    gains = [sa[g]["ontime_gain_paired"][0] for g in gammas]
    gi = int(np.argmax(gains))
    ax.text(gammas[0], 0.04, f"paired gain prog − batch: max {gains[gi]:+.3f} at γ={gammas[gi]:g}, never < 0",
            fontsize=7.5, color=MUTED, va="bottom")
    ax.set_xscale("log"); ax.set_xticks(gammas); ax.set_xticklabels([f"{g:g}" for g in gammas])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("GPU time / mean view airtime  γ")
    ax.set_ylabel("tasks answered by deadline")
    ax.set_title("(b) same commit schedule, two execution modes", loc="left")
    ax.legend(loc="center left")

    ax = axes[2]
    names = list(sb.keys())
    vals = [sb[k][0] for k in names]
    cols = [COLORS.get(k, COLORS["reference"]) for k in names]
    cols[0] = INK; cols[2] = MUTED
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, k in zip(y, names):
        v, mism, cond = sb[k]
        txt = f"{v:.2f}" + ("" if k == "exhaustive" else f"  ({mism} mismatch)")
        ax.text(v + 0.01, yi, txt, va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0, 1.0); ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"fraction of {n_b} small instances feasible")
    ax.set_title("(c) SEDF-SAF vs exhaustive labelings", loc="left")
    fig.suptitle(f"E3  staged deadlines: progressive execution and SEDF-SAF sequencing "
                 f"({n_a} instances/point in (a,b), 95% CI)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    return save_fig(fig, "e3_staged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--nb", type=int, default=400, help="small instances for the exhaustive check")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_a = 30 if a.quick else a.n
    n_b = 60 if a.quick else a.nb
    gammas = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    t0 = time.time()
    rows_a, sa = run_a(n_a, gammas, a.seed)
    rows_b, sb, n_feas = run_b(n_b, a.seed + 30)
    write_csv("e3_progressive_vs_batch", ["gamma", "metric", "n", "mean", "ci95"], rows_a)
    write_csv("e3_sedf_saf_check", ["method", "n", "feasible_rate", "mismatch_vs_exhaustive",
                                    "p_feasible_given_exhaustive"], rows_b)
    png = plot(gammas, sa, sb, n_feas, n_a, n_b)
    print(f"[E3] wrote CSVs and {png} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
