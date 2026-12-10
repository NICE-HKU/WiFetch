"""E1 - Wireless heterogeneity (Theorem 1(a), 'wireless-induced priority inversion').

Independent single-view tasks (g = h = 0), one write per source. STORM-style
(smallest remaining bytes, then backlog; equal share among equal ranks) against
SRPT-on-airtime (smallest remaining bytes / current rate). FIFO is a reference.
y-axis: fraction of tasks answered by their deadline.

Panel (a): heterogeneity ACROSS sources. Constant rates, nominal rates
           log-uniform in [rho_max / ratio, rho_max]; x = ratio.
Panel (b): heterogeneity OVER TIME. All sources have the same nominal rate and
           fade independently (two-state Markov chain, mean holding 50 ms) with
           good/bad rate ratio d and unchanged time average; x = d.
In both panels x = 1 is the homogeneous, stable link.

Deadlines: every task gets the window W = (sum_i L_i / rho_geo) / load after its
arrival, where rho_geo is the geometric-mean nominal rate (= rho_max / sqrt(ratio)
in (a), = rho_max in (b)) and load = 1.5, so the channel is overloaded by 1.5x
measured at the typical rate and roughly two thirds of the work fits.

Expectation (paper 5.3, E1): the gap grows with rate heterogeneity and vanishes
on homogeneous stable links.

Run:  python -m sim.experiments.e1 [--n 200] [--quick]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from sim.wrsim import (ConstantRate, Instance, Task, View, two_state_markov,
                       FIFO, StormStyle, SRPTAirtime, simulate)
from sim.wrsim.stats import mean_ci
from sim.experiments.common import setup_style, save_fig, write_csv, plot_series, bottom_legend, MUTED
import matplotlib.pyplot as plt

RHO_MAX = 12.5e6          # 100 Mbit/s in bytes/s
POLICIES = [StormStyle(), SRPTAirtime(), FIFO()]
AXES = ("across", "time")


def make_instance(rng: np.random.Generator, x: float, axis: str, n_tasks: int = 12,
                  size_lo: float = 100e3, size_hi: float = 400e3, load: float = 1.5,
                  arrival_span: float = 0.25, hold: float = 0.05) -> Instance:
    assert axis in AXES
    if axis == "across":
        rho = RHO_MAX / x ** rng.random(n_tasks)          # log-uniform in [RHO_MAX/x, RHO_MAX]
        rho_geo = RHO_MAX / np.sqrt(x)
    else:
        rho = np.full(n_tasks, RHO_MAX)
        rho_geo = RHO_MAX
    L = rng.uniform(size_lo, size_hi, n_tasks)
    W = float(np.sum(L) / rho_geo / load)
    arr = rng.uniform(0, arrival_span * W, n_tasks)
    horizon = float(arr.max() + W)
    rates, tasks = {}, []
    for i in range(n_tasks):
        if axis == "time":
            rates[i] = two_state_markov(rng, float(rho[i]), horizon, hold=hold, depth=x)
        else:
            rates[i] = ConstantRate(float(rho[i]))
        tasks.append(Task(i, float(arr[i]), float(arr[i] + W), [View(i, i, i, float(L[i]))], g=[0.0], h=0.0))
    return Instance(tasks, rates, name=f"e1_{axis}_{x}", meta={"W": W})


def run(n_inst: int, xs, seed: int = 1):
    rows, summary, gaps = [], {}, {}
    for axis in AXES:
        for x in xs:
            per_policy = {p.name: [] for p in POLICIES}
            for i in range(n_inst):
                rng = np.random.default_rng([seed, AXES.index(axis), int(x * 1000), i])
                inst = make_instance(rng, x, axis)
                for p in POLICIES:
                    r = simulate(inst, p, exec_mode="progressive", abandon="deadline", seed=i)
                    per_policy[p.name].append(r.completion_rate)
            for name, vals in per_policy.items():
                m, c = mean_ci(vals)
                summary[(axis, x, name)] = (m, c)
                rows.append([axis, x, name, n_inst, m, c])
            gm, gc = mean_ci(np.array(per_policy["SRPT-airtime"]) - np.array(per_policy["STORM-style"]))
            gaps[(axis, x)] = (gm, gc)
            rows.append([axis, x, "gap(SRPT-STORM)", n_inst, gm, gc])
            print(f"[E1] {axis:<6} x={x:>3}: "
                  + ", ".join(f"{n}={summary[(axis, x, n)][0]:.3f}±{summary[(axis, x, n)][1]:.3f}" for n in per_policy)
                  + f" | gap={gm:.3f}±{gc:.3f}")
    return rows, summary, gaps


def plot(xs, summary, gaps, n_inst):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    titles = {"across": "(a) heterogeneity across sources (constant rates)",
              "time": "(b) heterogeneity over time (equal nominal rates, fading)"}
    xlabels = {"across": "max/min nominal rate across sources",
               "time": "good/bad rate ratio of each source's fading"}
    for ax, axis in zip(axes, AXES):
        for p in POLICIES:
            m = [summary[(axis, x, p.name)][0] for x in xs]
            c = [summary[(axis, x, p.name)][1] for x in xs]
            plot_series(ax, xs, m, c, p.name)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_xlabel(xlabels[axis])
        ax.set_title(titles[axis], loc="left")
        ax.set_ylim(0, 1)
        g0 = gaps[(axis, xs[0])][0]
        g1 = gaps[(axis, xs[-1])][0]
        ax.annotate(f"gap SRPT−STORM: {g0:+.2f} at x=1 → {g1:+.2f} at x={xs[-1]}", xy=(0.02, 0.04),
                    xycoords="axes fraction", fontsize=7.5, color=MUTED)
    axes[0].set_ylabel("tasks answered by deadline")
    fig.suptitle(f"E1  STORM-style vs airtime-aware ordering, single-view tasks "
                 f"({n_inst} instances/point, 95% CI)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    bottom_legend(fig, axes[0], ncol=3)
    return save_fig(fig, "e1_heterogeneity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="instances per point (>=200 for the paper)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="n=30, fewer points")
    a = ap.parse_args()
    n = 30 if a.quick else a.n
    xs = [1, 4, 16] if a.quick else [1, 2, 4, 8, 16, 32, 64]
    t0 = time.time()
    rows, summary, gaps = run(n, xs, a.seed)
    csv = write_csv("e1_heterogeneity", ["axis", "x", "policy", "n", "completion_mean", "ci95"], rows)
    png = plot(xs, summary, gaps, n)
    print(f"[E1] wrote {csv} and {png} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
