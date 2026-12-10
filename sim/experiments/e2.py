"""E2 - Dependency information (Theorem 1(b), 'fan-in loss').

K tasks of m required views each (m = 2..6), one write per source, all sources
on IDENTICAL channels, g = h = 0, all tasks released at t = 0 with a common
deadline D = (total airtime) / load, load = 2: at most half of the writes can
commit, so an optimal policy completes about K/2 tasks. The partition of writes
into tasks is uniformly random and write sizes are jittered by +-10% so that
per-write features carry no information about task membership (the setting of
the theorem). Dependency-oblivious policies (FIFO, STORM-style, SRPT-airtime,
per-write EDF) are compared with dependency-aware ones (Bundle-SRPT, SEDF-SAF).

Panel (a): identical constant rates. Panel (b): identically distributed
time-varying rates (independent two-state Markov chains with the same
statistics), to show the loss does not depend on channel variation.

Expectation (paper 5.3, E2): the loss grows with m under contention; the theorem
gives an expected completion of at most K 2^{-m} for oblivious policies on
adversarial partitions, i.e. a ratio of 2^{m-1} to the optimum K/2. The dashed
references are 2^{-m} and 1/2.

Run:  python -m sim.experiments.e2 [--n 200] [--quick]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from sim.wrsim import (ConstantRate, Instance, Task, View, two_state_markov,
                       FIFO, StormStyle, SRPTAirtime, EDFWrite, BundleSRPT, SEDFSAF, simulate)
from sim.wrsim.stats import mean_ci
from sim.experiments.common import setup_style, save_fig, write_csv, plot_series, bottom_legend, COLORS, MUTED
import matplotlib.pyplot as plt

RHO = 12.5e6
POLICIES = [FIFO(), StormStyle(), SRPTAirtime(), EDFWrite(), BundleSRPT(), SEDFSAF()]


def make_instance(rng: np.random.Generator, m: int, varying: bool, K: int = 8, size: float = 250e3,
                  jitter: float = 0.1, load: float = 2.0, hold: float = 0.05) -> Instance:
    N = K * m
    L = size * rng.uniform(1 - jitter, 1 + jitter, N)
    D = float(np.sum(L) / RHO / load)
    perm = rng.permutation(N)                 # random partition of sources into tasks
    vid_of = rng.permutation(N)               # random write ids (FIFO / tie-break order)
    rates = {}
    tasks = []
    for k in range(K):
        views = []
        for j in range(m):
            s = int(perm[k * m + j])
            views.append(View(int(vid_of[s]), k, s, float(L[s]), required=True))
            rates[s] = two_state_markov(rng, RHO, D, hold=hold) if varying else ConstantRate(RHO)
        tasks.append(Task(k, 0.0, D, views, g=[0.0], h=0.0))
    return Instance(tasks, rates, name=f"e2_m{m}_{'var' if varying else 'const'}", meta={"D": D})


def run(n_inst: int, ms, seed: int = 2):
    rows, summary = [], {}
    for varying in (False, True):
        for m in ms:
            per_policy = {p.name: [] for p in POLICIES}
            for i in range(n_inst):
                rng = np.random.default_rng([seed, int(varying), m, i])
                inst = make_instance(rng, m, varying)
                for p in POLICIES:
                    r = simulate(inst, p, exec_mode="progressive", abandon="deadline", seed=i)
                    per_policy[p.name].append(r.completion_rate)
            for name, vals in per_policy.items():
                mu, c = mean_ci(vals)
                summary[(varying, m, name)] = (mu, c)
                rows.append(["markov" if varying else "constant", m, name, n_inst, mu, c])
            print(f"[E2] {'markov  ' if varying else 'constant'} m={m}: "
                  + ", ".join(f"{n}={summary[(varying, m, n)][0]:.3f}±{summary[(varying, m, n)][1]:.3f}"
                              for n in per_policy))
    return rows, summary


def plot(ms, summary, n_inst):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, varying, title in zip(axes, (False, True),
                                  ("(a) identical constant channels", "(b) identical time-varying channels")):
        for p in POLICIES:
            mu = [summary[(varying, m, p.name)][0] for m in ms]
            c = [summary[(varying, m, p.name)][1] for m in ms]
            plot_series(ax, ms, mu, c, p.name)
        ax.plot(ms, [0.5] * len(ms), ls="-", color=COLORS["reference"], lw=0.9, zorder=0)
        ax.text(ms[-1] + 0.15, 0.5, "K/2 (optimum)", fontsize=7.5, color=MUTED, va="center", ha="left")
        ax.plot(ms, [2.0 ** (-m) for m in ms], ls=":", color=COLORS["reference"], lw=1.2, zorder=0)
        ax.text(ms[-1] + 0.15, 2.0 ** (-ms[-1]), "$2^{-m}$ (Thm 1b)", fontsize=7.5, color=MUTED, va="center", ha="left")
        ax.set_xticks(ms)
        ax.set_xlabel("required views per task  m")
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 0.65)
        ax.set_xlim(ms[0] - 0.2, ms[-1] + 1.4)
    axes[0].set_ylabel("tasks answered by deadline")
    fig.suptitle(f"E2  dependency-oblivious vs dependency-aware, fan-in tasks on identical channels "
                 f"({n_inst} instances/point, 95% CI)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    bottom_legend(fig, axes[0], ncol=6)
    return save_fig(fig, "e2_fanin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n = 30 if a.quick else a.n
    ms = [2, 3, 4, 5, 6]
    t0 = time.time()
    rows, summary = run(n, ms, a.seed)
    csv = write_csv("e2_fanin", ["rates", "m", "policy", "n", "completion_mean", "ci95"], rows)
    png = plot(ms, summary, n)
    print(f"[E2] wrote {csv} and {png} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
