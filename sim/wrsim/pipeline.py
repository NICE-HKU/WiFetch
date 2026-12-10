"""GPU pipeline (Assumption 3, Lemma 'Answer time') and Theorem-2 helpers.

The GPU work of different tasks does not interfere, so answer times are a
closed-form function of the commit times (Lemma: answer time):
    F_prog  = h + max_j ( tau_(j) + sum_{l=j}^{n} g_l )
    F_batch = tau_(n) + sum_{l=1}^{n} g_l + h
where n is the number of views used.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import Task


def answer_times(task: Task, commits: Sequence[Tuple[float, int]]) -> Optional[Tuple[float, float, int]]:
    """Return (F_prog, F_batch, n_used) or None if some required view never committed.

    `commits` is a list of (commit_time, vid). Views are consumed in commit order;
    the answer step starts once every required view has been processed, so the
    views used are the first n commits, where n is the position of the last
    required view. Optional views committing later are not used.
    """
    if not commits:
        return None
    order = sorted(commits)
    req = set(task.required_vids)
    if not req.issubset({vid for _, vid in order}):
        return None
    if req:
        n = max(i + 1 for i, (_, vid) in enumerate(order) if vid in req)
    else:
        n = len(order)
    taus = [tau for tau, _ in order[:n]]
    gs = [task.g_at(j) for j in range(1, n + 1)]
    f_prog = task.h + max(taus[j] + sum(gs[j:]) for j in range(n))
    f_batch = taus[-1] + sum(gs) + task.h
    return f_prog, f_batch, n


def prefix_outcome(taus: np.ndarray, bits: np.ndarray, g: np.ndarray, h_tab: np.ndarray,
                   u_tab: np.ndarray, D: float, exec_mode: str = "progressive",
                   t_min=None, f0: float = 0.0) -> Dict[str, np.ndarray]:
    """Vectorised executor rule with deadline fallback (Section 4.5, 'simulate the pipeline').

    Rows are scenarios (rollouts / subsets). `taus` (R, n): commit times of the task's
    views (inf = never commits), in any order; `bits` (R, n): the utility bit of each
    view; `g` (n,): position-based GPU times g_{k,1..n}; `h_tab`, `u_tab`: tables over
    bitmasks; `t_min` (R,) or None: earliest time at which the answer step may start
    (e.g. the termination time).

    Views are consumed in commit order (in-order pipeline, f_j = max(tau_(j), f_{j-1}) + g_j,
    f_0 = f0; batch: f_j = tau_(j) + sum_{l<=j} g_l). The task answers with the largest
    prefix S_n such that max(f_n, t_min) + h(S_n) <= D (the executor's deadline fallback:
    it never waits for a view that cannot be processed in time) and gets u(S_n).
    Returns nstar (R,), mask (R,), u (R,), T_ans (R,), stage_end (R, n) per input column
    (inf if not committed), used (R, n) per input column, order (R, n).
    """
    taus = np.asarray(taus, dtype=float)
    R, n = taus.shape
    out = {}
    if n == 0:
        tm = np.zeros(R) if t_min is None else np.asarray(t_min, dtype=float)
        out.update(nstar=np.zeros(R, dtype=np.int64), mask=np.zeros(R, dtype=np.int64), u=np.zeros(R),
                   T_ans=np.full(R, D), stage_end=np.zeros((R, 0)), used=np.zeros((R, 0), bool),
                   order=np.zeros((R, 0), dtype=np.int64))
        return out
    order = np.argsort(taus, axis=1, kind="stable")
    tau_s = np.take_along_axis(taus, order, axis=1)
    bit_s = np.take_along_axis(np.asarray(bits, dtype=np.int64), order, axis=1)
    cum_mask = np.bitwise_or.accumulate(bit_s, axis=1)
    g = np.asarray(g, dtype=float)[:n]
    f = np.empty((R, n))
    if exec_mode == "progressive":
        prev = np.full(R, float(f0))
        for j in range(n):
            prev = np.maximum(tau_s[:, j], prev) + g[j]
            f[:, j] = prev
    else:
        f = tau_s + np.cumsum(g)[None, :]
        f = np.maximum(f, float(f0))
    tm = np.zeros((R, 1)) if t_min is None else np.asarray(t_min, dtype=float).reshape(R, 1)
    F = np.maximum(f, tm) + h_tab[cum_mask]
    feas = np.isfinite(tau_s) & (F <= D + 1e-9)
    # F is non-decreasing along j (f non-decreasing, h non-decreasing in |S|), so feasibility is a prefix
    nstar = np.minimum(feas.sum(axis=1), np.isfinite(tau_s).sum(axis=1))
    has = nstar > 0
    idx = np.maximum(nstar - 1, 0)
    mask = np.where(has, cum_mask[np.arange(R), idx], 0)
    u = u_tab[mask]
    T_ans = np.where(has, F[np.arange(R), idx], D)
    used_s = np.arange(n)[None, :] < nstar[:, None]
    stage_end = np.empty_like(f)
    np.put_along_axis(stage_end, order, f, axis=1)
    used = np.empty_like(used_s)
    np.put_along_axis(used, order, used_s, axis=1)
    stage_end = np.where(np.isfinite(taus), stage_end, np.inf)
    out.update(nstar=nstar, mask=mask, u=u, T_ans=T_ans, stage_end=stage_end, used=used, order=order)
    return out


def staged_deadlines(task: Task, n: Optional[int] = None) -> List[float]:
    """theta_j for j = 1..n (Theorem 2)."""
    if n is None:
        n = task.m
    return [task.theta(j, n) for j in range(1, n + 1)]


def demand_test(tasks: Sequence[Task], airtimes: Dict[int, float]) -> bool:
    """Feasibility condition (eq. demand) of Theorem 2(iii) for constant rates.

    airtimes[vid] = L_v / rho_{i_v}. For all t1 < t2:
        sum_{k: alpha_k >= t1} sum_{j <= n_k(t2)} p_{k,[j]} <= t2 - t1,
    where n_k(t) = #{j : theta_{k,j} <= t} and p_{k,[j]} is the j-th smallest airtime.
    It suffices to check t1 over arrivals and t2 over staged deadlines.
    """
    per_task = []
    for k in tasks:
        p = sorted(airtimes[v.vid] for v in k.views)
        th = staged_deadlines(k)
        per_task.append((k.arrival, p, th))
    t1s = sorted({a for a, _, _ in per_task})
    t2s = sorted({x for _, _, th in per_task for x in th if math.isfinite(x)})
    for t1 in t1s:
        for t2 in t2s:
            # a staged deadline at or before the release (t2 <= t1) leaves an interval of
            # non-positive length: any positive demand there is infeasible.
            demand = 0.0
            for a, p, th in per_task:
                if a < t1:
                    continue
                n = sum(1 for x in th if x <= t2)
                demand += sum(p[:n])
            if demand > max(t2 - t1, 0.0) + 1e-9:
                return False
    return True
