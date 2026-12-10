"""Exact references on small slotted instances (Theorem 3 and the offline optimum).

Small instances use slot units (delta = 1), integer byte levels and integer
level rates per channel state, g = 0 and a constant answer step h_k (slots), no
memory limit (mu = 0; the drain / quarantine states of the per-task state then
carry no value and are collapsed). On such instances:

* `per_task_dp(task, ...)` solves the priced per-task problem V_k(lambda) of
  eq. (pertask) by backward induction over the state (s_v)_v, X, omega, t of
  eq. (state) (Theorem 3(ii)); `lagrangian_bound` minimises
  L(lambda) = lambda H + sum_k V_k(lambda) over lambda >= 0 (Theorem 3(i)),
  which upper-bounds the expected number of timely-correct answers of every
  non-anticipating policy.
* `offline_optimum(inst)` is the clairvoyant optimum for the realised channel
  path (DP over the joint remaining-level state), another upper bound.
* `DPPricedScheduler` runs the per-task priced policy of Theorem 3(iii) online:
  the slot goes to the write with the largest priced advantage Psi_w if it
  exceeds lambda.

`make_small_instance` generates such instances as `SlotInstance`s that the
engine runs with carry_over=False, so that the engine, the DP and the offline
optimum share one model.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .channel import MarkovChannel
from .engine import ACTIVE, Engine, Scheduler, SlotInstance, TaskRun
from .model import Task, View
from .utility import AnswerStep, Utility


# ----------------------------------------------------------------------------- instances
def make_small_instance(rng: np.random.Generator, K: int = 4, m: int = 2, H: int = 14,
                        size_lo: int = 2, size_hi: int = 6, rates=((1, 3), (1, 2), (2, 4)),
                        p_stay: float = 0.75, mode: str = "optional", slack=(1.0, 2.0)) -> SlotInstance:
    """K tasks of m views on distinct sources; 2-state Markov channels with integer level
    rates; sizes in levels; arrivals in [0, H/3]; deadlines leave slack x the nominal airtime
    after the arrival (plus h and one slot), capped at H - 1."""
    N = K * m
    channels: Dict[int, MarkovChannel] = {}
    for i in range(N):
        r = rates[int(rng.integers(len(rates)))]
        P = np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]])
        channels[i] = MarkovChannel([float(r[0]), float(r[1])], P, 1.0, name=f"s{i}")
    tasks = []
    vid = 0
    for k in range(K):
        srcs = list(range(k * m, (k + 1) * m))
        sizes = [int(rng.integers(size_lo, size_hi + 1)) for _ in srcs]
        if mode == "fixed":
            req = set(range(m))
        else:
            req = set(rng.choice(m, int(rng.integers(1, m)), replace=False).tolist()) if m > 1 else {0}
        views = [View(vid + j, k, srcs[j], float(sizes[j]), required=(j in req)) for j in range(m)]
        vids = [v.vid for v in views]
        if mode == "fixed":
            ut = Utility.required_only(vids, float(rng.uniform(0.6, 1.0)))
        else:
            ut = Utility.mixed(vids, [v.vid for v in views if v.required], float(rng.uniform(0.4, 0.7)),
                               float(rng.uniform(0.8, 1.0)), 0.5)
        a = int(rng.integers(0, max(1, H // 3)))
        nominal = sum(sizes[j] / channels[srcs[j]].mean_rate() for j in range(m))
        h = int(rng.integers(0, 2))
        D = a + h + int(math.ceil(nominal * float(rng.uniform(*slack)))) + 1
        D = min(D, H - 1)
        tasks.append(Task(k, float(a), float(D), views, g=[0.0] * m, h=float(h), utility=ut,
                          answer_step=AnswerStep(float(h), 0.0)))
        vid += m
    paths = {i: channels[i].sample_path(rng, H + 1) for i in range(N)}
    return SlotInstance(tasks, channels, paths, 1.0, H + 1, mbar=math.inf, delta_g=0.0, name="small")


# ----------------------------------------------------------------------------- per-task DP
class TaskDP:
    """Backward induction for one task at price lambda (slot units, g = 0, constant h)."""

    def __init__(self, task: Task, channels: Dict[int, MarkovChannel], H: int, lam: float):
        self.task = task
        self.H = H
        self.lam = lam
        self.m = task.m
        self.sizes = [int(round(v.size)) for v in task.views]
        self.srcs = [v.source for v in task.views]
        self.chs = [channels[s] for s in self.srcs]
        self.radix_L = [s + 1 for s in self.sizes]                     # levels 0..size
        self.nL = int(np.prod(self.radix_L))
        self.radix_X = [c.S for c in self.chs]
        self.nX = int(np.prod(self.radix_X))
        # decode level index -> per-view remaining
        L = np.arange(self.nL)
        self.lev = np.zeros((self.nL, self.m), dtype=np.int64)
        for j in range(self.m):
            self.lev[:, j] = L % self.radix_L[j]
            L = L // self.radix_L[j]
        X = np.arange(self.nX)
        self.xs = np.zeros((self.nX, self.m), dtype=np.int64)
        for j in range(self.m):
            self.xs[:, j] = X % self.radix_X[j]
            X = X // self.radix_X[j]
        # joint channel transition (sources distinct, independent)
        PJ = np.ones((self.nX, self.nX))
        for j, ch in enumerate(self.chs):
            PJ = PJ * ch.P[self.xs[:, j][:, None], self.xs[:, j][None, :]]
        self.PJ = PJ
        # utility of the committed set per level index
        ut = task.utility
        masks = np.zeros(self.nL, dtype=np.int64)
        for j, v in enumerate(task.views):
            masks |= np.where(self.lev[:, j] == 0, ut.bit(v.vid), 0)
        self.u_of_L = ut.table[masks]
        # next level index when view j is granted in channel state x
        self.stride = np.cumprod([1] + self.radix_L[:-1])
        self.next_idx = []
        for j, ch in enumerate(self.chs):
            c = np.rint(ch.rates).astype(np.int64)                     # levels per slot
            nxt = np.zeros((self.nL, ch.S), dtype=np.int64)
            for x in range(ch.S):
                newlev = np.maximum(self.lev[:, j] - c[x], 0)
                nxt[:, x] = np.arange(self.nL) + (newlev - self.lev[:, j]) * self.stride[j]
            self.next_idx.append(nxt)
        self.V: List[np.ndarray] = []
        self.solve()

    def solve(self):
        a = int(self.task.arrival)
        t_ans = int(self.task.deadline - self.task.h)                 # last slot at which answering is on time
        H = self.H
        V = [None] * (H + 2)
        V[H + 1] = np.zeros((self.nL, self.nX))
        for t in range(H, -1, -1):
            W = V[t + 1] @ self.PJ.T                                     # E[V_{t+1} | X]
            if t < a:
                V[t] = W
                continue
            best = W.copy()                                              # idle
            for j in range(self.m):
                xj = self.xs[:, j]
                Q = -self.lam + W[self.next_idx[j][:, xj], np.arange(self.nX)[None, :]]
                Q = np.where((self.lev[:, j] > 0)[:, None], Q, -np.inf)
                best = np.maximum(best, Q)
            if t <= t_ans:
                best = np.maximum(best, self.u_of_L[:, None])           # answer now, done
            else:
                best = np.zeros_like(best)                               # too late: nothing more to gain
            V[t] = best
        self.V = V

    def state_index(self, remaining: Sequence[float], states: Sequence[int]) -> Tuple[int, int]:
        Li = 0
        for j in range(self.m):
            Li += int(max(0, math.ceil(remaining[j] - 1e-9))) * self.stride[j]
        Xi = 0
        s = 1
        for j in range(self.m):
            Xi += int(states[j]) * s
            s *= self.radix_X[j]
        return Li, Xi

    def value0(self, states0: Sequence[int]) -> float:
        Li, Xi = self.state_index(self.sizes, states0)
        return float(self.V[0][Li, Xi])

    def advantages(self, t: int, remaining: Sequence[float], states: Sequence[int]) -> List[float]:
        """Psi_w = Q(grant w) - Q(idle) at slot t, excluding the slot's airtime charge."""
        Li, Xi = self.state_index(remaining, states)
        W = self.V[t + 1] @ self.PJ.T
        idle = W[Li, Xi]
        out = []
        for j in range(self.m):
            if remaining[j] <= 0:
                out.append(-math.inf)
                continue
            nl = self.next_idx[j][Li, states[j]]
            out.append(float(W[nl, Xi] - idle))
        return out


def lagrangian_bound(inst: SlotInstance, lam_grid: Optional[Sequence[float]] = None) -> Tuple[float, float, Dict[float, float]]:
    """min_lambda [lambda H + sum_k V_k(lambda)] (mu = 0: memory is not binding on small
    instances). Returns (L*, lambda*, {lambda: L(lambda)})."""
    H = inst.n_slots - 1
    x0 = {s: int(inst.paths[s][0]) for s in inst.channels}
    # airtime constraint summed over the usable slots only (first arrival .. last answer slot)
    H_eff = max(int(k.deadline - k.h) for k in inst.tasks) - min(int(k.arrival) for k in inst.tasks)

    def L(lam):
        tot = lam * H_eff
        for k in inst.tasks:
            dp = TaskDP(k, inst.channels, H, lam)
            tot += dp.value0([x0[v.source] for v in k.views])
        return tot

    umax = max(k.utility.max_value() for k in inst.tasks)
    if lam_grid is None:
        lam_grid = np.linspace(0.0, umax, 21)
    vals = {float(l): L(float(l)) for l in lam_grid}
    best = min(vals, key=vals.get)
    # local refinement (L is convex piecewise linear)
    step = float(lam_grid[1] - lam_grid[0]) if len(lam_grid) > 1 else umax / 20
    for _ in range(4):
        step /= 2
        for l in (best - step, best + step):
            if l >= 0 and l not in vals:
                vals[l] = L(l)
        best = min(vals, key=vals.get)
    return vals[best], best, vals


# ----------------------------------------------------------------------------- offline optimum
def offline_optimum(inst: SlotInstance) -> float:
    """Clairvoyant optimum for the realised path: DP over the joint remaining-level state."""
    H = inst.n_slots - 1
    views = [v for k in inst.tasks for v in k.views]
    J = len(views)
    sizes = [int(round(v.size)) for v in views]
    radix = [s + 1 for s in sizes]
    nS = int(np.prod(radix))
    stride = np.cumprod([1] + radix[:-1])
    S = np.arange(nS)
    lev = np.zeros((nS, J), dtype=np.int64)
    for j in range(J):
        lev[:, j] = S % radix[j]
        S = S // radix[j]
    task_of = [v.task for v in views]
    tasks = {k.tid: k for k in inst.tasks}
    reward_at: Dict[int, List[int]] = {}
    for k in inst.tasks:
        reward_at.setdefault(int(k.deadline - k.h), []).append(k.tid)
    masks = {k.tid: np.zeros(nS, dtype=np.int64) for k in inst.tasks}
    for j, v in enumerate(views):
        masks[v.task] |= np.where(lev[:, j] == 0, tasks[v.task].utility.bit(v.vid), 0)
    V = np.zeros(nS)
    for t in range(H, -1, -1):
        r = np.zeros(nS)
        for tid in reward_at.get(t, []):
            r += tasks[tid].utility.table[masks[tid]]
        best = V.copy()
        for j, v in enumerate(views):
            k = tasks[v.task]
            if t < k.arrival or t >= int(k.deadline - k.h):
                continue
            c = int(round(inst.channels[v.source].rates[int(inst.paths[v.source][t])]))
            newlev = np.maximum(lev[:, j] - c, 0)
            nxt = np.arange(nS) + (newlev - lev[:, j]) * stride[j]
            best = np.maximum(best, V[nxt])
        V = r + best
    return float(V[nS - 1])


# ----------------------------------------------------------------------------- DP-priced policy
class DPPricedScheduler(Scheduler):
    """Theorem 3(iii): grant the slot to argmax_w Psi_w if max Psi_w >= lambda (per-task
    DP values at a fixed lambda, tasks coupled only through the single slot)."""
    name = "DP-priced"

    def __init__(self, lam: float):
        self.lam = lam
        self.dps: Dict[int, TaskDP] = {}

    def on_start(self, eng: Engine):
        H = eng.n_slots - 1
        for k in eng.inst.tasks:
            self.dps[k.tid] = TaskDP(k, eng.channels, H, self.lam)

    def epoch(self, eng: Engine):
        for tr in eng.active_runs():
            if tr.P:
                eng.reserve(tr, list(tr.P))
            if not tr.R and not tr.P:
                eng.terminate(tr, "complete")

    def sequence(self, eng: Engine) -> List[int]:
        t = eng.slot
        best, best_vid = -math.inf, None
        for tr in eng.active_runs():
            if not tr.R:
                continue
            dp = self.dps[tr.task.tid]
            rem = [tr.remaining.get(v.vid, 0.0) if tr.slot[v.vid] in ("RESERVED", "WRITING") else 0.0 for v in tr.task.views]
            st = [eng.state_now(v.source) for v in tr.task.views]
            if t + 1 >= len(dp.V):
                continue
            psi = dp.advantages(t, rem, st)
            for j, v in enumerate(tr.task.views):
                if v.vid in tr.R and psi[j] > best:
                    best, best_vid = psi[j], v.vid
        if best_vid is not None and best >= self.lam - 1e-12:
            return [best_vid]
        return []


def realised_value(eng: Engine) -> float:
    return sum(tr.u_real for tr in eng.runs.values() if tr.on_time)
