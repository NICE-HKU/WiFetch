"""Event-driven simulation of one preemptive airtime resource.

Events: task arrival, write commit, rate breakpoint of a source with an active
write, task abandonment (deadline or staged deadline passed), and the horizon.
Between events every granted write is served at share * rho_i(t) (Assumption 1),
so the next commit time is known exactly and no time stepping is needed.

Abandonment (`abandon`):
  "none"     never drop a write; the run ends at the horizon.
  "deadline" drop the remaining writes of a task once t >= D_k (the task cannot
             answer on time any more; only the task deadline is used, which every
             per-write policy also knows).
  "staged"   drop a task once the staged deadline of its next commit position has
             passed (theta_{k, c+1} < t with c views committed), i.e. once it is
             infeasible under progressive execution. Uses task membership.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .model import Instance, Task, View
from .pipeline import answer_times
from .policies import Policy, SchedView


@dataclass
class TaskResult:
    tid: int
    commits: List[Tuple[float, int]]       # (tau, vid) in commit order
    f_prog: Optional[float]                # answer time, progressive (None if never answerable)
    f_batch: Optional[float]               # answer time, batch
    n_used: int
    on_time: bool                          # under the run's exec_mode
    on_time_prog: bool
    on_time_batch: bool
    airtime: float                         # airtime spent on this task's writes
    wasted_airtime: float                  # airtime on writes not used by an on-time answer
    dropped_at: Optional[float]


@dataclass
class RunResult:
    tasks: Dict[int, TaskResult]
    total_airtime: float
    wasted_airtime: float
    horizon: float
    exec_mode: str

    @property
    def n_tasks(self):
        return len(self.tasks)

    @property
    def n_on_time(self):
        return sum(1 for r in self.tasks.values() if r.on_time)

    @property
    def completion_rate(self):
        return self.n_on_time / max(1, self.n_tasks)

    @property
    def wasted_fraction(self):
        return self.wasted_airtime / self.total_airtime if self.total_airtime > 0 else 0.0


class Simulator:
    def __init__(self, inst: Instance, policy: Policy, exec_mode: str = "progressive",
                 abandon: str = "deadline", horizon: Optional[float] = None,
                 seed: int = 0, rel_eps: float = 1e-9):
        assert exec_mode in ("progressive", "batch")
        assert abandon in ("none", "deadline", "staged")
        self.inst = inst
        self.policy = policy
        self.exec_mode = exec_mode
        self.abandon = abandon
        self.rel_eps = rel_eps
        self.tasks: Dict[int, Task] = inst.task_by_id()
        self.views: Dict[int, View] = inst.view_by_id()
        self.rates = inst.rates
        rng = np.random.default_rng(seed)
        vids = sorted(self.views)
        self.tiebreak: Dict[int, float] = dict(zip(vids, rng.random(len(vids))))
        if horizon is None:
            fin = [t.deadline for t in inst.tasks if math.isfinite(t.deadline)]
            horizon = max(fin) if fin else math.inf
        self.horizon = horizon
        # dynamic state
        self.t = 0.0
        self.remaining: Dict[int, float] = {}
        self.airtime_used: Dict[int, float] = {v: 0.0 for v in self.views}
        self.commit_time: Dict[int, float] = {}
        self.backlog: Dict[int, int] = {}
        self.n_committed: Dict[int, int] = {t: 0 for t in self.tasks}
        self.active_by_task: Dict[int, List[int]] = {t: [] for t in self.tasks}
        self.commits: Dict[int, List[Tuple[float, int]]] = {t: [] for t in self.tasks}
        self.dropped_at: Dict[int, Optional[float]] = {t: None for t in self.tasks}
        self._arrivals = sorted(inst.tasks, key=lambda k: (k.arrival, k.tid))
        self._arr_idx = 0
        self._view = SchedView(self)

    # ---- helpers used by policies ----
    def rate_now(self, source: int) -> float:
        return self.rates[source].rate(self.t)

    # ---- event helpers ----
    def _admit_arrivals(self):
        while self._arr_idx < len(self._arrivals) and self._arrivals[self._arr_idx].arrival <= self.t + 1e-12:
            k = self._arrivals[self._arr_idx]
            self._arr_idx += 1
            for v in k.views:
                self.remaining[v.vid] = float(v.size)
                self.backlog[v.source] = self.backlog.get(v.source, 0) + 1
                self.active_by_task[k.tid].append(v.vid)

    def _next_arrival(self) -> float:
        if self._arr_idx < len(self._arrivals):
            return self._arrivals[self._arr_idx].arrival
        return math.inf

    def _drop_time(self, tid: int) -> float:
        """Time at which the task's remaining writes are abandoned."""
        k = self.tasks[tid]
        if self.abandon == "none":
            return math.inf
        if self.abandon == "deadline":
            return k.deadline
        # staged: next position's staged deadline (progressive execution)
        c = self.n_committed[tid]
        if c >= k.m:
            return math.inf
        return k.theta(c + 1)

    def _drop_task(self, tid: int):
        for vid in self.active_by_task[tid]:
            v = self.views[vid]
            self.backlog[v.source] -= 1
            del self.remaining[vid]
        self.active_by_task[tid] = []
        self.dropped_at[tid] = self.t

    def _apply_drops(self):
        for tid, vids in self.active_by_task.items():
            if vids and self._drop_time(tid) <= self.t + 1e-12:
                self._drop_task(tid)

    def _commit(self, vid: int):
        v = self.views[vid]
        self.remaining.pop(vid)
        self.backlog[v.source] -= 1
        self.active_by_task[v.task].remove(vid)
        self.n_committed[v.task] += 1
        self.commit_time[vid] = self.t
        self.commits[v.task].append((self.t, vid))

    # ---- main loop ----
    def run(self) -> RunResult:
        while True:
            self._admit_arrivals()
            self._apply_drops()
            active = list(self.remaining.keys())
            if not active and self._next_arrival() == math.inf:
                break
            if self.t >= self.horizon:
                break
            # grant decision
            served: Dict[int, float] = {}
            dt_commit = math.inf
            if active:
                keys = {vid: self.policy.key(vid, self._view) for vid in active}
                kmin = min(keys.values())
                if self.policy.share_ties:
                    chosen = [vid for vid in active if keys[vid] == kmin]
                else:
                    chosen = [min(active, key=lambda u: (keys[u], self.tiebreak[u], u))]
                share = 1.0 / len(chosen)
                for vid in chosen:
                    r = share * self.rate_now(self.views[vid].source)
                    served[vid] = r
                    if r > 0:
                        dt_commit = min(dt_commit, self.remaining[vid] / r)
            # next event
            t_next = min(self.t + dt_commit, self._next_arrival(), self.horizon)
            for vid in active:
                tid = self.views[vid].task
                t_next = min(t_next, self._drop_time(tid))
            sources = {self.views[vid].source for vid in active}
            for s in sources:
                t_next = min(t_next, self.rates[s].next_change(self.t))
            if t_next < self.t:
                t_next = self.t
            dt = t_next - self.t
            # advance
            for vid, r in served.items():
                self.remaining[vid] -= r * dt
                self.airtime_used[vid] += (1.0 / len(served)) * dt
            self.t = t_next
            # commits (within tolerance)
            for vid in list(served):
                if self.remaining[vid] <= self.rel_eps * self.views[vid].size:
                    self._commit(vid)
            if dt == 0 and not served and self._next_arrival() > self.t and self.t < self.horizon:
                # nothing to serve and nothing to wait for except drops: jump to the next arrival
                nxt = self._next_arrival()
                if nxt == math.inf:
                    break
                self.t = nxt
        return self._result()

    def _result(self) -> RunResult:
        results: Dict[int, TaskResult] = {}
        total = 0.0
        wasted = 0.0
        for k in self.inst.tasks:
            vids = [v.vid for v in k.views]
            air = sum(self.airtime_used[v] for v in vids)
            total += air
            at = answer_times(k, self.commits[k.tid])
            if at is None:
                f_prog = f_batch = None
                n_used = 0
                ok_p = ok_b = False
            else:
                f_prog, f_batch, n_used = at
                ok_p = f_prog <= k.deadline + 1e-9
                ok_b = f_batch <= k.deadline + 1e-9
            ok = ok_p if self.exec_mode == "progressive" else ok_b
            if ok:
                used = {vid for _, vid in sorted(self.commits[k.tid])[:n_used]}
                w = sum(self.airtime_used[v] for v in vids if v not in used)
            else:
                w = air
            wasted += w
            results[k.tid] = TaskResult(
                tid=k.tid, commits=list(self.commits[k.tid]), f_prog=f_prog, f_batch=f_batch,
                n_used=n_used, on_time=ok, on_time_prog=ok_p, on_time_batch=ok_b,
                airtime=air, wasted_airtime=w, dropped_at=self.dropped_at[k.tid],
            )
        return RunResult(tasks=results, total_airtime=total, wasted_airtime=wasted,
                         horizon=self.horizon, exec_mode=self.exec_mode)


def simulate(inst: Instance, policy: Policy, **kw) -> RunResult:
    return Simulator(inst, policy, **kw).run()
