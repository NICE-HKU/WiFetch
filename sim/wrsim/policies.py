"""Grant policies. Each policy ranks every active (arrived, uncommitted, not
dropped) write with a sortable key; the simulator grants the whole channel to
the minimum key, or shares it equally among all minimum keys when the policy
declares `share_ties` (Definition 'size/backlog priority': equal share among
equal ranks).

Keys see the scheduler state through `SchedView`:
  st.t                      current time
  st.remaining[vid]         remaining bytes
  st.rate(source)           current goodput of a source
  st.backlog[source]        number of outstanding writes of the source
  st.committed[tid]         number of views of the task already committed
  st.remaining_vids[tid]    active (uncommitted) vids of the task
  st.tb[vid]                a per-instance random tie-break value in [0,1)
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .model import Task, View


class SchedView:
    """Read-only view of the simulator state offered to policies."""

    def __init__(self, sim):
        self._sim = sim

    @property
    def t(self):
        return self._sim.t

    @property
    def remaining(self):
        return self._sim.remaining

    @property
    def backlog(self):
        return self._sim.backlog

    @property
    def committed(self):
        return self._sim.n_committed

    @property
    def remaining_vids(self):
        return self._sim.active_by_task

    @property
    def tb(self):
        return self._sim.tiebreak

    def rate(self, source: int) -> float:
        return self._sim.rate_now(source)

    def task(self, tid: int) -> Task:
        return self._sim.tasks[tid]

    def view(self, vid: int) -> View:
        return self._sim.views[vid]

    def airtime(self, vid: int) -> float:
        """Remaining airtime of a write at the current rate of its source."""
        v = self._sim.views[vid]
        r = self.rate(v.source)
        return self._sim.remaining[vid] / r if r > 0 else math.inf


class Policy:
    name = "base"
    share_ties = False          # equal share among equal ranks (Pi_SB) or strict order
    dependency_aware = False    # uses task membership

    def key(self, vid: int, st: SchedView) -> tuple:
        raise NotImplementedError

    def __repr__(self):
        return self.name


class FIFO(Policy):
    """Writes in order of task arrival; ties by the random tie-break (no task knowledge)."""
    name = "FIFO"

    def key(self, vid, st):
        v = st.view(vid)
        return (st.task(v.task).arrival, st.tb[vid])


class StormStyle(Policy):
    """STORM transplanted to a wireless uplink (class Pi_SB): smallest remaining
    bytes first, then smallest per-source backlog; equal ranks share airtime."""
    name = "STORM-style"
    share_ties = True

    def __init__(self, bytes_quantum: float = 0.0):
        # optional quantisation of remaining bytes so near-ties share the channel
        self.q = bytes_quantum

    def key(self, vid, st):
        v = st.view(vid)
        rem = st.remaining[vid]
        if self.q > 0:
            rem = math.ceil(rem / self.q) * self.q
        return (rem, st.backlog[v.source])


class SRPTAirtime(Policy):
    """Shortest remaining airtime first (global SAF): remaining bytes / current rate."""
    name = "SRPT-airtime"

    def key(self, vid, st):
        return (st.airtime(vid), st.tb[vid])


class EDFWrite(Policy):
    """Per-write EDF on the owning task's deadline (dependency-oblivious)."""
    name = "EDF-write"

    def key(self, vid, st):
        v = st.view(vid)
        return (st.task(v.task).deadline, st.tb[vid])


def _saf_rank(vid: int, st: SchedView) -> Tuple[int, float]:
    """Rank of `vid` among the remaining views of its task by remaining airtime
    (0 = shortest) and the task's total remaining airtime."""
    v = st.view(vid)
    vids = st.remaining_vids[v.task]
    airs = sorted((st.airtime(u), st.tb[u], u) for u in vids)
    total = sum(a for a, _, _ in airs)
    rank = next(i for i, (_, _, u) in enumerate(airs) if u == vid)
    return rank, total


class BundleSRPT(Policy):
    """Dependency-aware: shortest remaining *bundle* airtime first (sum over the
    task's remaining views), SAF within the task. Knows task membership but not
    staged deadlines."""
    name = "Bundle-SRPT"
    dependency_aware = True

    def key(self, vid, st):
        v = st.view(vid)
        rank, total = _saf_rank(vid, st)
        return (total, st.task(v.task).arrival, st.tb[vid] * 0 + v.task, rank)


class SEDFSAF(Policy):
    """SEDF-SAF (Theorem 2(iii)): within a task, label the remaining views in
    shortest-airtime-first order, continuing from the number already committed;
    the label at position j gets the staged deadline theta_{k,j}; EDF over labels.
    Labels are recomputed at every epoch (as Algorithm 1, Phase 3), which
    coincides with the static labeling under constant rates."""
    name = "SEDF-SAF"
    dependency_aware = True

    def key(self, vid, st):
        v = st.view(vid)
        task = st.task(v.task)
        rank, total = _saf_rank(vid, st)
        j = st.committed[v.task] + rank + 1
        # EDF over labels; equal staged deadlines go to the shorter remaining bundle
        # (any tie rule keeps Theorem 2(iii); this one helps under overload).
        return (task.theta(j), total, v.task, rank)


class FixedLabelEDF(Policy):
    """EDF over a *given* labeling: labels[vid] = position j (1-based) within its
    task; deadline theta_{k,j}. Used by the exhaustive check of Theorem 2(iii)."""
    name = "EDF-fixed-labels"
    dependency_aware = True

    def __init__(self, labels: Dict[int, int]):
        self.labels = labels

    def key(self, vid, st):
        v = st.view(vid)
        j = self.labels[vid]
        return (st.task(v.task).theta(j), v.task, j)


POLICIES = {
    "fifo": FIFO,
    "storm": StormStyle,
    "srpt_air": SRPTAirtime,
    "edf_write": EDFWrite,
    "bundle_srpt": BundleSRPT,
    "sedf_saf": SEDFSAF,
}
