"""Task / view / instance data structures.

Units are free but must be consistent: sizes in bytes, rates in bytes per
second, times in seconds is the convention used by the experiments.

Extensions for the scheduler (Section 4.5): a task may carry a utility
u_k(S) over subsets of its views (`utility`, see utility.py), a set-dependent
answer step h_k(S) (`answer_step`), scheduler-visible metadata (`meta`: task
type, per-view pose, ...), and memory parameters (`kappa_st`: model state per
consumed view, `m_ws`: execution workspace). Without them the task behaves as
in E1-E3: all required views, constant h.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .rates import RateProcess
from .utility import AnswerStep, Utility


@dataclass
class View:
    """One candidate view = one remote write from one source."""
    vid: int                 # global write id (unique over the instance)
    task: int                # owning task id
    source: int              # source id (one write per source per task)
    size: float              # L_v, bytes
    required: bool = True    # required (task needs it) or optional
    pose: float = 0.0        # scheduler-visible metadata (part of Z_k)


@dataclass
class Task:
    tid: int
    arrival: float                 # alpha_k
    deadline: float                # D_k (math.inf allowed)
    views: List[View]
    g: Sequence[float]             # g[j-1] = GPU time of the j-th committed view (position-based)
    h: float = 0.0                 # answer step after the last used view (constant part)
    utility: Optional[Utility] = None      # u_k(S); default: required views, ubar = 1
    utility_hat: Optional[Utility] = None  # scheduler-visible estimate û_k(S) (same vids); default: = utility
    utility_hat_lo: Optional[Utility] = None   # pessimistic û (e.g. Wilson lower bound per cell); default: = utility_hat
    utility_hat_hi: Optional[Utility] = None   # optimistic û; default: = utility_hat
    answer_step: Optional[AnswerStep] = None   # h_k(S); default: constant h
    meta: dict = field(default_factory=dict)   # Z_k: task type, question embedding, ...
    kappa_st: float = 0.0          # model-state memory per consumed view (bytes)
    m_ws: float = 0.0              # execution workspace (bytes), held from first reservation to answer

    def __post_init__(self):
        if self.utility is None:
            vids = [v.vid for v in self.views]
            req = [v.vid for v in self.views if v.required]
            if len(req) == len(vids):
                self.utility = Utility.required_only(vids, 1.0)
            else:
                # required subset all-or-nothing, optional views add nothing by default
                self.utility = Utility.mixed(vids, req, 1.0, 1.0, 0.5)
        if self.utility_hat is not None:
            assert self.utility_hat.vids == self.utility.vids, "utility_hat must index the same views"
        if self.answer_step is None:
            self.answer_step = AnswerStep(self.h, 0.0)

    @property
    def m(self) -> int:
        return len(self.views)

    @property
    def required_vids(self) -> List[int]:
        return [v.vid for v in self.views if v.required]

    def g_at(self, j: int) -> float:
        """GPU time of position j (1-based). Beyond the given list, repeat the last value."""
        if not self.g:
            return 0.0
        return float(self.g[min(j, len(self.g)) - 1])

    def h_of(self, n_views: int) -> float:
        return self.answer_step.value(n_views)

    def theta(self, j: int, n: Optional[int] = None) -> float:
        """Staged commit deadline of the j-th commit (1-based) when n views are used:
        theta_j = D - h(n) - sum_{l=j}^{n} g_l   (Theorem 2; bundle-dependent, Sec. 4.5)."""
        if n is None:
            n = self.m
        return self.deadline - self.h_of(n) - sum(self.g_at(l) for l in range(j, n + 1))


@dataclass
class Instance:
    tasks: List[Task]
    rates: Dict[int, RateProcess]        # source id -> rate process (event-driven simulator)
    name: str = ""
    meta: dict = field(default_factory=dict)

    def views(self) -> List[View]:
        return [v for t in self.tasks for v in t.views]

    def view_by_id(self) -> Dict[int, View]:
        return {v.vid: v for v in self.views()}

    def task_by_id(self) -> Dict[int, Task]:
        return {t.tid: t for t in self.tasks}
