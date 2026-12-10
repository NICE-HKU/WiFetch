"""Slotted execution engine for the scheduler experiments (E4/E5).

Time advances in slots of length delta. Per slot: arrivals, executor events
(GPU stage completions, answers, deadline fallback), a scheduler *epoch* when an
event occurred or the grant quantum expired (admission / continuation /
termination, Algorithm 1 Phases 1-2), sequencing (Phase 3, every slot), and
service of the granted write(s): one write holds the channel; when it commits
inside the slot the leftover airtime serves the next write in the grant order
(Assumption 1 at slot granularity).

Memory follows the slot lifecycle of Section 3.3:
  RESERVED -> WRITING -> COMMITTED -> CONSUMED -> FREE, and
  CANCELLED -> DRAINING (Delta_g) -> FREE.
M_k(t) (eq. mem) = reserved + in-flight (incl. draining) + committed raw + model state
(kappa_st per consumed view) + workspace (from the first reservation until the answer).
RESERVE succeeds only if sum_k M_k(t) + new slots <= Mbar.

Task phases: ACTIVE -> TERMINATING -> ANSWERING -> DONE. TERMINATE revokes the
remaining admitted views; the executor answers from the committed set as soon as
its GPU work completes (largest prefix that meets the deadline). An ACTIVE task
whose latest answer start D - h(S) falls in the current slot answers at D with
the processed prefix (deadline fallback) and its remaining writes are revoked.

E7 switches (defaults reproduce E4/E5 bit for bit):
  csi_lag_slots  the schedulers observe the channel state of `lag` slots ago (stale CSI);
                 service always uses the true state.
  gpu_mode       'independent' (Assumption 3: the GPU work of different tasks does not
                 interfere, stage ends in closed form) or 'shared': one GPU serves the
                 prefill stages of all tasks, non-preemptively, EDF on the staged deadline
                 of the view's position (Section 4.6), and the answer steps; with
                 `gpu_reserve` a stage may start only if it ends before the latest answer
                 start D - h of every fallback-feasible task (reserved answer budget), so
                 that no fallback is crowded out; without it the answer step queues.

Review-response switch R1 (default None reproduces everything bit for bit):
  decision_latency  the scheduler's own computation time. A decision epoch triggered at slot s
                 (event or quantum) is *issued* at s and *applied* at s + ceil(T_dec / delta):
                 during the lag no admission / revocation / termination happens and the grant
                 order of the slot before the issue is served unchanged (the last Phase 3
                 sequence); the applied epoch sees the channel state as of the issue slot (the
                 CSI it started from) and the task state at the application slot. T_dec is
                 drawn per epoch from a lognormal whose median and P95 are interpolated in the
                 number of ACTIVE tasks on a measured table (E7 (6), `e7_overhead.csv`):
                 spec = dict(kind='table', table=[(N, median_s, p95_s), ...], mult=1.0), or
                 dict(kind='const', value=seconds). `mult` scales every draw.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .channel import MarkovChannel
from .model import Task, View
from .pipeline import prefix_outcome

ACTIVE, TERMINATING, ANSWERING, DONE = "ACTIVE", "TERMINATING", "ANSWERING", "DONE"
FREE, RESERVED, WRITING, COMMITTED, CONSUMED, DRAINING, QUARANTINED = (
    "FREE", "RESERVED", "WRITING", "COMMITTED", "CONSUMED", "DRAINING", "QUARANTINED")


@dataclass
class SlotInstance:
    tasks: List[Task]
    channels: Dict[int, MarkovChannel]       # source id -> channel model
    paths: Dict[int, np.ndarray]             # source id -> channel state per slot (the realised path)
    delta: float
    n_slots: int
    mbar: float = math.inf                   # GPU memory capacity (bytes)
    delta_g: float = 0.0                     # drain + grace time of a revoked slot (seconds)
    name: str = ""
    meta: dict = field(default_factory=dict)


class TaskRun:
    """Runtime state of one task."""

    def __init__(self, task: Task):
        self.task = task
        # the scheduler reasons with the estimate û (utility_hat, if given); the executor's realised
        # utility (u_real, DCA) always comes from the ground-truth table of task.utility
        self.ut = task.utility_hat if task.utility_hat is not None else task.utility
        self.m = task.m
        self.u_tab = self.ut.table
        self.u_true_tab = task.utility.table
        # CI-aware readiness gain: pessimistic table for the gain of requesting views (admission), optimistic
        # table for the value of continuing (Phase 1 termination); both default to the point estimate
        self.u_tab_lo = task.utility_hat_lo.table if task.utility_hat_lo is not None else self.u_tab
        self.u_tab_hi = task.utility_hat_hi.table if task.utility_hat_hi is not None else self.u_tab
        self.h_tab = task.answer_step.table(self.m)
        self.bit = {v.vid: self.ut.bit(v.vid) for v in task.views}
        self.view = {v.vid: v for v in task.views}
        self.phase = ACTIVE
        self.S: List[int] = []                  # committed vids in commit order
        self.commits: List[Tuple[float, int]] = []
        self.P: List[int] = [v.vid for v in task.views]   # unadmitted candidates
        self.R: List[int] = []                  # admitted, uncommitted
        self.admitted = False                   # k in A
        self.slot: Dict[int, str] = {v.vid: FREE for v in task.views}
        self.remaining: Dict[int, float] = {}
        self.drain_until: Dict[int, float] = {}
        self.airtime: Dict[int, float] = {v.vid: 0.0 for v in task.views}
        self.stage_end: Dict[int, float] = {}   # progressive: f_j of each committed view
        self.gpu_free = 0.0
        self.reserved_any = False
        self.answer_time: Optional[float] = None
        self.term_time: Optional[float] = None
        self.u_real = 0.0
        self.on_time = False
        self.used: List[int] = []
        self.n_used = 0
        self.fallback = False
        self.n_revoked = 0
        self.n_bundles = 0
        self.memtime = 0.0
        self.cancelled: List[int] = []
        self.cancel_reason: Dict[int, str] = {}
        self.terminated_by: str = ""
        # shared-GPU mode (E7): views whose prefill stage has completed, answer-step bookkeeping
        self.processed: List[int] = []
        self.answer_req_t: Optional[float] = None
        self.answer_start: Optional[float] = None
        self.gpu_wait = 0.0

    # ---- derived ----
    @property
    def n_planned(self) -> int:
        return len(self.S) + len(self.R)

    def g_positions(self, n: int) -> np.ndarray:
        return np.array([self.task.g_at(j) for j in range(1, max(n, 1) + 1)], dtype=float)

    def known_arrays(self):
        tau = np.array([t for t, _ in self.commits], dtype=float)
        bits = np.array([self.bit[v] for _, v in self.commits], dtype=np.int64)
        return tau, bits

    def consumed_count(self, t: float) -> int:
        return sum(1 for v, f in self.stage_end.items() if f <= t + 1e-12)

    def outcome_now(self, t: float, exec_mode: str):
        """Executor outcome if the task answered from its committed views at time t."""
        tau, bits = self.known_arrays()
        o = prefix_outcome(tau[None, :], bits[None, :], self.g_positions(len(tau)), self.h_tab, self.u_true_tab,
                           self.task.deadline, exec_mode, t_min=np.array([t]))
        return o


class SchedView:
    """Adapter so that the per-write policies of policies.py run on the engine."""

    def __init__(self, eng: "Engine"):
        self.e = eng

    @property
    def t(self):
        return self.e.t

    @property
    def remaining(self):
        return self.e._remaining_view

    @property
    def backlog(self):
        return self.e._backlog

    @property
    def committed(self):
        return {tid: len(tr.S) for tid, tr in self.e.runs.items()}

    @property
    def remaining_vids(self):
        return {tid: list(tr.R) for tid, tr in self.e.runs.items()}

    @property
    def tb(self):
        return self.e.tiebreak

    def rate(self, source: int) -> float:
        return self.e.rate_now(source)

    def task(self, tid: int) -> Task:
        return self.e.tasks[tid]

    def view(self, vid: int) -> View:
        return self.e.views[vid]

    def airtime(self, vid: int) -> float:
        v = self.e.views[vid]
        r = self.rate(v.source)
        return self.e.runs[v.task].remaining[vid] / r if r > 0 else math.inf


class DecisionLatency:
    """T_dec sampler (R1): per epoch one lognormal draw whose median and P95 are interpolated (log scale,
    clamped at the ends) in the number of active tasks on a measured table of (N, median_s, p95_s);
    sigma = ln(P95 / median) / 1.6449. Own generator, so the engine's draws are untouched."""

    def __init__(self, spec: dict, seed: int = 0):
        self.mult = float(spec.get("mult", 1.0))
        self.rng = np.random.default_rng([int(seed), 991])
        if spec.get("kind", "table") == "const":
            self.const: Optional[float] = float(spec["value"])
            self.N = self.lmed = self.lp95 = None
        else:
            tab = sorted((float(a), float(b), float(c)) for a, b, c in spec["table"])
            assert tab and all(b > 0 and c > 0 for _, b, c in tab), tab
            self.const = None
            self.N = np.array([r[0] for r in tab])
            self.lmed = np.log(np.array([r[1] for r in tab]))
            self.lp95 = np.log(np.array([max(r[2], r[1]) for r in tab]))

    def params(self, n_active: int) -> Tuple[float, float]:
        """(median, P95) in seconds at `n_active` tasks (before `mult`)."""
        if self.const is not None:
            return self.const, self.const
        lm = float(np.interp(n_active, self.N, self.lmed))
        lp = float(np.interp(n_active, self.N, self.lp95))
        return math.exp(lm), math.exp(lp)

    def sample(self, n_active: int) -> float:
        if self.mult <= 0.0:
            return 0.0
        if self.const is not None:
            return self.mult * self.const
        lm = float(np.interp(n_active, self.N, self.lmed))
        lp = float(np.interp(n_active, self.N, self.lp95))
        sigma = max(lp - lm, 0.0) / 1.6448536269514722
        return self.mult * math.exp(lm + sigma * float(self.rng.standard_normal()))


class Scheduler:
    """Interface. `epoch` makes admission/termination decisions through the engine
    API (reserve / revoke / terminate); `sequence` returns the grant order."""
    name = "base"

    def on_start(self, eng: "Engine"):
        pass

    def on_arrival(self, eng: "Engine", tr: TaskRun):
        pass

    def epoch(self, eng: "Engine"):
        pass

    def sequence(self, eng: "Engine") -> List[int]:
        raise NotImplementedError

    def stats(self) -> dict:
        return {}


@dataclass
class RunMetrics:
    n_tasks: int
    dca: float                   # mean u * 1{on time}
    coverage: float              # fraction of tasks answered on time with u > 0
    apc: float                   # airtime per timely-correct answer (s)
    waf: float                   # wasted airtime fraction
    p95_latency: float           # 95th percentile of answer - arrival over timely tasks (s)
    mean_latency: float
    memtime_per_answer: float    # byte-seconds per timely-correct answer
    total_airtime: float
    revoked: int
    terminated_early: int
    fallbacks: int
    admitted_views: int
    extra: dict = field(default_factory=dict)
    gpu: dict = field(default_factory=dict)
    dec: dict = field(default_factory=dict)      # R1 decision-latency counters


class Engine:
    def __init__(self, inst: SlotInstance, scheduler: Scheduler, exec_mode: str = "progressive",
                 seed: int = 0, quantum: int = 10, carry_over: bool = True, horizon_slots: Optional[int] = None,
                 csi_lag_slots: int = 0, gpu_mode: str = "independent", gpu_reserve: bool = True,
                 decision_latency: Optional[dict] = None):
        assert exec_mode in ("progressive", "batch")
        assert gpu_mode in ("independent", "shared")
        # batch execution on the shared queue (R2, TCA-batch): a task's stages become eligible only once every planned
        # view has committed (tr.R empty), see _gpu_pick
        self.inst = inst
        self.sched = scheduler
        self.exec_mode = exec_mode
        self.csi_lag = int(csi_lag_slots)
        # R1: scheduler decision latency (None: decisions take effect in the slot they are triggered)
        self.dec_lat: Optional[DecisionLatency] = None
        if decision_latency is not None and float(decision_latency.get("mult", 1.0)) > 0.0:
            self.dec_lat = DecisionLatency(decision_latency, seed)
        self._dec_due: Optional[int] = None       # slot at which the pending decision is applied
        self._dec_issue: Optional[int] = None     # slot at which it was issued (CSI the scheduler started from)
        self._view_slot: Optional[int] = None     # state_now() is capped at this slot while an epoch runs
        self._last_order: List[int] = []
        self.dec_lags: List[float] = []           # T_dec of every issued epoch (seconds)
        self.dec_pending_slots = 0                # slots served on the frozen grant order
        self.dec_active: List[int] = []           # active tasks at every issue
        self.gpu_mode = gpu_mode
        self.gpu_reserve = gpu_reserve
        self.gpu_busy_until = 0.0
        self.gpu_job: Optional[Tuple[str, int, int]] = None     # ('stage', tid, vid) | ('answer', tid, -1)
        self.gpu_busy_time = 0.0
        self.gpu_late = 0            # answer steps requested with >= 1 processed view that completed after D
        self.gpu_dropped = 0         # committed views whose stage could no longer end before D - h
        self.gpu_blocked_slots = 0   # dispatch slots in which the reserve blocked an eligible stage
        # R2b: online estimate of the GPU queueing delay seen by the executor (EWMA over jobs, alpha = 0.1, i.e. the
        # last ~10 stages / answers: about one second at rho_GPU >= 1); 0 in the independent model. Read by schedulers
        # with `gpu_queue_aware` (Section 4.6: "g includes the measured queueing delay").
        self.gpu_queue_delay = 0.0
        self.gpu_qd_alpha = 0.1
        # R4d: measured utilisation logs for the slack-aware price floor (pure bookkeeping, no effect on the dynamics):
        # chan_busy_cum[s] = channel airtime used in slots 0..s-1 (in slots), gpu_busy_cum[s] = GPU busy time
        # allocated up to slot s (seconds; shared mode)
        self.chan_busy_cum: List[float] = [0.0]
        self.gpu_busy_cum: List[float] = [0.0]
        self.mem_cum: List[float] = [0.0]          # R4e: cumulative memory held (eq. mem, bytes x slots)
        self.delta = inst.delta
        self.n_slots = inst.n_slots if horizon_slots is None else horizon_slots
        self.quantum = quantum
        self.carry_over = carry_over
        self.tasks: Dict[int, Task] = {k.tid: k for k in inst.tasks}
        self.views: Dict[int, View] = {v.vid: v for k in inst.tasks for v in k.views}
        self.channels = inst.channels
        self.paths = inst.paths
        self.rng = np.random.default_rng(seed)
        vids = sorted(self.views)
        self.tiebreak: Dict[int, float] = dict(zip(vids, self.rng.random(len(vids))))
        self.runs: Dict[int, TaskRun] = {}
        self._arrivals = sorted(inst.tasks, key=lambda k: (k.arrival, k.tid))
        self._arr_idx = 0
        self.t = 0.0
        self.slot = 0
        self.events = 0
        self.last_epoch = -10 ** 9
        self.view_adapter = SchedView(self)
        self._remaining_view: Dict[int, float] = {}
        self._backlog: Dict[int, int] = {}
        self.mem_trace: List[Tuple[float, float]] = []
        self.price_trace: List[Tuple[float, float, float]] = []
        self.n_epochs = 0
        self.total_memtime = 0.0

    # ---- state queries ----
    def busy_fraction(self, window_s: float) -> Tuple[float, float]:
        """R4d: (channel, GPU) busy fraction over the last `window_s` seconds of completed slots (whatever has elapsed
        if less); 0 before the first slot. The GPU value is nan in the independent-GPU mode."""
        n = len(self.chan_busy_cum) - 1
        if n <= 0:
            return 0.0, (0.0 if self.gpu_mode == "shared" else math.nan)
        w = max(1, min(n, int(round(window_s / self.delta))))
        ch = (self.chan_busy_cum[n] - self.chan_busy_cum[n - w]) / w
        if self.gpu_mode != "shared":
            return ch, math.nan
        gp = (self.gpu_busy_cum[n] - self.gpu_busy_cum[n - w]) / (w * self.delta)
        return ch, min(gp, 1.0)

    def memory_occupancy(self, window_s: float) -> float:
        """R4e: mean committed memory (`memory_committed`: eq. mem — reserved, in-flight, committed raw, draining, model
        state, workspace — plus the model state the admitted, unconsumed views will need; the capacity gate's quantity)
        over the last `window_s` seconds of completed slots, as a fraction of M-bar (0 if M-bar is infinite)."""
        n = len(self.mem_cum) - 1
        if n <= 0 or not math.isfinite(self.inst.mbar):
            return 0.0
        w = max(1, min(n, int(round(window_s / self.delta))))
        return (self.mem_cum[n] - self.mem_cum[n - w]) / (w * self.inst.mbar)

    def state_true(self, source: int) -> int:
        return int(self.paths[source][min(self.slot, len(self.paths[source]) - 1)])

    def rate_true(self, source: int) -> float:
        return float(self.channels[source].rates[self.state_true(source)])

    def state_now(self, source: int) -> int:
        """Channel state as the schedulers observe it (stale by `csi_lag` slots; during a deferred epoch (R1)
        at most the state of the slot at which the decision was issued)."""
        if self.csi_lag <= 0 and self._view_slot is None:
            return self.state_true(source)
        sl = self.slot - self.csi_lag
        if self._view_slot is not None:
            sl = min(sl, self._view_slot)
        return int(self.paths[source][max(min(sl, len(self.paths[source]) - 1), 0)])

    def rate_now(self, source: int) -> float:
        return float(self.channels[source].rates[self.state_now(source)])

    def memory_task(self, tr: TaskRun, t: Optional[float] = None) -> float:
        if t is None:
            t = self.t
        if tr.phase == DONE:
            return 0.0
        m = 0.0
        for vid, s in tr.slot.items():
            if s in (RESERVED, WRITING, COMMITTED):
                m += tr.view[vid].size
            elif s == DRAINING and tr.drain_until.get(vid, -1) > t + 1e-12:
                m += tr.view[vid].size
        if tr.reserved_any:
            m += tr.task.kappa_st * tr.consumed_count(t) + tr.task.m_ws
        return m

    def memory_total(self, t: Optional[float] = None) -> float:
        return sum(self.memory_task(tr, t) for tr in self.runs.values())

    def active_runs(self) -> List[TaskRun]:
        return [tr for tr in self.runs.values() if tr.phase == ACTIVE]

    def memory_committed(self) -> float:
        """Memory the allocator has promised: eq. (mem) plus the model state that every admitted,
        not yet consumed view will need once consumed (the capacity gate must count it, otherwise
        reservations made before consumption can exceed Mbar)."""
        tot = 0.0
        for tr in self.runs.values():
            if tr.phase == DONE:
                continue
            tot += self.memory_task(tr)
            if tr.reserved_any:
                pending = sum(1 for v, s in tr.slot.items() if s in (RESERVED, WRITING, COMMITTED))
                tot += tr.task.kappa_st * pending
        return tot

    # ---- scheduler API ----
    def reservation_need(self, tr: TaskRun, vids: Sequence[int]) -> float:
        return sum(tr.view[v].size + tr.task.kappa_st for v in vids) + (0.0 if tr.reserved_any else tr.task.m_ws)

    def can_reserve(self, tr: TaskRun, vids: Sequence[int]) -> bool:
        return self.memory_committed() + self.reservation_need(tr, vids) <= self.inst.mbar + 1e-9

    def reserve(self, tr: TaskRun, vids: Sequence[int]) -> bool:
        """RESERVE slots for `vids` (must be in P). Fails if capacity (with the future model
        state of the views counted) would be exceeded."""
        vids = list(vids)
        assert tr.phase == ACTIVE and all(v in tr.P for v in vids), (tr.task.tid, vids, tr.P)
        if not self.can_reserve(tr, vids):
            return False
        for v in vids:
            tr.P.remove(v)
            tr.R.append(v)
            tr.slot[v] = RESERVED
            tr.remaining[v] = float(tr.view[v].size)
            self._remaining_view[v] = tr.remaining[v]
            self._backlog[tr.view[v].source] = self._backlog.get(tr.view[v].source, 0) + 1
        tr.reserved_any = True
        tr.n_bundles += 1
        return True

    def revoke(self, tr: TaskRun, vids: Sequence[int], reason: str = "revoke"):
        """Cancel admitted writes: CANCELLED -> DRAINING for Delta_g, then FREE."""
        for v in list(vids):
            if v not in tr.R:
                continue
            tr.R.remove(v)
            tr.slot[v] = DRAINING
            tr.drain_until[v] = self.t + self.inst.delta_g
            tr.remaining.pop(v, None)
            self._remaining_view.pop(v, None)
            self._backlog[tr.view[v].source] -= 1
            tr.n_revoked += 1
            tr.cancelled.append(v)
            tr.cancel_reason[v] = reason

    def terminate(self, tr: TaskRun, reason: str = "terminate"):
        """TERMINATE: revoke R_k, drop P_k, answer from S_k as soon as its GPU work is done."""
        if tr.phase != ACTIVE:
            return
        self.revoke(tr, list(tr.R), reason)
        tr.P = []
        tr.admitted = False
        tr.phase = TERMINATING
        tr.term_time = self.t
        tr.terminated_by = reason
        if self.gpu_mode == "shared":
            self._shared_answer_check(tr)
        else:
            self._decide_answer(tr, t_min=self.t, wait_until_deadline=False)
        self.events += 1

    # ---- executor ----
    def _decide_answer(self, tr: TaskRun, t_min: float, wait_until_deadline: bool):
        o = tr.outcome_now(t_min, self.exec_mode)
        n = int(o["nstar"][0])
        T = float(o["T_ans"][0])
        D = tr.task.deadline
        if n > 0 and T <= D + 1e-9:
            tr.u_real = float(o["u"][0])
            tr.on_time = True
            tr.answer_time = D if wait_until_deadline else T
            order = o["order"][0]
            tr.used = [tr.commits[j][1] for j in order[:n]]
            tr.n_used = n
            if self.exec_mode == "batch":
                # batch execution: GPU work starts after the last used commit
                for j, (f, used) in enumerate(zip(o["stage_end"][0], o["used"][0])):
                    tr.stage_end[tr.commits[j][1]] = float(f) if used else math.inf
        else:
            tr.u_real = 0.0
            tr.on_time = False
            tr.answer_time = max(t_min, min(T, D)) if n > 0 else t_min
            tr.used = []
            tr.n_used = 0
        tr.phase = ANSWERING
        # raw slots of unused committed views are released at the answer
        for v in tr.S:
            if v not in tr.used and tr.slot[v] == COMMITTED:
                tr.stage_end.setdefault(v, math.inf)

    def _commit(self, tr: TaskRun, vid: int, tau: float):
        tr.R.remove(vid)
        tr.S.append(vid)
        tr.commits.append((tau, vid))
        tr.slot[vid] = COMMITTED
        tr.remaining.pop(vid, None)
        self._remaining_view.pop(vid, None)
        self._backlog[tr.view[vid].source] -= 1
        if self.gpu_mode == "shared":
            pass                                  # the stage end is decided by the GPU queue
        elif self.exec_mode == "progressive":
            j = len(tr.S)
            f = max(tau, tr.gpu_free) + tr.task.g_at(j)
            tr.stage_end[vid] = f
            tr.gpu_free = f
        self.events += 1

    # ---- shared GPU queue (E7) ----
    def _pending_stages(self, tr: TaskRun) -> List[int]:
        """Committed views whose prefill stage has not completed (the in-flight one included)."""
        return [v for v in tr.S if tr.slot[v] == COMMITTED and v not in tr.processed]

    def _request_answer(self, tr: TaskRun):
        """Shared GPU: queue the task's answer step; committed views whose stage has not started are
        discarded (their raw slots are released, they count as wasted airtime). A stage in flight
        completes and its view is used if the answer step starts after it."""
        tr.answer_req_t = self.t
        tr.phase = TERMINATING
        for v in tr.S:
            if tr.slot[v] == COMMITTED and not (self.gpu_job is not None and self.gpu_job[2] == v):
                tr.slot[v] = FREE
                tr.stage_end[v] = math.inf
        if not tr.processed and not (self.gpu_job is not None and self.gpu_job[0] == "stage" and self.gpu_job[1] == tr.task.tid):
            # nothing to answer with: no GPU work, u = 0
            tr.answer_start = self.t
            tr.answer_time = self.t
            tr.u_real = 0.0
            tr.on_time = False
            tr.used = []
            tr.n_used = 0
            tr.phase = ANSWERING
        self.events += 1

    def _shared_answer_check(self, tr: TaskRun):
        """TERMINATING task: request the answer once every committed view is processed or when the
        latest answer start D - h falls into this slot (otherwise the deadline would be missed)."""
        if tr.answer_req_t is not None or tr.phase != TERMINATING:
            return
        latest = tr.task.deadline - tr.task.h_of(len(tr.processed))
        if not self._pending_stages(tr) or self.t + self.delta > latest + 1e-12:
            self._request_answer(tr)

    def _gpu_complete(self):
        kind, tid, vid = self.gpu_job
        tr = self.runs[tid]
        T = self.gpu_busy_until
        if kind == "stage":
            tr.stage_end[vid] = T
            tr.processed.append(vid)
        else:
            tr.answer_time = T
            tr.on_time = T <= tr.task.deadline + 1e-9
            mask = 0
            for v in tr.used:
                mask |= tr.bit[v]
            tr.u_real = float(tr.u_true_tab[mask]) if tr.on_time else 0.0
            tr.n_used = len(tr.used)
            if not tr.on_time:
                self.gpu_late += 1
            tr.phase = ANSWERING
        self.gpu_job = None
        self.events += 1

    def _gpu_pick(self, start: float):
        """Next GPU job at time `start`: a pending answer step (EDF), else the prefill stage with the
        earliest staged deadline among the heads of the tasks' commit queues (reserve permitting)."""
        answers = [tr for tr in self.runs.values()
                   if tr.phase == TERMINATING and tr.answer_req_t is not None and tr.answer_start is None]
        if answers:
            tr = min(answers, key=lambda r: (r.task.deadline, r.task.tid))
            return ("answer", tr.task.tid, -1)
        L_min = math.inf
        if self.gpu_reserve:
            for tr in self.runs.values():
                if tr.phase in (ACTIVE, TERMINATING) and tr.answer_start is None and tr.processed:
                    L_min = min(L_min, tr.task.deadline - tr.task.h_of(len(tr.processed)))
        best = None
        blocked = False
        for tr in self.runs.values():
            if tr.phase not in (ACTIVE, TERMINATING) or tr.answer_req_t is not None:
                continue
            if self.exec_mode == "batch" and tr.R:
                continue                          # batch execution: GPU work starts after the last commit
            while True:
                pend = self._pending_stages(tr)
                if not pend:
                    break
                vid = pend[0]
                j = len(tr.processed) + 1
                g = tr.task.g_at(j)
                if start + g > tr.task.deadline - tr.task.h_of(j) + 1e-9:
                    # even as the last view it could not be answered in time: discard
                    tr.slot[vid] = FREE
                    tr.stage_end[vid] = math.inf
                    self.gpu_dropped += 1
                    self.events += 1
                    continue
                if self.gpu_reserve and start + g > L_min + 1e-9:
                    blocked = True
                    break
                n = max(tr.n_planned, j)
                th = tr.task.theta(j, n)
                key = (th, tr.task.deadline, tr.task.tid)
                if best is None or key < best[0]:
                    best = (key, tr.task.tid, vid)
                break
        if best is None:
            if blocked:
                self.gpu_blocked_slots += 1
            return None
        return ("stage", best[1], best[2])

    def _gpu_start(self, job, start: float):
        kind, tid, vid = job
        tr = self.runs[tid]
        if kind == "stage":
            dur = tr.task.g_at(len(tr.processed) + 1)
            # queueing delay of this stage: start minus the time it could have started on a private GPU
            # (its commit, or the end of the task's previous stage)
            ready = next((tau for tau, v in tr.commits if v == vid), start)
            if tr.processed:
                ready = max(ready, tr.stage_end.get(tr.processed[-1], ready))
            wait = max(start - ready, 0.0)
        else:
            tr.answer_start = start
            tr.gpu_wait = start - tr.answer_req_t
            tr.used = list(tr.processed)
            dur = tr.task.h_of(len(tr.used))
            wait = max(tr.gpu_wait, 0.0)
        self.gpu_queue_delay += self.gpu_qd_alpha * (wait - self.gpu_queue_delay)
        self.gpu_job = job
        self.gpu_busy_until = start + dur
        self.gpu_busy_time += dur

    def _gpu_step(self):
        """Complete jobs that end within this slot and dispatch the next ones (a job may start at the
        end of the previous one inside the slot; decisions use the state at the slot start)."""
        t, d = self.t, self.delta
        for _ in range(1000):
            if self.gpu_job is not None:
                if self.gpu_busy_until <= t + d - 1e-9:
                    self._gpu_complete()
                else:
                    return
            start = max(self.gpu_busy_until, t)
            job = self._gpu_pick(start)
            if job is None:
                return
            self._gpu_start(job, start)

    def _executor_step(self):
        t = self.t
        for tr in self.runs.values():
            if tr.phase == DONE:
                continue
            # consumption: raw slot released when the stage completes
            for v in tr.S:
                if tr.slot[v] == COMMITTED and tr.stage_end.get(v, math.inf) <= t + 1e-12:
                    tr.slot[v] = CONSUMED
                    self.events += 1
            for v, until in list(tr.drain_until.items()):
                if tr.slot[v] == DRAINING and until <= t + 1e-12:
                    tr.slot[v] = FREE
            if tr.phase == ANSWERING:
                if tr.answer_time <= t + 1e-12:
                    tr.phase = DONE
                    for v in tr.view:
                        if tr.slot[v] in (COMMITTED, CONSUMED):
                            tr.slot[v] = FREE
                    self.events += 1
                continue
            if self.gpu_mode == "shared":
                if tr.phase == ACTIVE:
                    latest = tr.task.deadline - tr.task.h_of(len(tr.processed))
                    if t + self.delta > latest + 1e-12:
                        self.revoke(tr, list(tr.R), "fallback")
                        tr.P = []
                        tr.admitted = False
                        tr.fallback = True
                        tr.term_time = t
                        tr.terminated_by = "fallback"
                        tr.phase = TERMINATING
                        self._request_answer(tr)
                elif tr.phase == TERMINATING:
                    self._shared_answer_check(tr)
                continue
            if tr.phase == ACTIVE:
                # deadline fallback: latest answer start falls into this slot
                latest = tr.task.deadline - tr.task.h_of(len(tr.S))
                if t + self.delta > latest + 1e-12:
                    self.revoke(tr, list(tr.R), "fallback")
                    tr.P = []
                    tr.admitted = False
                    tr.fallback = True
                    tr.term_time = t
                    tr.terminated_by = "fallback"
                    self._decide_answer(tr, t_min=t, wait_until_deadline=True)
                    self.events += 1
        if self.gpu_mode == "shared":
            self._gpu_step()

    # ---- main loop ----
    def _admit_arrivals(self):
        while self._arr_idx < len(self._arrivals) and self._arrivals[self._arr_idx].arrival <= self.t + 1e-12:
            k = self._arrivals[self._arr_idx]
            self._arr_idx += 1
            tr = TaskRun(k)
            self.runs[k.tid] = tr
            self.sched.on_arrival(self, tr)
            self.events += 1

    def _serve_slot(self, order: List[int]):
        t, d = self.t, self.delta
        frac = 1.0
        for vid in order:
            if frac <= 1e-12:
                break
            v = self.views[vid]
            tr = self.runs[v.task]
            if tr.slot.get(vid) not in (RESERVED, WRITING):
                continue
            r = self.rate_true(v.source)
            cap = r * d * frac
            need = tr.remaining[vid]
            if need <= cap + 1e-9:
                used = need / (r * d)
                tr.airtime[vid] += used * d
                frac -= used
                self._commit(tr, vid, t + (1.0 - frac) * d)
                if not self.carry_over:
                    break
            else:
                tr.remaining[vid] = need - cap
                self._remaining_view[vid] = tr.remaining[vid]
                tr.slot[vid] = WRITING
                tr.airtime[vid] += frac * d
                frac = 0.0
        return 1.0 - frac

    def _run_epoch(self, s: int, view_slot: Optional[int] = None):
        self.events = 0
        self.last_epoch = s
        self.n_epochs += 1
        self._view_slot = view_slot
        try:
            self.sched.epoch(self)
        finally:
            self._view_slot = None
        self.events = 0

    def run(self) -> "RunMetrics":
        self.sched.on_start(self)
        for s in range(self.n_slots):
            self.slot = s
            self.t = s * self.delta
            self._admit_arrivals()
            self._executor_step()
            if self._dec_due is not None:
                # R1: a decision is being computed; apply it once its latency has elapsed
                if s >= self._dec_due:
                    issue = self._dec_issue
                    self._dec_due = self._dec_issue = None
                    self._run_epoch(s, view_slot=issue)
            elif self.events > 0 or s - self.last_epoch >= self.quantum:
                if self.dec_lat is None:
                    self._run_epoch(s)
                else:
                    n_active = sum(1 for tr in self.runs.values() if tr.phase == ACTIVE)
                    T = self.dec_lat.sample(n_active)
                    self.dec_lags.append(T)
                    self.dec_active.append(n_active)
                    lag = int(math.ceil(T / self.delta - 1e-9))
                    if lag <= 0:
                        self._run_epoch(s)
                    else:
                        self.events = 0
                        self.last_epoch = s
                        self._dec_due = s + lag
                        self._dec_issue = s
            # memory accounting at the slot start (after control actions)
            mtot = 0.0
            for tr in self.runs.values():
                m = self.memory_task(tr)
                tr.memtime += m * self.delta
                mtot += m
            self.total_memtime += mtot * self.delta
            self.mem_trace.append((self.t, mtot))
            if self._dec_due is not None:
                order = self._last_order            # frozen grant order while the decision is pending
                self.dec_pending_slots += 1
            else:
                order = self.sched.sequence(self)
                self._last_order = order
            used = self._serve_slot(order) if order else 0.0
            self.chan_busy_cum.append(self.chan_busy_cum[-1] + used)
            self.gpu_busy_cum.append(self.gpu_busy_time)
            # R4e: what the allocator has promised (eq. mem + the model state admitted views will need) — the quantity
            # the capacity gate compares with M-bar
            self.mem_cum.append(self.mem_cum[-1] + (self.memory_committed() if math.isfinite(self.inst.mbar) else 0.0))
            if self._arr_idx >= len(self._arrivals) and all(tr.phase == DONE for tr in self.runs.values()):
                break
        self.t = self.n_slots * self.delta
        for tr in self.runs.values():
            if tr.phase != DONE:
                if tr.phase == ACTIVE:
                    self.terminate(tr, "horizon")
                if self.gpu_mode == "shared" and tr.phase == TERMINATING:
                    # answer step never ran (GPU backlog beyond the horizon): no answer
                    tr.u_real = 0.0
                    tr.on_time = False
                    tr.answer_time = self.t
                tr.phase = DONE
        return self.metrics()

    def gpu_stats(self) -> dict:
        """GPU-side counters: busy fraction of the horizon (shared mode), useful GPU work (stages of used
        views + answer steps of on-time answers) over the horizon, answer steps crowded out, stages dropped,
        mean answer-step queueing delay."""
        runs = [self.runs[k.tid] for k in self.inst.tasks if k.tid in self.runs]
        horizon = self.n_slots * self.delta
        work = 0.0
        waits = []
        for tr in runs:
            if tr.on_time:
                work += sum(tr.task.g_at(j + 1) for j in range(tr.n_used)) + tr.task.h_of(tr.n_used)
            if tr.answer_start is not None and tr.used:
                waits.append(tr.gpu_wait)
        return dict(util=self.gpu_busy_time / horizon if self.gpu_mode == "shared" else math.nan,
                    work=work / horizon, late=self.gpu_late, dropped=self.gpu_dropped,
                    wait=float(np.mean(waits)) if waits else 0.0, blocked_slots=self.gpu_blocked_slots)

    def dec_stats(self) -> dict:
        """R1 decision-latency counters: epochs issued, mean / P95 T_dec (s), fraction of slots served on a frozen
        grant order, mean active tasks at issue."""
        if self.dec_lat is None:
            return dict(n=self.n_epochs, mean_s=0.0, p95_s=0.0, frac_pending=0.0, mean_active=math.nan)
        lags = np.array(self.dec_lags) if self.dec_lags else np.zeros(1)
        return dict(n=len(self.dec_lags), mean_s=float(lags.mean()), p95_s=float(np.percentile(lags, 95)),
                    frac_pending=self.dec_pending_slots / max(self.slot + 1, 1),
                    mean_active=float(np.mean(self.dec_active)) if self.dec_active else math.nan)

    def metrics(self) -> RunMetrics:
        runs = [self.runs[k.tid] for k in self.inst.tasks if k.tid in self.runs]
        n = len(runs)
        total_air = 0.0
        wasted = 0.0
        dca = 0.0
        lat = []
        cov = 0
        for tr in runs:
            air = sum(tr.airtime.values())
            total_air += air
            timely = tr.on_time and tr.u_real > 0
            if timely:
                dca += tr.u_real
                cov += 1
                lat.append(tr.answer_time - tr.task.arrival)
                wasted += sum(a for v, a in tr.airtime.items() if v not in tr.used)
            else:
                wasted += air
        tc = dca
        return RunMetrics(
            n_tasks=n, dca=dca / max(n, 1), coverage=cov / max(n, 1),
            apc=total_air / tc if tc > 0 else math.inf,
            waf=wasted / total_air if total_air > 0 else 0.0,
            p95_latency=float(np.percentile(lat, 95)) if lat else math.nan,
            mean_latency=float(np.mean(lat)) if lat else math.nan,
            memtime_per_answer=self.total_memtime / tc if tc > 0 else math.inf,
            total_airtime=total_air,
            revoked=sum(tr.n_revoked for tr in runs),
            terminated_early=sum(1 for tr in runs if tr.terminated_by not in ("", "fallback", "horizon", "complete")),
            fallbacks=sum(1 for tr in runs if tr.fallback),
            admitted_views=sum(len(tr.S) + len(tr.cancelled) for tr in runs),
            extra=self.sched.stats(),
            gpu=self.gpu_stats(),
            dec=self.dec_stats(),
        )
