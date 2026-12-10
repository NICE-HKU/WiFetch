"""Live engine of the integrated experiment: the phase-A wall-clock driver (`harness.driver.RealTimeEngine`, which
runs `sim.wrsim.engine.Engine` on the wall clock with the T1 transport underneath) with the simulator's
shared-GPU mode, where the GPU queue is now the real Qwen3-VL-8B executor instead of nominal durations.

What is the simulator's, unchanged (inherited): arrivals, the scheduler epochs (Phases 1-2 through the engine
API), Phase 3 sequencing, the deadline fallback, the answer requests of terminating tasks, and the GPU dispatch
rule `_gpu_pick` (answer steps first, EDF on the staged deadlines of the head stages, drop of a stage that can no
longer end before D - h, the fallback answer reserve), all evaluated with the scheduler's nominal g and h.
What is live: every write through T1 (reserve / grant / commit / cancel over the link emulator), the GPU work
(stage = decode + vision encode + chunked prefill of the committed view; answer = question chunk + option
read-out), its real start and end times (stage ends, answer time, on-time test against the deadline) and the
answer's correctness (the model's output against the label; an answer after the deadline counts as wrong).

Two wall-clock adaptations (both measured, both reported):
  * grants ahead of an epoch: before a scheduler epoch runs, the current Phase 3 order is granted for one slot
    plus the expected epoch duration (EWMA of the measured epochs), so the shared channel does not idle while the
    scheduler computes; the epoch's decisions take effect from the next grant on (decision latency, R1 semantics:
    the last order is served meanwhile). Windows never overlap (one transmitter at a time, as Assumption 1);
  * the GPU queue is serviced while the loop waits for the next slot (every ~1 ms), so a finished job is followed
    by the next dispatch within ~1 ms instead of at the next slot; the dispatch gap is logged.
Memory accounting is the simulator's (view bytes + kappa_st per consumed view + m_ws, the capacity gate against
M-bar); the pinned slot pool (`can_reserve` of the allocator) must and does never bind first.
"""
from __future__ import annotations

import asyncio
import math
import time
from typing import Dict, List, Optional

import numpy as np

from sim.wrsim.engine import (ACTIVE, ANSWERING, COMMITTED, CONSUMED, DONE, DRAINING, Engine, FREE, QUARANTINED,
                              RESERVED, TERMINATING, TaskRun, WRITING)

from ..harness.api import Grant
from ..harness.driver import RealTimeEngine
from .executor import Job, VLMExecutor


class RunTable(dict):
    """Engine.runs for a long wall-clock run: lookups (`[]`, `get`, `in`, `len`) see every task, iteration (`values`,
    `items`, `iter`) only the live ones. A task is retired once it is DONE and holds no slot. The simulator iterates
    every task that ever arrived in each slot (fine offline); over 150 s with ~1,400 tasks that per-slot cost alone
    overran the 10 ms slots."""

    def __init__(self):
        super().__init__()
        self.live: Dict[int, TaskRun] = {}

    def __setitem__(self, k, v):
        dict.__setitem__(self, k, v)
        self.live[k] = v

    def values(self):
        return self.live.values()

    def items(self):
        return self.live.items()

    def __iter__(self):
        return iter(self.live)

    def all_values(self):
        return dict.values(self)

    def retire(self, k):
        self.live.pop(k, None)


HELD = (RESERVED, WRITING, COMMITTED, DRAINING, QUARANTINED)


def _noop():
    pass


class LiveEngine(RealTimeEngine):
    def __init__(self, inst, scheduler, transport, metrics, executor: VLMExecutor, mbar: float, exec_mode="progressive",
                 quantum: int = 20, seed: int = 0, verbose: bool = True, epoch_ahead_cap: float = 0.1):
        super().__init__(inst, scheduler, transport, metrics, recorder=None, csi="oracle", exec_mode=exec_mode,
                         quantum=quantum, seed=seed, verbose=verbose, mbar=mbar, gpu_mode="shared", gpu_reserve=True)
        self.ex = executor
        self.runs = RunTable()
        self._live_committed: set = set()
        self.job_rows: List[dict] = []
        self.answers: Dict[int, dict] = {}
        self.grant_until = 0.0              # wall clock up to which channel airtime is already granted
        self.grant_end: Dict[int, float] = {}   # vid -> wall-clock end of its last granted window
        self.on_t0 = None                   # callback(t0 wall clock), e.g. START to the link emulator
        # measured GPU timing (Section 4.6: g, h as measured on the executor): running median of the last
        # `timing_window` stage / answer durations, the nominal values until `timing_min` samples exist; pushed into
        # every task's g / h (so the scheduler's index, rollouts, staged deadlines and nu, bundle-SRPT's deadlines and
        # the GPU queue's drop / reserve tests all see it) at most every `timing_period` s; `nu_floor_fn(g, h)`
        # recomputes the optional-view GPU floor nu0 from the same values
        self.measured_timing = False
        self.timing_window, self.timing_min, self.timing_period = 50, 5, 0.5
        self.nu_floor_fn = None
        from collections import deque
        self._g_obs, self._h_obs = deque(maxlen=self.timing_window), deque(maxlen=self.timing_window)
        self.g_nom, self.h_nom = float(inst.meta.get("g", 0.125)), float(inst.meta.get("h", 0.1))
        self.g_est, self.h_est = self.g_nom, self.h_nom
        self._timing_t = -1e9
        self.timing_trace: List[tuple] = []
        self.stall_margin = 0.02
        self.n_regrants = 0
        self.epoch_ewma = 0.005
        self.epoch_ahead_cap = epoch_ahead_cap
        self.epoch_ms: List[float] = []
        self.dispatch_gaps: List[float] = []   # job end -> next dispatch while work was pending (s)
        self._last_end: Optional[float] = None
        self.gpu_real_busy = 0.0
        self.n_job_errors = 0
        self.n_pool_refusals = 0
        self.mem_peak = 0.0
        self.label_of = {v.vid: f"UAV{j + 1}" for k in inst.tasks for j, v in enumerate(k.views)}
        self.uav_of = {v.vid: j + 1 for k in inst.tasks for j, v in enumerate(k.views)}

    # ------------------------------------------------------------------ memory: the simulator's accounting
    def memory_task(self, tr: TaskRun, t: Optional[float] = None) -> float:
        if tr.phase == DONE:
            return 0.0
        m = 0.0
        for vid, s in tr.slot.items():
            if s in (RESERVED, WRITING, COMMITTED, DRAINING, QUARANTINED):
                m += tr.view[vid].size
        if tr.reserved_any:
            m += tr.task.kappa_st * tr.consumed_count(self.t if t is None else t) + tr.task.m_ws
        return m

    def reservation_need(self, tr: TaskRun, vids) -> float:
        return Engine.reservation_need(self, tr, vids)

    def can_reserve(self, tr: TaskRun, vids) -> bool:
        vids = list(vids)
        if not Engine.can_reserve(self, tr, vids):
            return False
        if not self.alloc.can_reserve(len(vids)):
            self.n_pool_refusals += 1
            return False
        return True

    # ------------------------------------------------------------------ commit / executor
    def _after_commit(self, tr: TaskRun, vid: int):
        self._live_committed.add(vid)          # the real executor reads the slot when its stage runs

    def _executor_step(self):
        Engine._executor_step(self)           # simulator's shared-GPU executor logic; calls self._gpu_step()
        self._reconcile()

    def _gpu_step(self):
        self._gpu_collect()
        self._gpu_dispatch()

    def _gpu_service(self):
        self._gpu_collect()
        self._gpu_dispatch()
        self._reconcile()

    def _reconcile(self):
        """Release the pinned slot of every committed view the engine no longer holds as COMMITTED (consumed by its
        stage, discarded at the answer request, dropped by the GPU queue, or its task answered)."""
        for vid in list(self._live_committed):
            tr = self.runs[self.views[vid].task]
            st = tr.slot.get(vid)
            if st == COMMITTED:
                continue
            s = self.alloc.lookup(vid)
            if s is not None:
                self.alloc.release_committed(s, "consumed" if st == CONSUMED else "unused")
            self._live_committed.discard(vid)

    def _gpu_collect(self):
        for r in self.ex.poll():
            self._on_result(r)

    def _on_result(self, r):
        assert self.gpu_job is not None and self.gpu_job[1] == r.tid, (self.gpu_job, r.kind, r.tid)
        kind, tid, vid = self.gpu_job
        tr = self.runs[tid]
        T = r.t_end - self.t0
        dur = r.t_end - r.t_start
        self.gpu_real_busy += dur
        self._last_end = r.t_end
        row = dict(kind=kind, tid=tid, vid=vid, ttype=tr.task.meta["type"], pos=len(tr.processed) + (1 if kind == "stage" else 0),
                   t_dispatch=r.t_submit - self.t0, t_start=r.t_start - self.t0, t_end=T, dur_ms=1e3 * dur,
                   queue_ms=1e3 * (r.t_start - r.t_submit), decode_ms=r.decode_ms, encode_ms=r.encode_ms,
                   prefill_ms=r.prefill_ms, n_tokens=r.n_tokens, error=r.error)
        if not r.error:
            (self._g_obs if kind == "stage" else self._h_obs).append(dur)
        if kind == "stage":
            row["nominal_ms"] = 1e3 * tr.task.g_at(len(tr.processed) + 1)
            self.gpu_busy_until = T
            Engine._gpu_complete(self)        # stage_end = T, processed += [vid], GPU free, event
            if r.error:
                self.n_job_errors += 1
                tr.processed.remove(vid)
                tr.stage_end[vid] = math.inf
                tr.slot[vid] = FREE
            elif tr.slot.get(vid) == COMMITTED:
                tr.slot[vid] = CONSUMED       # the vision encoder has read the raw view: release its slot now
        else:
            row["nominal_ms"] = 1e3 * tr.task.h_of(len(tr.used))
            D = tr.task.deadline
            tr.answer_time = T
            tr.on_time = (T <= D + 1e-9) and not r.error
            vm = float(tr.task.meta.get("value", 1.0))
            mask = 0
            for v in tr.used:
                mask |= tr.bit[v]
            tr.u_real = vm * r.correct if tr.on_time else 0.0
            tr.n_used = len(tr.used)
            if not tr.on_time:
                self.gpu_late += 1
            if r.error:
                self.n_job_errors += 1
            tr.phase = ANSWERING
            self.gpu_job = None
            self.events += 1
            self.answers[tid] = dict(correct=r.correct, pred=r.pred, p_max=r.p_max, t_answer=T, late_ms=1e3 * (T - D),
                                     u_table=float(tr.u_true_tab[mask]) / vm if vm > 0 else 0.0,
                                     used="|".join(self.label_of[v] for v in tr.used))
        self.job_rows.append(row)

    def _update_timing(self):
        if not self.measured_timing or self.t - self._timing_t < self.timing_period:
            return
        self._timing_t = self.t
        g = float(np.median(self._g_obs)) if len(self._g_obs) >= self.timing_min else self.g_nom
        h = float(np.median(self._h_obs)) if len(self._h_obs) >= self.timing_min else self.h_nom
        if abs(g - self.g_est) < 5e-4 and abs(h - self.h_est) < 5e-4 and self.timing_trace:
            return
        from sim.wrsim.utility import AnswerStep
        self.g_est, self.h_est = g, h
        for k in self.inst.tasks:
            k.g = [g] * k.m
            k.h = h
            k.answer_step = AnswerStep(h, 0.0)
        for tr in self.runs.values():
            tr.h_tab = tr.task.answer_step.table(tr.m)
        floor = math.nan
        if self.nu_floor_fn is not None and getattr(getattr(self.sched, "cfg", None), "gpu_price", False):
            floor = float(self.nu_floor_fn(g, h))
            self.sched.cfg.nu_floor_optional = floor
        self.timing_trace.append((self.t, g, h, floor))

    def _gpu_dispatch(self):
        if self.gpu_job is not None:
            return
        now = self.clock()
        start = max(self.t, now - self.t0)
        job = self._gpu_pick(start)
        if job is None:
            return
        if self._last_end is not None:
            self.dispatch_gaps.append(now - self._last_end)
            self._last_end = None
        self._gpu_start(job, start)
        kind, tid, vid = job
        tr = self.runs[tid]
        if kind == "stage":
            s = self.alloc.lookup(vid)
            assert s is not None and s.state == "COMMITTED", (vid, None if s is None else s.state)
            data = self.alloc.backend.host[s.idx, :s.size].tobytes()
            self.ex.submit(Job("stage", tid, vid, self.label_of[vid], data))
        else:
            self.ex.submit(Job("answer", tid, labels=[self.label_of[v] for v in tr.used],
                               idx=tuple(sorted(self.uav_of[v] for v in tr.used))))

    # ------------------------------------------------------------------ grants (non-overlapping windows)
    def _issue_grants_window(self, order: List[int], extra: float = 0.0):
        now = self.clock()
        start_abs = max(now, self.grant_until)
        end_abs = now + self.delta + extra
        L = end_abs - start_abs
        if L < 0.002:
            return
        b = start_abs - now
        frac = 1.0
        grants: List[Grant] = []
        for vid in order:
            if frac <= 1e-9:
                break
            v = self.views[vid]
            tr = self.runs[v.task]
            if tr.slot.get(vid) not in (RESERVED, WRITING):
                continue
            r = self.rate_now(v.source)
            if r <= 0:
                continue
            need = tr.remaining[vid]
            in_flight = max(0, self.granted_bytes.get(vid, 0) - (int(v.size) - int(need)))
            if in_flight > 0:
                # bytes granted but not arrived count as lost (or never sent: the source keeps a final short segment
                # that does not fit its whole-segment budget for the next grant) once nothing has arrived for a stall
                # margin past both the end of the view's last granted window and its last arrival (wall clock; slot
                # counts jump when an epoch skips slots). A first version also required the last arrival to precede the
                # window end; with the propagation delay it seldom does, the tail was never re-granted and the write sat
                # until its label expired (11 of 91 writes in a 40 s check of condition B)
                s = self.alloc.lookup(vid)
                last_rx = s.t_last if s is not None and s.t_last is not None else 0.0
                ge = self.grant_end.get(vid, 0.0)
                if now - max(ge, last_rx) >= self.stall_margin:
                    in_flight = 0
                    self.granted_bytes[vid] = int(v.size) - int(need)
                    self.n_regrants += 1
            grantable = max(need - in_flight, 0.0)
            if grantable <= 0:
                continue
            cap = r * L * frac
            if grantable <= cap + 1e-9:
                used = grantable / (r * L)
                nbytes = grantable
            else:
                used = frac
                nbytes = cap
            nbytes = int(math.ceil(nbytes))
            grants.append(Grant(0, vid, v.source, nbytes, b + (1.0 - frac) * L, b + (1.0 - frac + used) * L, slot=self.slot))
            self.grant_end[vid] = now + b + (1.0 - frac + used) * L
            self.granted_air[vid] = self.granted_air.get(vid, 0.0) + used * L
            self.granted_bytes[vid] = self.granted_bytes.get(vid, 0) + nbytes
            frac -= used
        if grants:
            self.transport.grant(grants)
            if self.recorder:
                self.recorder.grant(grants[0].t_sent-self.t0,grants)
            self.grant_until = start_abs + (1.0 - frac) * L

    # ------------------------------------------------------------------ main loop
    async def run_live(self, settle: float = 1.0):
        # the Proactor loop's wait falls back to the 15.6 ms system tick here (an asyncio.sleep(0.001) took 10-16 ms
        # and the 10 ms slots started 6 ms late at the median): a ticker thread (time.sleep uses a high-resolution
        # waitable timer) wakes the loop every millisecond
        import threading
        from ..common.timing import start_loop_ticker
        self._waiting = threading.Event()
        stop = start_loop_ticker(asyncio.get_running_loop(), gate=self._waiting)
        try:
            return await self._run_live(settle)
        finally:
            stop()

    async def _run_live(self, settle: float):
        ts = self.clock()
        self.sched.on_start(self)
        self.on_start_s = self.clock() - ts
        self.t0 = self.clock()
        self.t0_wall = time.time()
        if self.on_t0 is not None:
            self.on_t0(self.t0_wall)        # the link emulator plays the channel path from the engine's own t0
        self.grant_until = self.t0
        n_slots = self.inst.n_slots
        s = 0
        last_print = 0.0
        while s < n_slots:
            target = self.t0 + s * self.delta
            n_sl, max_sl, svc = 0, 0.0, 0.0
            while True:
                now = self.clock()
                if now >= target:
                    break
                if self.ex.done_flag.is_set():
                    self._gpu_service()
                    svc += self.clock() - now
                ts = self.clock()
                self._waiting.set()
                await asyncio.sleep(min(target - now, 0.001))
                n_sl += 1
                max_sl = max(max_sl, self.clock() - ts)
            self._waiting.clear()
            overrun = (self.clock() - target) * 1e3
            self.slot = s
            self.t = s * self.delta
            self._apply_events()
            held = getattr(self.transport, "last_snapshot", {})
            held_cmp = {v for v, st in held.items() if st != "CONSUMED"}
            eng_cmp = {vid for tr in self.runs.values()
                       for vid, st in tr.slot.items() if st in (RESERVED, WRITING, COMMITTED, DRAINING, QUARANTINED)}
            mismatch = held_cmp != eng_cmp
            self._update_timing()
            self._admit_arrivals()
            self._executor_step()
            epoch_ms = 0.0
            if self.events > 0 or s - self.last_epoch >= self.quantum:
                if self._last_order:          # the previous slot's order, as the simulator's R1 decision latency serves
                    self._issue_grants_window(self._last_order, extra=min(self.epoch_ewma, self.epoch_ahead_cap))
                self.events = 0
                self.last_epoch = s
                self.n_epochs += 1
                te = self.clock()
                self.sched.epoch(self)
                ep = self.clock() - te
                self.epoch_ewma += 0.2 * (ep - self.epoch_ewma)
                epoch_ms = 1e3 * ep
                self.epoch_ms.append(epoch_ms)
                self.events = 0
                self._gpu_service()
            m_eng = 0.0
            retire = []
            for tr in self.runs.values():
                if tr.phase == DONE:
                    if not any(st in HELD for st in tr.slot.values()) and tr.task.tid not in self.ex.states:
                        retire.append(tr.task.tid)
                    continue
                mt = self.memory_task(tr)
                tr.memtime += mt * self.delta
                m_eng += mt
            for tid in retire:
                self.runs.retire(tid)
            self.mem_peak = max(self.mem_peak, self.memory_committed())
            self.mem_trace.append((self.t, m_eng))
            self.total_memtime += m_eng * self.delta
            tq = self.clock()
            order = self.sched.sequence(self)
            seq_ms = 1e3 * (self.clock() - tq)
            self._last_order = order
            if order:
                self._issue_grants_window(order)
            work_ms = 1e3 * (self.clock() - target) - overrun
            n_active = sum(1 for tr in self.runs.values() if tr.phase == ACTIVE)
            self.mlog.on_epoch(dict(slot=s, t=self.t, epoch_ms=epoch_ms, overrun_ms=overrun, work_ms=work_ms,
                                    n_sleeps=n_sl, max_sleep_ms=1e3 * max_sl, svc_ms=1e3 * svc, seq_ms=seq_ms,
                                    n_live=len(self.runs.live), n_active=n_active,
                                    n_admitted=len(getattr(self.sched, "A", [])), m_engine=m_eng,
                                    m_alloc=len(held) * self._slot_bytes, mbar=self.inst.mbar, mismatch=mismatch,
                                    lam=getattr(self.sched, "lam", 0.0), mu=getattr(self.sched, "mu", 0.0),
                                    nu=getattr(self.sched, "nu", 0.0), skipped=0))
            if self.verbose and self.t - last_print >= 15.0:
                last_print = self.t
                done = [tr for tr in self.runs.all_values() if tr.phase == DONE]
                tc = sum(1 for tr in done if tr.on_time and tr.u_real > 0)
                print(f"[live] t={self.t:6.1f}s arrived={len(self.runs)} active={n_active} done={len(done)} timely-correct={tc} "
                      f"gpu_busy={self.gpu_real_busy / max(self.clock() - self.t0, 1e-9):.2f} epoch={np.mean(self.epoch_ms[-200:]) if self.epoch_ms else 0:.1f}ms "
                      f"mem={m_eng / self.inst.mbar:.2f} rx={self.transport.bytes_received() / 1e6:.1f}MB", flush=True)
            nxt = s + 1
            behind = int((self.clock() - self.t0) / self.delta)
            if behind > nxt:
                self.n_skipped += behind - nxt
                self.mlog.epochs[-1]["skipped"] = behind - nxt
                nxt = behind
            if overrun > 2.0:
                self.n_overruns += 1
            s = nxt
            if self._arr_idx >= len(self._arrivals) and all(tr.phase == DONE for tr in self.runs.values()):
                break
        # horizon: terminate what is left, let the GPU finish its job, collect, settle the drains
        self.t = s * self.delta
        for tr in self.runs.values():
            if tr.phase == ACTIVE:
                self.terminate(tr, "horizon")
        self.ex.wait_idle(5.0)
        self._gpu_collect()
        self._reconcile()
        for tr in self.runs.values():
            if tr.phase != DONE:
                if tr.phase == TERMINATING or (tr.phase == ANSWERING and tr.answer_time is None):
                    tr.u_real = 0.0
                    tr.on_time = False
                    tr.answer_time = self.t
                if tr.task.tid in self.ex.states:
                    self.ex.submit(Job("drop", tr.task.tid))
                tr.phase = DONE
        self._reconcile()
        t_end = self.clock() + settle + self.inst.delta_g + 0.3
        while self.clock() < t_end:
            await asyncio.sleep(0.02)
            self._apply_events()
        self.run_wall = self.clock() - self.t0
        return self.metrics_dict()
