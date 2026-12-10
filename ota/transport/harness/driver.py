"""Real-time driver of Algorithm 1: the slotted `sim.wrsim.engine.Engine` run on the wall clock with
service, commit and memory state coming from a real transport instead of the simulated channel.

Per slot (δ wall-clock seconds): apply the transport's events (arrivals, commits, consumption,
reclaims), task arrivals, executor step (answer / deadline fallback), a scheduler epoch when an event
occurred or the quantum expired (Phases 1-2: reserve / revoke / terminate through the engine API),
and Phase 3 sequencing turned into GRANTs: the head of the order gets the slot at the source's
current rate, leftover airtime after a view's last granted byte goes to the next view (carry-over),
exactly as `Engine._serve_slot` does in simulation.

What differs from the simulator and why:
  * `reserve` also allocates a pinned slot in the transport and sends the descriptor to the source;
    the capacity gate is the allocator's (`can_reserve`), so memory feasibility == reservation success;
  * `revoke` becomes a transport CANCEL; the engine's slot stays DRAINING until the transport
    reports RECLAIMED (or QUARANTINED, which holds memory for ever);
  * `memory_task` counts the allocator's slot size for every held slot (DRAINING and QUARANTINED
    included) so the scheduler's M_k is the allocator's view; the per-epoch row records both and a
    mismatch flag;
  * channel state: 'oracle' reads the realised path the link emulator plays (same object), 'measured'
    estimates the state from received bytes per granted second.

`Replayer` drives a transport with a recorded control sequence (GrantRecorder) open loop, so both
transports see the identical grant sequence.
"""
from __future__ import annotations

import asyncio
import math
import time
from typing import Dict, List, Optional

import numpy as np

from sim.wrsim.engine import (ACTIVE, ANSWERING, COMMITTED, CONSUMED, DONE, DRAINING, Engine, FREE, QUARANTINED,
                              RESERVED, Scheduler, SlotInstance, TaskRun, TERMINATING, WRITING)

from .api import Grant, HostTransport, TransportEvent
from .grantlog import GrantRecorder, read_log
from .metrics import MetricsLog


class RateEstimator:
    """Per-source goodput estimate from bytes received inside granted windows (EWMA), mapped to the
    nearest channel state (for csi='measured')."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.est: Dict[int, float] = {}

    def update(self, source: int, nbytes: int, seconds: float):
        if seconds <= 0:
            return
        r = nbytes / seconds
        self.est[source] = r if source not in self.est else (1 - self.alpha) * self.est[source] + self.alpha * r


class RealTimeEngine(Engine):
    def __init__(self, inst: SlotInstance, scheduler: Scheduler, transport: HostTransport, metrics: MetricsLog,
                 recorder: Optional[GrantRecorder] = None, csi: str = "oracle", exec_mode: str = "progressive",
                 quantum: int = 20, seed: int = 0, clock=time.perf_counter, verbose: bool = True,
                 mbar: Optional[float] = None, **engine_kw):
        # engine_kw: further sim Engine options (the live-VLM experiment passes gpu_mode='shared', gpu_reserve=True);
        # mbar: the memory budget of the capacity gate (default: the pinned slot pool, phase A)
        super().__init__(inst, scheduler, exec_mode=exec_mode, seed=seed, quantum=quantum, carry_over=True, **engine_kw)
        self.transport = transport
        self.alloc = transport.allocator
        self.mlog = metrics
        self.recorder = recorder
        self.csi = csi
        self.clock = clock
        self.verbose = verbose
        self.t0 = 0.0
        self.granted_air: Dict[int, float] = {}
        self.granted_bytes: Dict[int, int] = {}
        self.last_progress_slot: Dict[int, int] = {}
        self.est = RateEstimator()
        self.n_overruns = 0
        self.n_skipped = 0
        self.n_reserve_fail = 0
        self.n_sum_bad = 0
        self.n_commits = 0
        self.n_release_unused = 0
        self.inst.mbar = float(mbar) if mbar is not None else float(self.alloc.mbar)
        self._slot_bytes = self.alloc.slot_bytes

    # ------------------------------------------------------------------ channel state
    def state_now(self, source: int) -> int:
        if self.csi == "oracle":
            return super().state_now(source)
        ch = self.channels[source]
        r = self.est.est.get(source)
        if r is None:
            return int(np.argmin(np.abs(ch.rates - ch.mean_rate())))
        return int(np.argmin(np.abs(ch.rates - r)))

    # ------------------------------------------------------------------ memory (allocator's view)
    def memory_task(self, tr: TaskRun, t: Optional[float] = None) -> float:
        m = 0.0
        for vid, s in tr.slot.items():
            if s in (RESERVED, WRITING, COMMITTED, DRAINING, QUARANTINED):
                m += self._slot_bytes
        if tr.reserved_any and tr.phase != DONE:
            m += tr.task.kappa_st * tr.consumed_count(self.t if t is None else t) + tr.task.m_ws
        return m

    def reservation_need(self, tr: TaskRun, vids) -> float:
        return len(list(vids)) * self._slot_bytes + sum(tr.task.kappa_st for _ in vids) + (0.0 if tr.reserved_any else tr.task.m_ws)

    def can_reserve(self, tr: TaskRun, vids) -> bool:
        vids = list(vids)
        return self.alloc.can_reserve(len(vids)) and self.memory_committed() + self.reservation_need(tr, vids) <= self.inst.mbar + 1e-9

    # ------------------------------------------------------------------ scheduler API
    def reserve(self, tr: TaskRun, vids) -> bool:
        vids = list(vids)
        if not super().reserve(tr, vids):
            return False
        for v in vids:
            view = tr.view[v]
            hold = tr.task.g_at(1)
            ok = self.transport.reserve(v, tr.task.tid, view.source, int(view.size), hold)
            if not ok:
                # allocator and engine disagreed (should not happen: the gate is the allocator's)
                self.n_reserve_fail += 1
                tr.R.remove(v)
                tr.P.append(v)
                tr.slot[v] = FREE
                tr.remaining.pop(v, None)
                self._remaining_view.pop(v, None)
                self._backlog[view.source] -= 1
                continue
            self.mlog.vid_meta[v] = dict(task=tr.task.tid, source=view.source, size=int(view.size), hold=hold)
            self.granted_air[v] = 0.0
            self.granted_bytes[v] = 0
            if self.recorder:
                self.recorder.reserve(self.clock()-self.t0, v, tr.task.tid, view.source, int(view.size), hold)
        return bool(tr.R)

    def revoke(self, tr: TaskRun, vids, reason: str = "revoke"):
        for v in list(vids):
            if v not in tr.R:
                continue
            tr.R.remove(v)
            tr.slot[v] = DRAINING
            tr.remaining.pop(v, None)
            self._remaining_view.pop(v, None)
            self._backlog[tr.view[v].source] -= 1
            tr.n_revoked += 1
            tr.cancelled.append(v)
            self.transport.cancel(v, reason)
            if self.recorder:
                self.recorder.cancel(self.clock()-self.t0, v, reason)

    # ------------------------------------------------------------------ transport events
    def _apply_events(self):
        for e in self.transport.poll_events():
            self.mlog.on_event(e)
            if e.kind in ("SOURCE_UP", "DESC_ACK", "CANCEL_ACK"):
                continue
            view = self.views.get(e.vid)
            if view is None:
                continue
            tr = self.runs.get(view.task)
            if tr is None:
                continue
            vid = e.vid
            if e.kind == "COMMIT":
                if vid in tr.R:
                    tau = e.t - self.t0
                    self._commit(tr, vid, tau)
                    self.n_commits += 1
                    self._after_commit(tr, vid)
                else:
                    # revoked by the engine after the write had completed: never used, release it
                    s = self.alloc.lookup(vid)
                    if s is not None:
                        self.alloc.release_committed(s, "revoked_after_commit")
                    self.n_release_unused += 1
            elif e.kind == "CONSUMED":
                if tr.slot.get(vid) == COMMITTED:
                    tr.slot[vid] = CONSUMED
                tr.stage_end[vid] = e.t - self.t0
                if not e.info.get("sum_ok", True):
                    self.n_sum_bad += 1
                self.events += 1
            elif e.kind == "RECLAIMED":
                tr.slot[vid] = FREE
                tr.drain_until.pop(vid, None)
                self.events += 1
            elif e.kind == "QUARANTINED":
                tr.slot[vid] = QUARANTINED
            elif e.kind == "INTEGRITY_FAIL":
                if vid in tr.R:          # the transport cancelled it; engine bookkeeping only
                    tr.R.remove(vid)
                    tr.slot[vid] = DRAINING
                    tr.remaining.pop(vid, None)
                    self._remaining_view.pop(vid, None)
                    self._backlog[view.source] -= 1
                    tr.n_revoked += 1
                    tr.cancelled.append(vid)
                    self.events += 1
        # arrival progress of admitted writes
        for tr in self.runs.values():
            if tr.phase == DONE:
                continue
            for v in tr.R:
                got = self.transport.progress(v)
                rem = max(float(tr.view[v].size) - got, 0.0)
                if rem < tr.remaining.get(v, float(tr.view[v].size)) - 1e-9:
                    prev = tr.remaining.get(v, float(tr.view[v].size))
                    delivered = prev - rem
                    r = self.rate_now(tr.view[v].source)
                    tr.airtime[v] += delivered / r if r > 0 else 0.0
                    tr.remaining[v] = rem
                    self._remaining_view[v] = rem
                    tr.slot[v] = WRITING
                    self.last_progress_slot[v] = self.slot
                    if self.csi == "measured":
                        self.est.update(tr.view[v].source, int(delivered), self.delta)

    def _after_commit(self, tr: TaskRun, vid: int):
        """Phase A: the emulated GPU stage (hold g at the view's position) reads the slot."""
        self.transport.consume(vid, tr.task.g_at(len(tr.S)), tr.task.tid)

    # ------------------------------------------------------------------ executor
    def _executor_step(self):
        t = self.t
        for tr in self.runs.values():
            if tr.phase == DONE:
                continue
            if tr.phase == ANSWERING:
                if tr.answer_time <= t + 1e-12:
                    tr.phase = DONE
                    self.events += 1
                continue
            if tr.phase == ACTIVE:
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

    # ------------------------------------------------------------------ grants (Phase 3 -> GRANT)
    def _issue_grants(self, order: List[int]):
        d = self.delta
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
            # bytes already granted but not yet arrived are in flight: do not grant them again unless
            # the view has stalled (no progress for 4 slots), then re-grant what is missing
            in_flight = max(0, self.granted_bytes.get(vid, 0) - (int(v.size) - int(need)))
            stalled = self.slot - self.last_progress_slot.get(vid, self.slot) >= 4
            if stalled:
                in_flight = 0
                self.granted_bytes[vid] = int(v.size) - int(need)
                self.last_progress_slot[vid] = self.slot
            grantable = max(need - in_flight, 0.0)
            if grantable <= 0:
                continue
            cap = r * d * frac
            if grantable <= cap + 1e-9:
                used = grantable / (r * d)
                nbytes = grantable
            else:
                used = frac
                nbytes = cap
            nbytes = int(math.ceil(nbytes))
            grants.append(Grant(0, vid, v.source, nbytes, (1.0 - frac) * d, (1.0 - frac + used) * d, slot=self.slot))
            self.granted_air[vid] = self.granted_air.get(vid, 0.0) + used * d
            self.granted_bytes[vid] = self.granted_bytes.get(vid, 0) + nbytes
            frac -= used
        if grants:
            self.transport.grant(grants)
            if self.recorder:
                self.recorder.grant(self.t, grants)

    # ------------------------------------------------------------------ main loop
    async def run_rt(self, duration: float, settle: float = 1.0):
        self.sched.on_start(self)
        self.t0 = self.clock()
        n_slots = int(duration / self.delta)
        s = 0
        last_print = 0.0
        while s < n_slots:
            target = self.t0 + s * self.delta
            now = self.clock()
            if now < target:
                await asyncio.sleep(target - now)
            t_start = self.clock()
            overrun = (t_start - target) * 1e3
            self.slot = s
            self.t = s * self.delta
            self._apply_events()
            # consistency: the engine's held set after applying the events taken with the allocator
            # snapshot must equal that snapshot (DRAINING / QUARANTINED slots included); CONSUMED is a
            # transient allocator state whose RECLAIMED follows
            held = getattr(self.transport, "last_snapshot", {})
            held_cmp = {v for v, st in held.items() if st != "CONSUMED"}
            eng_cmp = {vid for tr in self.runs.values() for vid, st in tr.slot.items()
                       if st in (RESERVED, WRITING, COMMITTED, DRAINING, QUARANTINED)}
            mismatch = held_cmp != eng_cmp
            m_alloc = len(held) * self._slot_bytes
            self._admit_arrivals()
            self._executor_step()
            epoch_ms = 0.0
            if self.events > 0 or s - self.last_epoch >= self.quantum:
                self.events = 0
                self.last_epoch = s
                self.n_epochs += 1
                te = self.clock()
                self.sched.epoch(self)
                epoch_ms = (self.clock() - te) * 1e3
                self.events = 0
            m_eng = self.memory_total()
            self.mem_trace.append((self.t, m_eng))
            for tr in self.runs.values():
                tr.memtime += self.memory_task(tr) * self.delta
            self.total_memtime += m_eng * self.delta
            order = self.sched.sequence(self)
            if order:
                self._issue_grants(order)
            n_active = sum(1 for tr in self.runs.values() if tr.phase == ACTIVE)
            self.mlog.on_epoch(dict(slot=s, t=self.t, epoch_ms=epoch_ms, overrun_ms=overrun, n_active=n_active,
                                       n_admitted=len(getattr(self.sched, "A", [])), m_engine=m_eng, m_alloc=m_alloc,
                                       mbar=self.inst.mbar, mismatch=mismatch, lam=getattr(self.sched, "lam", 0.0),
                                       mu=getattr(self.sched, "mu", 0.0), skipped=0))
            if self.verbose and self.t - last_print >= 10.0:
                last_print = self.t
                print(f"[harness] t={self.t:6.1f}s active={n_active} admitted={len(getattr(self.sched, 'A', []))} "
                      f"commits={self.n_commits} held={m_alloc / self.inst.mbar:.2f} epoch={epoch_ms:.0f}ms "
                      f"rx={self.transport.bytes_received() / 1e6:.1f}MB", flush=True)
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
        # end: terminate what is left, let drains settle, collect the final events
        self.t = s * self.delta
        for tr in self.runs.values():
            if tr.phase == ACTIVE:
                self.terminate(tr, "horizon")
        t_end = self.clock() + settle + self.inst.delta_g
        while self.clock() < t_end:
            await asyncio.sleep(0.02)
            self._apply_events()
        for tr in self.runs.values():
            tr.phase = DONE
        return self.metrics_dict()

    def metrics_dict(self) -> dict:
        m = self.metrics()
        d = dict(n_tasks=m.n_tasks, dca=m.dca, coverage=m.coverage, waf=m.waf, p95_latency=m.p95_latency,
                 mean_latency=m.mean_latency, total_airtime=m.total_airtime, revoked=m.revoked,
                 terminated_early=m.terminated_early, fallbacks=m.fallbacks, admitted_views=m.admitted_views,
                 n_epochs=self.n_epochs, overruns=self.n_overruns, skipped_slots=self.n_skipped,
                 reserve_fail=self.n_reserve_fail, sum_bad=self.n_sum_bad, release_unused=self.n_release_unused,
                 granted_airtime=sum(self.granted_air.values()))
        ex = m.extra or {}
        for k in ("rollouts", "admitted", "rej_index", "rej_joint", "rej_reserve", "rej_demand", "term_p1", "term_p2",
                  "revoked_p1", "lam_mean", "mu_mean", "epoch_time"):
            if k in ex:
                d[k] = ex[k]
        return d


class Replayer:
    """Open-loop replay of a recorded control sequence on any transport."""

    def __init__(self, transport: HostTransport, log_path: str, metrics: MetricsLog, clock=time.perf_counter,
                 verbose: bool = True):
        self.transport = transport
        self.actions = read_log(log_path)
        self.mlog = metrics
        self.clock = clock
        self.verbose = verbose
        self.hold: Dict[int, float] = {}
        self.n_reserve_fail = 0
        self.n_commits = 0
        self.live: set = set()

    def _apply_events(self):
        for e in self.transport.poll_events():
            self.mlog.on_event(e)
            if e.kind == "COMMIT":
                self.n_commits += 1
                meta = self.mlog.vid_meta.get(e.vid, {})
                self.transport.consume(e.vid, self.hold.get(e.vid, 0.0), meta.get("task", 0))
            elif e.kind in ("RECLAIMED", "QUARANTINED"):
                self.live.discard(e.vid)

    async def run(self, settle: float = 1.0, delta_g: float = 0.25):
        t0 = self.clock()
        i = 0
        last_print = 0.0
        n = len(self.actions)
        while i < n:
            a = self.actions[i]
            target = t0 + a["t"]
            now = self.clock()
            if now < target:
                await asyncio.sleep(min(target - now, 0.01))
                self._apply_events()
                continue
            kind = a["a"]
            if kind == "reserve":
                ok = self.transport.reserve(a["vid"], a["task"], a["source"], a["size"], a["hold"])
                if ok:
                    self.hold[a["vid"]] = a["hold"]
                    self.live.add(a["vid"])
                    self.mlog.vid_meta[a["vid"]] = dict(task=a["task"], source=a["source"], size=a["size"], hold=a["hold"])
                else:
                    self.n_reserve_fail += 1
            elif kind == "grant":
                gs = [Grant(0, g[0], g[1], g[2], g[3], g[4], slot=g[5]) for g in a["g"] if g[0] in self.live]
                if gs:
                    self.transport.grant(gs)
            elif kind == "cancel":
                if a["vid"] in self.live:
                    self.transport.cancel(a["vid"], a["reason"])
            i += 1
            if self.verbose and a["t"] - last_print >= 10.0:
                last_print = a["t"]
                print(f"[replay] t={a['t']:6.1f}s commits={self.n_commits} live={len(self.live)} "
                      f"rx={self.transport.bytes_received() / 1e6:.1f}MB", flush=True)
        t_end = self.clock() + settle + delta_g
        while self.clock() < t_end:
            await asyncio.sleep(0.02)
            self._apply_events()
        for vid in list(self.live):
            self.transport.cancel(vid, "horizon")
        t_end = self.clock() + delta_g + 0.5
        while self.clock() < t_end:
            await asyncio.sleep(0.02)
            self._apply_events()
        return dict(n_actions=n, reserve_fail=self.n_reserve_fail, commits=self.n_commits)
