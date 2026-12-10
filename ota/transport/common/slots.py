"""Slot allocator: the receiver-side write lifecycle of Section 3.3 / 4.2 on a pool of fixed-size
pinned slots.

  FREE -> RESERVED -> WRITING -> COMMITTING -> COMMITTED -> CONSUMED -> FREE
  RESERVED | WRITING | COMMITTING -> DRAINING -> FREE | QUARANTINED          (revoke)

Invariants enforced here (Proposition safety):
  (I1) a slot is COMMITTED only when the byte coverage of the current version is complete and the
       CRC32 over the pinned slot equals the sender's;
  (I2) `validate` accepts a segment only if key, version and bounds match a RESERVED/WRITING slot;
  (I3) the commit event is recorded after the last placement copy; the consumer waits for it;
  (I4) a cancelled write never commits (DRAINING never leads to COMMITTED);
  (I5) FREE is reached only after every placement event fired (or forced quiescence confirmed) and the
       grace period elapsed; a slot whose quiescence cannot be confirmed within the budget is
       QUARANTINED and never handed out again; every reservation bumps the version.

Memory accounting: every non-FREE slot (DRAINING and QUARANTINED included) holds `slot_bytes`;
`reserve` asserts that held bytes never exceed `mbar`.
Thread model: `reserve/validate/place/commit/cancel/consume` are called from the owner (event loop)
thread; completion waits run in a small thread pool and push `SlotEvent`s onto `events`.
"""
from __future__ import annotations

import math
import queue
import secrets
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .backend import Backend, consume_result, wait_event

FREE, RESERVED, WRITING, COMMITTING, COMMITTED, CONSUMED, DRAINING, QUARANTINED = (
    "FREE", "RESERVED", "WRITING", "COMMITTING", "COMMITTED", "CONSUMED", "DRAINING", "QUARANTINED")
HELD_STATES = (RESERVED, WRITING, COMMITTING, COMMITTED, CONSUMED, DRAINING, QUARANTINED)


@dataclass
class DrainConfig:
    completion_timeout: float = 0.05   # wait for outstanding placement events
    force_budget: float = 0.05         # budget for forced quiescence (copy-stream synchronize)
    grace: float = 0.15                # > maximum segment lifetime on the wireless hop
    force_quiescence: bool = True      # platform has a verified mechanism (False -> quarantine instead)

    @property
    def delta_g(self) -> float:
        return self.completion_timeout + self.force_budget + self.grace


@dataclass
class SlotEvent:
    kind: str            # COMMIT | CONSUMED | RECLAIMED | QUARANTINED | INTEGRITY_FAIL
    vid: int
    t: float
    slot: int
    info: dict = field(default_factory=dict)


class Slot:
    __slots__ = ("idx", "state", "vid", "task", "source", "key", "version", "size", "coverage", "received",
                 "duplicates", "t_reserved", "t_first", "t_last", "t_crc_ok", "t_visible", "t_cancel",
                 "t_quiescent", "t_free", "t_consumed", "last_event", "commit_event", "consumer_event",
                 "expected_crc", "expected_sum", "forced", "cancel_reason", "late_segments", "late_bytes",
                 "t_late_last", "pending_commit", "gen", "frontier")

    def __init__(self, idx: int):
        self.idx = idx
        self.state = FREE
        self.vid = -1
        self.task = -1
        self.source = -1
        self.key = 0
        self.version = 0
        self.size = 0
        self.coverage: Optional[np.ndarray] = None
        self.received = 0
        self.duplicates = 0
        self.t_reserved = self.t_first = self.t_last = self.t_crc_ok = self.t_visible = None
        self.t_cancel = self.t_quiescent = self.t_free = self.t_consumed = None
        self.last_event = None
        self.commit_event = None
        self.consumer_event = None
        self.expected_crc: Optional[int] = None
        self.expected_sum: Optional[int] = None
        self.forced = False
        self.cancel_reason = ""
        self.late_segments = 0
        self.late_bytes = 0
        self.t_late_last = None     # arrival time of the last segment rejected as late (cancel -> sender stopped)
        self.pending_commit = False
        self.gen = 0            # reservation generation (guards stale completion callbacks)
        self.frontier = 0       # highest covered byte offset + 1 (holes below it are losses)

    @property
    def complete(self) -> bool:
        return self.received >= self.size


class SlotAllocator:
    def __init__(self, backend: Backend, drain: DrainConfig = DrainConfig(), clock: Callable[[], float] = time.perf_counter,
                 workers: int = 32):
        # completion waits (commit events, consumer events, drains) each occupy a worker while they
        # block; with a handful of workers the drain of a cancelled slot queues behind long GPU reads
        # and its measured DRAINING time becomes a thread-pool artifact, hence the generous pool
        self.backend = backend
        self.drain = drain
        self.clock = clock
        self.n_slots = backend.n_slots
        self.slot_bytes = backend.slot_bytes
        self.mbar = self.n_slots * self.slot_bytes
        self.slots = [Slot(i) for i in range(self.n_slots)]
        self._free: List[int] = list(range(self.n_slots))
        self._by_vid: Dict[int, Slot] = {}
        self._cancelled_vids: Dict[int, Slot] = {}       # recently cancelled vid -> slot (classify late segments)
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="slot-completion")
        self.events: "queue.SimpleQueue[SlotEvent]" = queue.SimpleQueue()
        self.rejected: Dict[str, int] = {k: 0 for k in ("no_slot", "key", "version", "state", "bounds", "dup", "crc", "late")}
        self.n_reserve_fail = 0
        self.n_integrity_fail = 0
        self.n_quarantined = 0
        self.n_forced = 0
        self.peak_held = 0
        self.drain_violations = 0
        self.closed = False

    # ------------------------------------------------------------------ accounting
    @property
    def held_slots(self) -> int:
        return self.n_slots - len(self._free)

    @property
    def held_bytes(self) -> int:
        return self.held_slots * self.slot_bytes

    def held_vids(self) -> Dict[int, str]:
        """vid -> state of every slot that holds memory (DRAINING / QUARANTINED included)."""
        with self._lock:
            return {s.vid: s.state for s in self.slots if s.state != FREE}

    def can_reserve(self, n: int = 1) -> bool:
        return len(self._free) >= n and (self.held_slots + n) * self.slot_bytes <= self.mbar

    # ------------------------------------------------------------------ lifecycle
    def reserve(self, vid: int, size: int, task: int = -1, source: int = -1) -> Optional[Slot]:
        with self._lock:
            if size > self.slot_bytes or not self._free:
                self.n_reserve_fail += 1
                return None
            assert (self.held_slots + 1) * self.slot_bytes <= self.mbar, "reservation would exceed Mbar"
            idx = self._free.pop(0)
            s = self.slots[idx]
            assert s.state == FREE
            s.gen += 1
            s.state = RESERVED
            s.vid, s.task, s.source, s.size = vid, task, source, size
            s.key = secrets.randbits(64) | 1
            s.version = (s.version + 1) & 0xFFFFFFFF          # new version on every reuse (I5)
            s.coverage = np.zeros(size, dtype=bool)
            s.received = s.duplicates = s.late_segments = s.late_bytes = 0
            s.t_late_last = None
            s.frontier = 0
            s.t_reserved = self.clock()
            s.t_first = s.t_last = s.t_crc_ok = s.t_visible = s.t_cancel = s.t_quiescent = s.t_free = s.t_consumed = None
            s.last_event = s.commit_event = s.consumer_event = None
            s.expected_crc = s.expected_sum = None
            s.forced = False
            s.cancel_reason = ""
            s.pending_commit = False
            self._by_vid[vid] = s
            self._cancelled_vids.pop(vid, None)
            self.peak_held = max(self.peak_held, self.held_bytes)
            return s

    def lookup(self, vid: int) -> Optional[Slot]:
        return self._by_vid.get(vid)

    def set_expected(self, vid: int, crc: int, bsum: int) -> Optional[Slot]:
        """Sender-reported integrity values; starts the commit if the write already completed."""
        s = self._by_vid.get(vid)
        if s is None:
            return None
        s.expected_crc, s.expected_sum = crc, bsum
        if s.pending_commit and s.state == WRITING:
            self.commit(s)
        return s

    def validate(self, key: int, version: int, vid: int, offset: int, length: int):
        """(I2). Returns (slot, None) or (None, reason)."""
        s = self._by_vid.get(vid)
        if s is None:
            c = self._cancelled_vids.get(vid)
            if c is not None:
                self.note_late(c, length)
                return None, "late"
            self.rejected["no_slot"] += 1
            return None, "no_slot"
        if s.state not in (RESERVED, WRITING):
            if s.state == DRAINING:
                self.note_late(s, length)
                return None, "late"
            self.rejected["state"] += 1
            return None, "state"
        if key != s.key:
            self.rejected["key"] += 1
            return None, "key"
        if version != s.version:
            self.rejected["version"] += 1
            return None, "version"
        if offset < 0 or length <= 0 or offset + length > s.size:
            self.rejected["bounds"] += 1
            return None, "bounds"
        return s, None

    def note_late(self, s: Slot, length: int) -> None:
        """Account a segment of a cancelled write that arrived after the revoke (dropped)."""
        s.late_segments += 1
        s.late_bytes += length
        s.t_late_last = self.clock()
        self.rejected["late"] += 1

    def place(self, s: Slot, offset: int, payload) -> bool:
        """Place a validated segment; returns True when the coverage became complete."""
        n = len(payload)
        cov = s.coverage[offset:offset + n]
        prev = int(cov.sum())
        if prev == n:
            s.duplicates += 1
            self.rejected["dup"] += 1
            return False
        t = self.clock()
        if s.t_first is None:
            s.t_first = t
        s.t_last = t
        s.last_event = self.backend.place(s.idx, offset, payload)
        cov[:] = True
        s.received += n - prev
        s.frontier = max(s.frontier, offset + n)
        s.state = WRITING
        return s.received >= s.size

    def commit(self, s: Slot) -> bool:
        """(I1) CRC over the pinned slot against the sender's value, then the visibility event. The
        state becomes COMMITTED (event COMMIT) when the event fires. Returns False if deferred/failed."""
        if s.state != WRITING or not s.complete:
            return False
        if s.expected_crc is None:
            s.pending_commit = True              # sender's descriptor ack not here yet
            return False
        s.pending_commit = False
        crc = zlib.crc32(self.backend.host[s.idx, :s.size]) & 0xFFFFFFFF
        if crc != s.expected_crc:
            self.n_integrity_fail += 1
            with self._lock:
                self.events.put(SlotEvent("INTEGRITY_FAIL", s.vid, self.clock(), s.idx, {"crc": crc, "expected": s.expected_crc}))
            self.cancel(s, "integrity")
            return False
        s.t_crc_ok = self.clock()
        s.state = COMMITTING
        s.commit_event = self.backend.record(s.idx)
        gen = s.gen
        self._pool.submit(self._wait_commit, s, gen)
        return True

    def _wait_commit(self, s: Slot, gen: int):
        wait_event(s.commit_event, None)
        with self._lock:
            if s.gen != gen or s.state != COMMITTING:
                return                           # cancelled meanwhile (I4): never report committed
            s.state = COMMITTED
            s.t_visible = self.clock()
            self.events.put(SlotEvent("COMMIT", s.vid, s.t_visible, s.idx,
                                      {"size": s.size, "t_first": s.t_first, "t_last": s.t_last, "t_crc_ok": s.t_crc_ok,
                                       "t_reserved": s.t_reserved, "duplicates": s.duplicates}))

    def cancel(self, s: Slot, reason: str = "revoke") -> bool:
        """REVOKE steps (2)-(4): invalidate key, bump version, drain, grace, FREE (or QUARANTINED)."""
        with self._lock:
            if s.state not in (RESERVED, WRITING, COMMITTING):
                return False
            s.state = DRAINING
            s.key = 0
            s.version = (s.version + 1) & 0xFFFFFFFF
            s.t_cancel = self.clock()
            s.cancel_reason = reason
            s.pending_commit = False
            self._by_vid.pop(s.vid, None)
            self._cancelled_vids[s.vid] = s
            if len(self._cancelled_vids) > 4096:
                self._cancelled_vids.pop(next(iter(self._cancelled_vids)))
            gen = s.gen
        self._pool.submit(self._drain, s, gen)
        return True

    def _drain(self, s: Slot, gen: int):
        d = self.drain
        ev = s.last_event if s.commit_event is None else s.commit_event
        ok = wait_event(ev, d.completion_timeout)
        forced = False
        if not ok:
            if d.force_quiescence:
                forced = True
                ok = self.backend.force_quiescence(d.force_budget)
            if not ok:
                with self._lock:
                    s.state = QUARANTINED
                    s.forced = forced
                    self.n_quarantined += 1
                    self.events.put(SlotEvent("QUARANTINED", s.vid, self.clock(), s.idx,
                                              {"t_cancel": s.t_cancel, "forced": forced, "reason": s.cancel_reason}))
                return
        s.t_quiescent = self.clock()
        s.forced = forced
        if forced:
            self.n_forced += 1
        if d.grace > 0:
            time.sleep(d.grace)
        with self._lock:
            if s.gen != gen or s.state != DRAINING:
                return
            self._release(s, "cancel")

    def _release(self, s: Slot, how: str):
        t = self.clock()
        s.t_free = t
        info = {"how": how, "reason": s.cancel_reason, "forced": s.forced, "late_segments": s.late_segments,
                "late_bytes": s.late_bytes, "t_late_last": s.t_late_last, "t_cancel": s.t_cancel, "t_quiescent": s.t_quiescent,
                "t_consumed": s.t_consumed, "received": s.received, "size": s.size}
        if how == "cancel":
            dur = t - s.t_cancel
            info["drain_duration"] = dur
            if dur > self.drain.delta_g + 0.02:        # 20 ms scheduling tolerance
                self.drain_violations += 1
                info["violation"] = True
        vid = s.vid
        s.state = FREE
        s.coverage = None
        s.last_event = s.commit_event = s.consumer_event = None
        if self._by_vid.get(vid) is s:
            self._by_vid.pop(vid, None)
        self._free.append(s.idx)
        self.events.put(SlotEvent("RECLAIMED", vid, t, s.idx, info))

    def consume(self, s: Slot, hold: float, key: int) -> bool:
        """Executor: GPU work on a COMMITTED slot (waits for the commit event on the consumer stream).
        When done the slot is CONSUMED, its byte sum is checked against the sender's, and it is released."""
        if s.state != COMMITTED:
            return False
        s.consumer_event = self.backend.consume(s.idx, s.size, hold, s.commit_event, key)
        gen = s.gen
        self._pool.submit(self._wait_consumed, s, gen)
        return True

    def _wait_consumed(self, s: Slot, gen: int):
        wait_event(s.consumer_event, None)
        with self._lock:
            if s.gen != gen or s.state != COMMITTED:
                return
            s.state = CONSUMED
            s.t_consumed = self.clock()
            bsum = consume_result(s.consumer_event)
            ok = (s.expected_sum is None) or (bsum == s.expected_sum)
            self.events.put(SlotEvent("CONSUMED", s.vid, s.t_consumed, s.idx,
                                      {"sum_ok": ok, "sum": bsum, "expected": s.expected_sum, "t_visible": s.t_visible}))
            self._release(s, "consumed")

    def release_committed(self, s: Slot, how: str = "unused") -> bool:
        """Release a COMMITTED slot that the executor will not read (task answered without it)."""
        with self._lock:
            if s.state != COMMITTED:
                return False
            gen = s.gen
            s.state = CONSUMED
        def _rel():
            wait_event(s.commit_event, None)
            with self._lock:
                if s.gen == gen and s.state == CONSUMED:
                    self._release(s, how)
        self._pool.submit(_rel)
        return True

    def drain_events(self) -> List[SlotEvent]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def snapshot_and_drain(self):
        """Atomically: (vid -> state of every held slot, all pending events). Applying the events to a
        consumer's state must reproduce the snapshot exactly (the per-epoch consistency check)."""
        with self._lock:
            held = {s.vid: s.state for s in self.slots if s.state != FREE}
            evs = self.drain_events()
        return held, evs

    def quiesce_all(self, timeout: float = 5.0) -> None:
        """Cancel every live write and wait for drains (run end)."""
        with self._lock:
            live = [s for s in self.slots if s.state in (RESERVED, WRITING, COMMITTING)]
        for s in live:
            self.cancel(s, "shutdown")
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if all(s.state in (FREE, QUARANTINED, COMMITTED, CONSUMED) for s in self.slots):
                    break
            time.sleep(0.01)

    def close(self):
        self.closed = True
        self._pool.shutdown(wait=False)
        self.backend.close()

    def stats(self) -> dict:
        return dict(n_slots=self.n_slots, slot_bytes=self.slot_bytes, mbar=self.mbar, held_bytes=self.held_bytes,
                    peak_held=self.peak_held, rejected=dict(self.rejected), reserve_fail=self.n_reserve_fail,
                    integrity_fail=self.n_integrity_fail, quarantined=self.n_quarantined, forced=self.n_forced,
                    drain_violations=self.drain_violations)
