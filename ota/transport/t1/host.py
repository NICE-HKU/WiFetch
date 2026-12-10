"""T1 host (receiver + control plane) over one UDP socket.

Control (reliable, JSON): RESERVE{vid,task,key,version,size,seg} -> source; DESC_ACK{vid,crc,sum} <- source;
GRANT{gid,vid,bytes,start,end,missing} (unacknowledged); CANCEL{vid,version} -> source; CANCEL_ACK <- source;
COMMIT{vid} -> source (outcome). Data: segments validated by (key, version, bounds), placed into the pinned
slot by an asynchronous copy, committed through the allocator (CRC + visibility event).
"""
from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Optional, Set

from ..common import proto
from ..common.slots import SlotAllocator, WRITING, RESERVED
from ..common.timing import udp_socket
from ..harness.api import ArrivalTracker, Grant, GrantRecord, TransportEvent


class _Proto(asyncio.DatagramProtocol):
    def __init__(self, host: "T1Host"):
        self.host = host

    def connection_made(self, transport):
        self.host._udp = transport

    def datagram_received(self, data, addr):
        self.host.on_datagram(data, addr)

    def error_received(self, exc):
        self.host.n_sock_err += 1


class T1Host:
    name = "t1"

    def __init__(self, allocator: SlotAllocator, bind=("127.0.0.1", 31000), clock=time.perf_counter,
                 seg_payload: int = proto.SEG_PAYLOAD, missing_max: int = 32, stall_margin: float = 0.0):
        # stall_margin: a view counts as stalled (every gap, tail included, is reported missing) only if nothing
        # arrived since the previous grant AND that grant's window ended at least this long ago. 0 = phase A's rule
        # (25 ms slots); at 10 ms slots and 1 Mbit/s one segment per slot is normal, and the phase-A rule re-requested
        # bytes still in flight (duplicates, relay queue overflow), so the live-VLM runs use 20 ms
        self.stall_margin = stall_margin
        self._last_grant_end: Dict[int, float] = {}
        self.allocator = allocator
        self.bind = bind
        self.clock = clock
        self.seg = seg_payload
        self.missing_max = missing_max
        self._udp = None
        self.ctrl = proto.ReliableControl(self._send_raw)
        self.sources: Dict[int, tuple] = {}
        self._events: List[TransportEvent] = []
        self.tracker = ArrivalTracker(clock)
        self._gid = 0
        self.n_sock_err = 0
        self.n_data = 0
        self.n_bad_crc = 0
        self.vid_source: Dict[int, int] = {}
        self.vid_hold: Dict[int, float] = {}
        self._last_grant_t: Dict[int, float] = {}
        self.last_snapshot: Dict[int, str] = {}

    # ------------------------------------------------------------------ lifecycle
    async def start(self):
        loop = asyncio.get_event_loop()
        sock = udp_socket(self.bind)
        await loop.create_datagram_endpoint(lambda: _Proto(self), sock=sock)
        self.ctrl.start()

    async def stop(self):
        self.ctrl.stop()
        if self._udp is not None:
            self._udp.close()

    def _send_raw(self, data: bytes, addr):
        if self._udp is not None:
            self._udp.sendto(data, addr)

    def sources_ready(self) -> Set[int]:
        return set(self.sources)

    # ------------------------------------------------------------------ harness API
    def reserve(self, vid: int, task: int, source: int, size: int, hold: float = 0.0) -> bool:
        addr = self.sources.get(source)
        if addr is None:
            return False
        s = self.allocator.reserve(vid, size, task, source)
        if s is None:
            return False
        self.vid_source[vid] = source
        self.vid_hold[vid] = hold
        self.ctrl.send(addr, {"m": "RESERVE", "vid": vid, "task": task, "key": s.key, "version": s.version,
                              "size": size, "seg": self.seg})
        return True

    def grant(self, grants: List[Grant]) -> None:
        for g in grants:
            addr = self.sources.get(g.source)
            if addr is None:
                continue
            s = self.allocator.lookup(g.vid)
            missing = []
            if s is not None and s.coverage is not None and s.received > 0:
                # a view that received nothing since the previous grant has stalled: report every gap
                # (tail losses included), otherwise only holes below the receive frontier
                last_g = self._last_grant_t.get(g.vid)
                stalled = last_g is not None and s.t_last is not None and s.t_last < last_g
                if stalled and self.stall_margin > 0:
                    stalled = self.clock() - self._last_grant_end.get(g.vid, 0.0) >= self.stall_margin
                missing = self._missing_ranges(s, full=stalled)
            self._gid += 1
            g.gid = self._gid
            g.t_sent = self.clock()
            self._last_grant_t[g.vid] = g.t_sent
            self._last_grant_end[g.vid] = g.t_sent + g.end_rel
            self.tracker.on_grant(g)
            self.ctrl.send(addr, {"m": "GRANT", "gid": g.gid, "vid": g.vid, "bytes": int(g.nbytes),
                                  "start": round(g.start_rel, 4), "end": round(g.end_rel, 4), "missing": missing},
                           reliable=False)

    def _missing_ranges(self, s, full: bool = False) -> list:
        import numpy as np
        # holes strictly below the receive frontier: a later segment arrived, so these were lost
        cov = s.coverage if full else s.coverage[: s.frontier]
        if cov.all():
            return []
        d = np.diff(np.concatenate(([0], (~cov).astype(np.int8), [0])))
        starts = np.nonzero(d == 1)[0]
        ends = np.nonzero(d == -1)[0]
        out = [[int(a), int(b - a)] for a, b in zip(starts, ends)]
        return out[: self.missing_max]

    def cancel(self, vid: int, reason: str = "revoke") -> None:
        s = self.allocator.lookup(vid)
        source = self.vid_source.get(vid)
        version = s.version if s is not None else 0
        if s is not None:
            self.allocator.cancel(s, reason)
        addr = self.sources.get(source) if source is not None else None
        if addr is not None:
            self.ctrl.send(addr, {"m": "CANCEL", "vid": vid, "version": version, "reason": reason})

    def consume(self, vid: int, hold: float, key: int) -> None:
        s = self.allocator.lookup(vid)
        if s is not None:
            self.allocator.consume(s, hold, key)

    def poll_events(self) -> List[TransportEvent]:
        out = self._events
        self._events = []
        self.last_snapshot, evs = self.allocator.snapshot_and_drain()
        for e in evs:
            te = TransportEvent.from_slot(e)
            if e.kind == "COMMIT":
                src = self.vid_source.get(e.vid)
                addr = self.sources.get(src) if src is not None else None
                if addr is not None:
                    self.ctrl.send(addr, {"m": "COMMIT", "vid": e.vid})
            out.append(te)
        return out

    def grant_records(self) -> List[GrantRecord]:
        return self.tracker.records

    def bytes_received(self) -> int:
        return self.tracker.total

    def progress(self, vid: int) -> int:
        """Bytes of the view's current version placed so far."""
        s = self.allocator.lookup(vid)
        return s.received if s is not None else self.tracker.view_bytes.get(vid, 0)

    def stats(self) -> dict:
        # T1 has no stack below the receive path: the application part (parse, validate, place, commit)
        # is the whole receive-path busy time
        return dict(n_data=self.n_data, bad_crc=self.n_bad_crc, sock_err=self.n_sock_err, ctrl_retx=self.ctrl.n_retx,
                    rx_cpu_s=self.tracker.rx_cpu, rx_elapsed_s=self.tracker.rx_elapsed,
                    app_cpu_s=self.tracker.rx_cpu, untagged_bytes=self.tracker.untagged,
                    **self.allocator.stats())

    # ------------------------------------------------------------------ receive path
    def on_datagram(self, data: bytes, addr):
        typ = proto.datagram_type(data)
        if typ == proto.T_DATA:
            c0, w0 = time.thread_time(), time.perf_counter()
            self._on_segment(data, addr)
            self.tracker.rx_cpu += time.thread_time() - c0
            self.tracker.rx_elapsed += time.perf_counter() - w0
        elif typ in (proto.T_CTRL, proto.T_ACK):
            msg = self.ctrl.on_datagram(data, addr)
            if msg is not None:
                self._on_ctrl(msg, addr)

    def _on_segment(self, data: bytes, addr):
        self.n_data += 1
        r = proto.unpack_segment(data)
        if r is None:
            return
        if r == "crc":
            self.n_bad_crc += 1
            self.allocator.rejected["crc"] += 1
            return
        key, version, vid, offset, payload, gid = r
        s, why = self.allocator.validate(key, version, vid, offset, len(payload))
        if s is None:
            return
        source = s.source
        before = s.received
        complete = self.allocator.place(s, offset, payload)
        self.tracker.on_bytes(source, vid, len(payload), gid, unique=s.received-before)
        if complete:
            self.allocator.commit(s)

    def _on_ctrl(self, msg: dict, addr):
        m = msg.get("m")
        if m == "HELLO":
            src = int(msg["source"])
            new = src not in self.sources
            self.sources[src] = addr
            if new:
                self._events.append(TransportEvent("SOURCE_UP", -1, self.clock(), {"source": src}))
        elif m == "DESC_ACK":
            self.allocator.set_expected(int(msg["vid"]), int(msg["crc"]), int(msg["sum"]))
            slot = self.allocator.lookup(int(msg["vid"]))
            self._events.append(TransportEvent("DESC_ACK", int(msg["vid"]), self.clock(), {"t_control": slot.t_reserved if slot else None}))
        elif m == "CANCEL_ACK":
            slot = self.allocator.lookup(int(msg["vid"]))
            self._events.append(TransportEvent("CANCEL_ACK", int(msg["vid"]), self.clock(), {"t_control": slot.t_cancel if slot else None}))
