"""WiFetch-over-QUIC host (aioquic): the same scheduler, slot allocator (pinned slots, asynchronous
copies, commit event) and harness API as T1, with QUIC as the transport.

Per source one QUIC connection; the client opens a bidirectional control stream (JSON lines: HELLO,
DESC_ACK, CANCEL_ACK; host -> RESERVE, PULL, CANCEL, COMMIT) and one unidirectional data stream per
view (8-byte header vid, version, then the payload). A grant is an application-layer PULL: the client
writes the granted bytes into the stream, QUIC's loss recovery, flow and congestion control deliver
them. There are no keys or bounded descriptors: data is accepted on the stream of a reserved view of
the right version and placed at the stream offset. Cancel = CANCEL message + STOP_SENDING on the data
stream; the slot then drains through the same allocator state machine as T1 (outstanding copy
events, grace) and the time at which the client's RESET_STREAM arrives is recorded (`t_reset`).
"""
from __future__ import annotations

import asyncio
import json
import os
import struct
import time
from functools import partial
from typing import Dict, List, Optional, Set

from aioquic.asyncio.protocol import QuicConnectionProtocol
from aioquic.asyncio.server import QuicServer
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import ConnectionTerminated, StreamDataReceived, StreamReset

from ..common.slots import SlotAllocator
from ..common.timing import udp_socket
from ..harness.api import ArrivalTracker, Grant, GrantRecord, TransportEvent
from .certs import ensure_cert

DATA_HDR = struct.Struct("!II")     # stream header: vid, version
FRAME_HDR = struct.Struct("!II")    # per-pull frame: gid, length (control-lag attribution)
ALPN = ["wifetch"]


class _InStream:
    __slots__ = ("buf", "vid", "version", "off", "slot", "dead", "gid", "frame_left")

    def __init__(self):
        self.buf = b""
        self.vid = None
        self.version = None
        self.off = 0
        self.slot = None
        self.dead = False
        self.gid = 0
        self.frame_left = 0


class _ServerProto(QuicConnectionProtocol):
    def __init__(self, *args, host: "QuicHost", **kwargs):
        super().__init__(*args, **kwargs)
        self.host = host
        self.ctrl_sid: Optional[int] = None
        self.source: Optional[int] = None
        self._ctrl_buf = b""
        self.streams: Dict[int, _InStream] = {}

    def datagram_received(self, data, addr):
        c0 = time.perf_counter()              # QUIC receive processing (decrypt, frames, events, ACKs)
        super().datagram_received(data, addr)
        self.host.tracker.rx_cpu += time.perf_counter() - c0

    def _handle_timer(self):
        c0 = time.perf_counter()              # loss detection / retransmission timers
        super()._handle_timer()
        self.host.tracker.rx_cpu += time.perf_counter() - c0

    def quic_event_received(self, event):
        if isinstance(event, StreamDataReceived):
            sid = event.stream_id
            if not (sid & 2) and self.ctrl_sid is None:
                self.ctrl_sid = sid
            if sid == self.ctrl_sid:
                self._ctrl_buf += event.data
                while b"\n" in self._ctrl_buf:
                    line, self._ctrl_buf = self._ctrl_buf.split(b"\n", 1)
                    if line:
                        try:
                            self.host.on_ctrl(self, json.loads(line.decode()))
                        except ValueError:
                            pass
            else:
                c0 = time.perf_counter()      # application part: framing, validation, placement, commit
                self.host.on_data(self, sid, event.data, event.end_stream)
                self.host.app_cpu += time.perf_counter() - c0
        elif isinstance(event, StreamReset):
            self.host.on_reset(self, event.stream_id)
        elif isinstance(event, ConnectionTerminated):
            self.host.on_closed(self)

    def send_ctrl(self, msg: dict):
        if self.ctrl_sid is None:
            return
        self._quic.send_stream_data(self.ctrl_sid, (json.dumps(msg, separators=(",", ":")) + "\n").encode())
        self.transmit()


class QuicHost:
    name = "quic"

    def __init__(self, allocator: SlotAllocator, bind=("127.0.0.1", 31200), clock=time.perf_counter, cert_dir: Optional[str] = None):
        self.allocator = allocator
        self.bind = bind
        self.clock = clock
        self.cert_dir = cert_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "_quic")
        self.server: Optional[QuicServer] = None
        self._udp = None
        self.protos: Dict[int, _ServerProto] = {}
        self.tracker = ArrivalTracker(clock)
        self.app_cpu = 0.0          # part of rx_cpu spent above the QUIC stack (framing, validate, place, commit)
        self._events: List[TransportEvent] = []
        self.vid_source: Dict[int, int] = {}
        self.vid_stream: Dict[int, tuple] = {}        # vid -> (proto, sid)
        self.reset_times: Dict[int, float] = {}
        self._gid = 0
        self.n_data_events = 0
        self.n_resets = 0
        self.n_stream_rejected = 0
        self.last_snapshot: Dict[int, str] = {}

    async def start(self):
        cert, key = ensure_cert(self.cert_dir)
        cfg = QuicConfiguration(is_client=False, alpn_protocols=ALPN, idle_timeout=120.0, max_datagram_size=1200)
        cfg.max_data = 64 << 20
        cfg.max_stream_data = 8 << 20
        cfg.load_cert_chain(cert, key)
        loop = asyncio.get_event_loop()
        self.server = QuicServer(configuration=cfg, create_protocol=partial(_ServerProto, host=self))
        sock = udp_socket(self.bind)
        self._udp, _ = await loop.create_datagram_endpoint(lambda: self.server, sock=sock)

    async def stop(self):
        if self.server is not None:
            try:
                self.server.close()
            except Exception:
                pass

    def sources_ready(self) -> Set[int]:
        return set(self.protos)

    # ------------------------------------------------------------------ harness API
    def reserve(self, vid: int, task: int, source: int, size: int, hold: float = 0.0) -> bool:
        p = self.protos.get(source)
        if p is None:
            return False
        s = self.allocator.reserve(vid, size, task, source)
        if s is None:
            return False
        self.vid_source[vid] = source
        p.send_ctrl({"m": "RESERVE", "vid": vid, "task": task, "version": s.version, "size": size})
        return True

    def grant(self, grants: List[Grant]) -> None:
        for g in grants:
            p = self.protos.get(g.source)
            if p is None:
                continue
            self._gid += 1
            g.gid = self._gid
            g.t_sent = self.clock()
            self.tracker.on_grant(g)
            p.send_ctrl({"m": "PULL", "gid": g.gid, "vid": g.vid, "bytes": int(g.nbytes),
                         "start": round(g.start_rel, 4), "end": round(g.end_rel, 4)})

    def cancel(self, vid: int, reason: str = "revoke") -> None:
        s = self.allocator.lookup(vid)
        if s is not None:
            self.allocator.cancel(s, reason)
        src = self.vid_source.get(vid)
        p = self.protos.get(src) if src is not None else None
        if p is not None:
            p.send_ctrl({"m": "CANCEL", "vid": vid, "reason": reason})
        ps = self.vid_stream.get(vid)
        if ps is not None:
            proto, sid = ps
            st = proto.streams.get(sid)
            if st is not None and not st.dead:
                st.dead = True
                try:
                    proto._quic.stop_stream(sid, 1)
                    proto.transmit()
                except Exception:
                    pass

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
                p = self.protos.get(src) if src is not None else None
                if p is not None:
                    p.send_ctrl({"m": "COMMIT", "vid": e.vid})
            if e.kind in ("RECLAIMED", "QUARANTINED") and e.vid in self.reset_times:
                te.info["t_reset"] = self.reset_times.pop(e.vid)
            out.append(te)
        return out

    def grant_records(self) -> List[GrantRecord]:
        return self.tracker.records

    def bytes_received(self) -> int:
        return self.tracker.total

    def progress(self, vid: int) -> int:
        s = self.allocator.lookup(vid)
        return s.received if s is not None else self.tracker.view_bytes.get(vid, 0)

    def stats(self) -> dict:
        return dict(n_data_events=self.n_data_events, resets=self.n_resets, stream_rejected=self.n_stream_rejected,
                    rx_cpu_s=self.tracker.rx_cpu, app_cpu_s=self.app_cpu, untagged_bytes=self.tracker.untagged,
                    **self.allocator.stats())

    # ------------------------------------------------------------------ QUIC callbacks
    def on_ctrl(self, p: _ServerProto, msg: dict):
        m = msg.get("m")
        if m == "HELLO":
            src = int(msg["source"])
            p.source = src
            new = src not in self.protos
            self.protos[src] = p
            if new:
                self._events.append(TransportEvent("SOURCE_UP", -1, self.clock(), {"source": src}))
        elif m == "DESC_ACK":
            self.allocator.set_expected(int(msg["vid"]), int(msg["crc"]), int(msg["sum"]))
            self._events.append(TransportEvent("DESC_ACK", int(msg["vid"]), self.clock(), {}))
        elif m == "CANCEL_ACK":
            self._events.append(TransportEvent("CANCEL_ACK", int(msg["vid"]), self.clock(), {}))

    def on_data(self, p: _ServerProto, sid: int, data: bytes, end: bool):
        self.n_data_events += 1
        st = p.streams.get(sid)
        if st is None:
            st = _InStream()
            p.streams[sid] = st
        if st.dead:
            if st.slot is not None:
                self.allocator.note_late(st.slot, len(data))
            return
        if st.vid is None:
            st.buf += data
            if len(st.buf) < DATA_HDR.size:
                return
            st.vid, st.version = DATA_HDR.unpack_from(st.buf)
            data = st.buf[DATA_HDR.size:]
            st.buf = b""
            s = self.allocator.lookup(st.vid)
            if s is None or s.version != st.version:
                self.n_stream_rejected += 1
                st.dead = True
                try:
                    p._quic.stop_stream(sid, 2)
                    p.transmit()
                except Exception:
                    pass
                return
            st.slot = s
            self.vid_stream[st.vid] = (p, sid)
        # frames: (gid, length) header then payload bytes, contiguous in the view
        buf = st.buf + data if st.buf else data
        st.buf = b""
        pos = 0
        s = st.slot
        while pos < len(buf):
            if st.frame_left == 0:
                if len(buf) - pos < FRAME_HDR.size:
                    st.buf = buf[pos:]
                    break
                st.gid, st.frame_left = FRAME_HDR.unpack_from(buf, pos)
                pos += FRAME_HDR.size
                continue
            n = min(st.frame_left, len(buf) - pos)
            chunk = buf[pos:pos + n]
            pos += n
            st.frame_left -= n
            ok, why = self.allocator.validate(s.key, st.version, st.vid, st.off, n)
            if ok is None:
                st.dead = True
                return
            complete = self.allocator.place(s, st.off, chunk)
            st.off += n
            self.tracker.on_bytes(s.source, st.vid, n, st.gid)
            if complete:
                self.allocator.commit(s)
        if end:
            st.dead = True
            self.vid_stream.pop(st.vid, None)

    def on_reset(self, p: _ServerProto, sid: int):
        self.n_resets += 1
        st = p.streams.get(sid)
        if st is not None:
            st.dead = True
            if st.vid is not None:
                self.reset_times[st.vid] = self.clock()
                self.vid_stream.pop(st.vid, None)

    def on_closed(self, p: _ServerProto):
        if p.source is not None and self.protos.get(p.source) is p:
            self.protos.pop(p.source, None)
