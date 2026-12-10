"""Grant-paced WiFetch-over-QUIC host (`quic_paced`).

Same scheduler, slot allocator, pinned slots, asynchronous copies, commit event and reclaim path as the
standard QUIC baseline (`host.py`, which this subclasses) and as T1. What changes is the control of the
data path, so that the comparison with T1 isolates the stack from the control scheme:

  * one unidirectional stream per view (as before), but every segment on it carries a T1-style
    descriptor header (key, version, gid, offset, length) and the receiver validates each one with
    the allocator's `validate` (key / version / bounds) exactly like T1 — data is accepted because
    it matches the descriptor, not because it arrived on a stream;
  * the client sends only inside grant windows, the granted number of bytes, paced with T1's rule
    (`t1.client.plan_segments` / `pace_segments`); the QUIC stack's congestion window is fixed large
    and its pacer disabled (`fixed_cc.py`), so grant timing is not re-shaped below the application;
  * revoke: `allocator.cancel` invalidates the key and bumps the version, so every later segment of
    that stream fails validation locally and is dropped at once (counted as late, time-stamped);
    the host also sends CANCEL and STOP_SENDING; the client's RESET_STREAM arrival is recorded.
"""
from __future__ import annotations

import asyncio
import os
import struct
import time
from functools import partial
from typing import Dict, Optional

from aioquic.asyncio.server import QuicServer
from aioquic.quic.configuration import QuicConfiguration

from ..common.slots import SlotAllocator
from ..common.timing import udp_socket
from ..harness.api import Grant
from .certs import ensure_cert
from .fixed_cc import configure_fixed, disable_stack_pacing
from .host import ALPN, DATA_HDR, QuicHost, _ServerProto

PFRAME_HDR = struct.Struct("!QIIIH")   # key, version, gid, offset, length (22 B) per segment
SEG_PAYLOAD = 1200                      # same segment size as T1 (whole-segment grant rounding identical)


class _PacedInStream:
    __slots__ = ("buf", "vid", "version", "slot", "dead", "key", "fver", "gid", "foff", "fpos", "frame_left")

    def __init__(self):
        self.buf = b""
        self.vid = None
        self.version = None
        self.slot = None
        self.dead = False
        self.key = 0
        self.fver = 0
        self.gid = 0
        self.foff = 0
        self.fpos = 0
        self.frame_left = 0


class _PacedServerProto(_ServerProto):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        disable_stack_pacing(self._quic)


class PacedQuicHost(QuicHost):
    name = "quic_paced"

    def __init__(self, allocator: SlotAllocator, bind=("127.0.0.1", 31300), clock=time.perf_counter,
                 cert_dir: Optional[str] = None, seg_payload: int = SEG_PAYLOAD):
        super().__init__(allocator, bind, clock, cert_dir)
        self.seg = seg_payload
        self.n_frame_rejected = 0

    async def start(self):
        cert, key = ensure_cert(self.cert_dir)
        cfg = QuicConfiguration(is_client=False, alpn_protocols=ALPN, idle_timeout=120.0)
        cfg.max_data = 64 << 20
        cfg.max_stream_data = 8 << 20
        configure_fixed(cfg)          # fixed window + 1280-byte datagrams (one segment per packet)
        cfg.load_cert_chain(cert, key)
        loop = asyncio.get_event_loop()
        self.server = QuicServer(configuration=cfg, create_protocol=partial(_PacedServerProto, host=self))
        sock = udp_socket(self.bind)
        self._udp, _ = await loop.create_datagram_endpoint(lambda: self.server, sock=sock)

    # ------------------------------------------------------------------ harness API
    def reserve(self, vid: int, task: int, source: int, size: int, hold: float = 0.0) -> bool:
        p = self.protos.get(source)
        if p is None:
            return False
        s = self.allocator.reserve(vid, size, task, source)
        if s is None:
            return False
        self.vid_source[vid] = source
        p.send_ctrl({"m": "RESERVE", "vid": vid, "task": task, "key": s.key, "version": s.version, "size": size,
                     "seg": self.seg})
        return True

    def cancel(self, vid: int, reason: str = "revoke") -> None:
        s = self.allocator.lookup(vid)
        if s is not None:
            self.allocator.cancel(s, reason)        # key invalid + version bump: later segments fail validation here
        src = self.vid_source.get(vid)
        p = self.protos.get(src) if src is not None else None
        if p is not None:
            p.send_ctrl({"m": "CANCEL", "vid": vid, "reason": reason})
        ps = self.vid_stream.get(vid)
        if ps is not None:
            proto, sid = ps
            try:
                proto._quic.stop_stream(sid, 1)
                proto.transmit()
            except Exception:
                pass

    def stats(self) -> dict:
        d = super().stats()
        d["frame_rejected"] = self.n_frame_rejected
        return d

    # ------------------------------------------------------------------ receive path
    def on_data(self, p: _ServerProto, sid: int, data: bytes, end: bool):
        self.n_data_events += 1
        st = p.streams.get(sid)
        if st is None:
            st = _PacedInStream()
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
        buf = st.buf + data if st.buf else data
        st.buf = b""
        pos = 0
        n_buf = len(buf)
        while pos < n_buf:
            if st.frame_left == 0:
                if n_buf - pos < PFRAME_HDR.size:
                    st.buf = buf[pos:]
                    break
                st.key, st.fver, st.gid, st.foff, st.frame_left = PFRAME_HDR.unpack_from(buf, pos)
                st.fpos = 0
                pos += PFRAME_HDR.size
                continue
            n = min(st.frame_left, n_buf - pos)
            chunk = buf[pos:pos + n]
            off = st.foff + st.fpos
            pos += n
            st.fpos += n
            st.frame_left -= n
            # T1's per-segment check: key, version, bounds against the reserved slot (a cancelled
            # write has key 0 / a new version, so its late segments are rejected here and dropped)
            s, why = self.allocator.validate(st.key, st.fver, st.vid, off, n)
            if s is None:
                if why != "late":
                    self.n_frame_rejected += 1
                    if st.slot is not None and self.allocator.lookup(st.vid) is st.slot:
                        try:
                            p._quic.stop_stream(sid, 2)
                            p.transmit()
                        except Exception:
                            pass
                        st.dead = True
                        return
                continue
            complete = self.allocator.place(s, off, chunk)
            self.tracker.on_bytes(s.source, st.vid, n, st.gid)
            if complete:
                self.allocator.commit(s)
        if end:
            st.dead = True
            self.vid_stream.pop(st.vid, None)
