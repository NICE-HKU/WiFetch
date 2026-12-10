"""QUIC source (client) for the WiFetch-over-QUIC baseline.

    python -m transport.quic_baseline.client --sources 0-11 --host 127.0.0.1:31100 --port-base 32000

One QUIC connection per source (local UDP port = port_base + source so the link emulator can map
it), a control stream (JSON lines) and one unidirectional stream per view. A PULL writes the granted
bytes into the view's stream, paced over the pull window in chunks; CANCEL resets the stream.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import ssl
import struct
from typing import Dict, List, Optional

from aioquic.asyncio.protocol import QuicConnectionProtocol
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.connection import QuicConnection
from aioquic.quic.events import StreamDataReceived

from ..common import proto
from ..common.timing import raise_timer_resolution, start_loop_ticker, udp_socket
from .host import ALPN, DATA_HDR, FRAME_HDR

CHUNK = 4800


class _QSend:
    __slots__ = ("vid", "version", "size", "data", "sid", "next_off", "queue", "win_start", "win_end", "task", "done")

    def __init__(self, vid, version, size, data):
        self.vid, self.version, self.size, self.data = vid, version, size, data
        self.sid: Optional[int] = None
        self.next_off = 0
        self.queue: List[tuple] = []
        self.win_start = self.win_end = 0.0
        self.task: Optional[asyncio.Task] = None
        self.done = False


class QuicClient(QuicConnectionProtocol):
    def __init__(self, *args, source: int, burst_gap: float = 0.002, **kwargs):
        super().__init__(*args, **kwargs)
        self.source = source
        self.burst_gap = burst_gap
        self.ctrl_sid: Optional[int] = None
        self._buf = b""
        self.views: Dict[int, _QSend] = {}
        self.n_pulls = 0
        self.bytes_sent = 0
        self.n_unknown = 0

    async def hello(self):
        await self.wait_connected()
        self.ctrl_sid = self._quic.get_next_available_stream_id(is_unidirectional=False)
        self._send_ctrl({"m": "HELLO", "source": self.source})

    def _send_ctrl(self, msg: dict):
        self._quic.send_stream_data(self.ctrl_sid, (json.dumps(msg, separators=(",", ":")) + "\n").encode())
        self.transmit()

    def quic_event_received(self, event):
        if isinstance(event, StreamDataReceived) and event.stream_id == self.ctrl_sid:
            self._buf += event.data
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                if line:
                    try:
                        self._on_ctrl(json.loads(line.decode()))
                    except ValueError:
                        pass

    def _on_ctrl(self, msg: dict):
        m = msg.get("m")
        if m == "RESERVE":
            vid, size, version = int(msg["vid"]), int(msg["size"]), int(msg["version"])
            st = self.views.get(vid)
            if st is None or st.version != version:
                st = _QSend(vid, version, size, proto.view_bytes(vid, size))
                self.views[vid] = st
            crc, bsum = proto.view_checks(st.data)
            self._send_ctrl({"m": "DESC_ACK", "vid": vid, "crc": crc, "sum": bsum})
        elif m == "PULL":
            self._on_pull(msg)
        elif m == "CANCEL":
            vid = int(msg["vid"])
            st = self.views.pop(vid, None)
            if st is not None:
                if st.task is not None:
                    st.task.cancel()
                if st.sid is not None and not st.done:
                    try:
                        self._quic.reset_stream(st.sid, 0)
                    except Exception:
                        pass
                    self.transmit()
            self._send_ctrl({"m": "CANCEL_ACK", "vid": vid})
        elif m == "COMMIT":
            st = self.views.pop(int(msg["vid"]), None)
            if st is not None and st.task is not None:
                st.task.cancel()

    def _on_pull(self, msg: dict):
        vid = int(msg["vid"])
        st = self.views.get(vid)
        if st is None:
            self.n_unknown += 1
            return
        self.n_pulls += 1
        loop = asyncio.get_event_loop()
        now = loop.time()
        budget = int(msg["bytes"])
        gid = int(msg.get("gid", 0))
        while budget > 0 and st.next_off < st.size:
            n = min(CHUNK, st.size - st.next_off, budget)
            st.queue.append((st.next_off, n, gid))
            st.next_off += n
            budget -= n
        st.win_start = now + float(msg["start"])
        st.win_end = now + float(msg["end"])
        if st.queue and (st.task is None or st.task.done()):
            st.task = loop.create_task(self._sender(st))

    async def _sender(self, st: _QSend):
        loop = asyncio.get_event_loop()
        if st.sid is None:
            st.sid = self._quic.get_next_available_stream_id(is_unidirectional=True)
            self._quic.send_stream_data(st.sid, DATA_HDR.pack(st.vid, st.version))
        while st.queue:
            now = loop.time()
            if now < st.win_start:
                await asyncio.sleep(st.win_start - now)
                continue
            remaining = max(st.win_end - now, 0.0)
            n = len(st.queue)
            groups = max(1, min(n, int(remaining / self.burst_gap)))
            per = math.ceil(n / groups)
            batch, st.queue = st.queue[:per], st.queue[per:]
            for off, ln, gid in batch:
                last = (off + ln >= st.size)
                self._quic.send_stream_data(st.sid, FRAME_HDR.pack(gid, ln) + st.data[off:off + ln], end_stream=last)
                self.bytes_sent += ln
                if last:
                    st.done = True
            self.transmit()
            if st.queue and groups > 1:
                await asyncio.sleep(remaining / groups)


async def quic_connect(host: str, port: int, source: int, local_port: int = 0, protocol_cls=QuicClient,
                       configure=None) -> QuicClient:
    """Connect one source. `protocol_cls` / `configure(cfg)` let the grant-paced variant reuse this
    (same socket set-up, same flow-control limits, its own congestion controller)."""
    cfg = QuicConfiguration(is_client=True, alpn_protocols=ALPN, idle_timeout=120.0, max_datagram_size=1200)
    cfg.verify_mode = ssl.CERT_NONE
    cfg.server_name = "wifetch"
    cfg.max_data = 64 << 20
    cfg.max_stream_data = 8 << 20
    if configure is not None:
        configure(cfg)
    conn = QuicConnection(configuration=cfg)
    loop = asyncio.get_event_loop()
    sock = udp_socket(("0.0.0.0", local_port))
    _, protocol = await loop.create_datagram_endpoint(lambda: protocol_cls(conn, source=source), sock=sock)
    protocol.connect((host, port))
    await protocol.hello()
    return protocol


async def run_clients(sources: List[int], host: str, port: int, port_base: int, duration: Optional[float] = None,
                      connect=quic_connect):
    start_loop_ticker()                  # 1 ms timer granularity (pacing, aioquic timers)
    clients = []
    for s in sources:
        clients.append(await connect(host, port, s, (port_base + s) if port_base else 0))
        await asyncio.sleep(0.02)
    try:
        if duration is None:
            while True:
                await asyncio.sleep(3600)
        else:
            await asyncio.sleep(duration)
    finally:
        for c in clients:
            c.close()
        await asyncio.gather(*(c.wait_closed() for c in clients), return_exceptions=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="QUIC client (one or more sources)")
    ap.add_argument("--sources", default="0")
    ap.add_argument("--host", default="127.0.0.1:31100")
    ap.add_argument("--port-base", type=int, default=32000)
    ap.add_argument("--duration", type=float, default=None)
    a = ap.parse_args(argv)
    raise_timer_resolution()
    from ..t1.client import parse_sources
    h, p = a.host.rsplit(":", 1)
    asyncio.run(run_clients(parse_sources(a.sources), h, int(p), a.port_base, a.duration))


if __name__ == "__main__":
    main()
