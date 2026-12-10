"""Grant-paced QUIC source (client) for the `quic_paced` variant.

    python -m transport.quic_baseline.paced_client --sources 0-11 --host 127.0.0.1:31100 --port-base 32000

One QUIC connection per source, a control stream and one unidirectional stream per view as in the
standard baseline; but a PULL is turned into segments and paced with T1's rule (`plan_segments`,
`pace_segments`: whole 1200-byte segments within the granted byte budget, credit carried between
grants, bursts spread over the grant window), every segment carries the descriptor header (key,
version, gid, offset, length), the congestion window is fixed and the stack pacer disabled
(`fixed_cc.py`). CANCEL resets the stream (RESET_STREAM) and stops the sender.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from typing import Dict, Optional

from aioquic.asyncio.protocol import QuicConnectionProtocol
from aioquic.quic.events import StreamDataReceived

from ..common import proto
from ..common.timing import raise_timer_resolution
from ..t1.client import _SendState, load_payload, pace_segments, parse_sources, plan_segments, read_manifest
from .client import quic_connect, run_clients
from .fixed_cc import configure_fixed, disable_stack_pacing
from .host import DATA_HDR
from .paced_host import PFRAME_HDR, SEG_PAYLOAD


PAYLOADS: Dict[int, str] = {}        # vid -> payload file (--manifest; live-VLM runs), else synthetic bytes


class _PSend(_SendState):
    __slots__ = ("sid", "done")

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sid: Optional[int] = None
        self.done = False


class PacedQuicClient(QuicConnectionProtocol):
    def __init__(self, *args, source: int, burst_gap: float = 0.002, **kwargs):
        super().__init__(*args, **kwargs)
        disable_stack_pacing(self._quic)
        self.source = source
        self.burst_gap = burst_gap
        self.ctrl_sid: Optional[int] = None
        self._buf = b""
        self.views: Dict[int, _PSend] = {}
        self.n_pulls = 0
        self.n_sent = 0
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
                st = _PSend(vid, int(msg["key"]), version, size, load_payload(PAYLOADS, vid, size),
                            int(msg.get("seg", SEG_PAYLOAD)))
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
        # QUIC's own loss recovery retransmits: no host-reported missing ranges
        st.queue.extend(plan_segments(st, int(msg["bytes"]), [], int(msg.get("gid", 0))))
        st.win_start = now + float(msg["start"])
        st.win_end = now + float(msg["end"])
        if st.queue and (st.task is None or st.task.done()):
            st.task = loop.create_task(self._sender(st))

    async def _sender(self, st: _PSend):
        if st.sid is None:
            st.sid = self._quic.get_next_available_stream_id(is_unidirectional=True)
            self._quic.send_stream_data(st.sid, DATA_HDR.pack(st.vid, st.version))

        def emit(batch):
            for off, ln, gid in batch:
                last = off + ln >= st.size
                self._quic.send_stream_data(st.sid, PFRAME_HDR.pack(st.key, st.version, gid, off, ln) + st.data[off:off + ln],
                                            end_stream=last)
                self.n_sent += 1
                self.bytes_sent += ln
                if last:
                    st.done = True
            self.transmit()          # fixed window, no stack pacer: the burst leaves now

        await pace_segments(st, self.burst_gap, emit)


async def paced_connect(host: str, port: int, source: int, local_port: int = 0) -> PacedQuicClient:
    return await quic_connect(host, port, source, local_port, protocol_cls=PacedQuicClient, configure=configure_fixed)


def main(argv=None):
    ap = argparse.ArgumentParser(description="grant-paced QUIC client (one or more sources)")
    ap.add_argument("--sources", default="0")
    ap.add_argument("--host", default="127.0.0.1:31100")
    ap.add_argument("--port-base", type=int, default=32000)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--manifest", default=None, help="JSON {vid: payload file} (live-VLM runs: the 448 px JPEGs)")
    a = ap.parse_args(argv)
    PAYLOADS.update(read_manifest(a.manifest))
    raise_timer_resolution()
    h, p = a.host.rsplit(":", 1)
    asyncio.run(run_clients(parse_sources(a.sources), h, int(p), a.port_base, a.duration, connect=paced_connect))


if __name__ == "__main__":
    main()
