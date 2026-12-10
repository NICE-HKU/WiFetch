"""T1 source (client): holds the view payloads, answers RESERVE with the integrity values, sends
segments only inside grant windows (paced over the window), retransmits the ranges the host reports
missing, and stops on CANCEL.

Stand-alone:  python -m transport.t1.client --sources 0-11 --host 127.0.0.1:31100 --port-base 32000
(one process runs any number of sources; on a real client device run it with that device's source ids).
"""
from __future__ import annotations

import argparse
import asyncio
import math
import time
from typing import Dict, List, Optional

from ..common import proto
from ..common.timing import raise_timer_resolution, start_loop_ticker, udp_socket


class _SendState:
    __slots__ = ("vid", "key", "version", "size", "data", "next_off", "seg", "task", "queue", "win_start", "win_end", "credit")

    def __init__(self, vid, key, version, size, data, seg):
        self.vid, self.key, self.version, self.size, self.data, self.seg = vid, key, version, size, data, seg
        self.next_off = 0
        self.credit = 0           # byte budget carried between grants (whole-segment rounding)
        self.task: Optional[asyncio.Task] = None
        self.queue: List[tuple] = []          # (offset, length) granted but not yet sent
        self.win_start = 0.0
        self.win_end = 0.0


class T1Client(asyncio.DatagramProtocol):
    def __init__(self, source: int, host_addr, local_port: int = 0, burst_gap: float = 0.002, verbose: bool = False,
                 payloads: Optional[Dict[int, str]] = None):
        self.source = source
        self.payloads = payloads or {}        # vid -> file with the view's bytes (live-VLM runs); else synthetic bytes
        self.host_addr = host_addr
        self.local_port = local_port
        self.burst_gap = burst_gap
        self.verbose = verbose
        self._udp = None
        self.ctrl = proto.ReliableControl(self._send_raw)
        self.views: Dict[int, _SendState] = {}
        self.n_sent = 0
        self.bytes_sent = 0
        self.n_grants = 0
        self.n_unknown_grant = 0
        self._hello_task = None

    # ------------------------------------------------------------------ socket
    async def start(self):
        loop = asyncio.get_event_loop()
        sock = udp_socket(("0.0.0.0", self.local_port))
        await loop.create_datagram_endpoint(lambda: self, sock=sock)
        self.ctrl.start()
        self._hello_task = loop.create_task(self._hello_loop())

    async def stop(self):
        if self._hello_task:
            self._hello_task.cancel()
        self.ctrl.stop()
        for st in self.views.values():
            if st.task:
                st.task.cancel()
        if self._udp:
            self._udp.close()

    def connection_made(self, transport):
        self._udp = transport

    def _send_raw(self, data, addr):
        if self._udp is not None:
            self._udp.sendto(data, addr)

    def error_received(self, exc):
        pass

    async def _hello_loop(self):
        # HELLO is re-sent every second so the host (re)learns the address through the emulator/AP
        while True:
            self.ctrl.send(self.host_addr, {"m": "HELLO", "source": self.source}, reliable=False)
            await asyncio.sleep(1.0)

    # ------------------------------------------------------------------ control
    def datagram_received(self, data, addr):
        typ = proto.datagram_type(data)
        if typ in (proto.T_CTRL, proto.T_ACK):
            msg = self.ctrl.on_datagram(data, addr)
            if msg is not None:
                self._on_ctrl(msg, addr)

    def _on_ctrl(self, msg: dict, addr):
        m = msg.get("m")
        if m == "RESERVE":
            vid, size = int(msg["vid"]), int(msg["size"])
            st = self.views.get(vid)
            if st is None or st.version != msg["version"]:
                data = load_payload(self.payloads, vid, size)
                st = _SendState(vid, int(msg["key"]), int(msg["version"]), size, data, int(msg.get("seg", proto.SEG_PAYLOAD)))
                self.views[vid] = st
            crc, bsum = proto.view_checks(st.data)
            self.ctrl.send(self.host_addr, {"m": "DESC_ACK", "vid": vid, "crc": crc, "sum": bsum})
        elif m == "GRANT":
            self._on_grant(msg)
        elif m == "CANCEL":
            vid = int(msg["vid"])
            st = self.views.pop(vid, None)
            if st is not None and st.task is not None:
                st.task.cancel()
            self.ctrl.send(self.host_addr, {"m": "CANCEL_ACK", "vid": vid})
        elif m == "COMMIT":
            st = self.views.pop(int(msg["vid"]), None)
            if st is not None and st.task is not None:
                st.task.cancel()

    def _on_grant(self, msg: dict):
        vid = int(msg["vid"])
        st = self.views.get(vid)
        if st is None:
            self.n_unknown_grant += 1
            return
        self.n_grants += 1
        loop = asyncio.get_event_loop()
        now = loop.time()
        st.queue.extend(self._plan(st, int(msg["bytes"]), msg.get("missing") or [], int(msg.get("gid", 0))))
        st.win_start = now + float(msg["start"])
        st.win_end = now + float(msg["end"])
        if st.queue and (st.task is None or st.task.done()):
            st.task = loop.create_task(self._sender(st))

    # ------------------------------------------------------------------ data
    def _plan(self, st: _SendState, nbytes: int, missing: List[List[int]], gid: int = 0) -> List[tuple]:
        return plan_segments(st, nbytes, missing, gid)

    async def _sender(self, st: _SendState):
        """Send queued segments paced over the current grant window; segments left over from a
        window are sent at the start of the next one (or at once when no window is open)."""
        def emit(batch):
            for off, ln, gid in batch:
                self._send_raw(proto.pack_segment(st.key, st.version, st.vid, off, st.data[off:off + ln], gid), self.host_addr)
                self.n_sent += 1
                self.bytes_sent += ln
        await pace_segments(st, self.burst_gap, emit)


def load_payload(payloads: Dict[int, str], vid: int, size: int) -> bytes:
    """The view's bytes: the manifest's file (the 448 px JPEG of a live-VLM run) or the synthetic pattern."""
    path = payloads.get(vid)
    if isinstance(path, bytes):
        if len(path) != size:
            raise ValueError(f"payload size differs for view {vid}")
        return path
    if path is None:
        if payloads:
            raise KeyError(f"live payload missing for view {vid}")
        return proto.view_bytes(vid, size)
    with open(path, "rb") as f:
        data = f.read()
    assert len(data) == size, (vid, path, len(data), size)
    return data


def read_manifest(path: Optional[str]) -> Dict[int, str]:
    if not path:
        return {}
    import json
    with open(path, encoding="utf-8") as f:
        from pathlib import Path
        return {int(k): Path(v).read_bytes() for k, v in json.load(f).items()}


def plan_segments(st: _SendState, nbytes: int, missing: List[List[int]], gid: int = 0) -> List[tuple]:
    """T1's grant-to-segments rule, shared with the grant-paced QUIC client so that both sources
    turn a grant into exactly the same segment list: segments (offset, length, gid) to send for this
    grant -- reported gaps (below what was already sent) first, then new bytes, within the granted
    byte budget, whole segments only."""
    segs = []
    # whole segments only: the rounding remainder is carried to the next grant so that the bytes
    # sent track the bytes granted over time instead of exceeding them by up to a segment per grant
    budget = nbytes + st.credit
    queued = {o for o, _, _ in st.queue}
    for off, ln in missing:
        o = off
        while o < off + ln and o < st.next_off and budget > 0:
            n = min(st.seg, off + ln - o, st.size - o)
            if o not in queued:
                segs.append((o, n, gid))
                budget -= n
            o += n
    while budget > 0 and st.next_off < st.size:
        n = min(st.seg, st.size - st.next_off)
        if n > budget and segs:          # keep the remainder for the next grant
            break
        segs.append((st.next_off, n, gid))
        st.next_off += n
        budget -= n
    st.credit = max(min(budget, st.seg), -st.seg) if st.next_off < st.size else 0
    return segs


async def pace_segments(st: _SendState, burst_gap: float, emit) -> None:
    """T1's pacing rule, shared with the grant-paced QUIC client: wait for the window to open, then
    spread the queued segments over the remaining window in bursts `burst_gap` apart (`emit(batch)`
    sends one burst); segments left over from a window go out at the start of the next one (or at
    once when no window is open)."""
    loop = asyncio.get_event_loop()
    while st.queue:
        now = loop.time()
        if now < st.win_start:
            await asyncio.sleep(st.win_start - now)
            continue
        remaining = max(st.win_end - now, 0.0)
        n = len(st.queue)
        groups = max(1, min(n, int(remaining / burst_gap)))
        per = math.ceil(n / groups)
        batch, st.queue = st.queue[:per], st.queue[per:]
        emit(batch)
        if st.queue and groups > 1:
            await asyncio.sleep(remaining / groups)


def parse_sources(spec: str) -> List[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


async def run_clients(sources: List[int], host: str, port: int, port_base: int, duration: Optional[float] = None,
                      manifest: Optional[str] = None):
    payloads = read_manifest(manifest)
    start_loop_ticker()                  # 1 ms timer granularity for the pacing inside grant windows
    clients = [T1Client(s, (host, port), local_port=(port_base + s) if port_base else 0, payloads=payloads) for s in sources]
    for c in clients:
        await c.start()
    try:
        if duration is None:
            while True:
                await asyncio.sleep(3600)
        else:
            await asyncio.sleep(duration)
    finally:
        for c in clients:
            await c.stop()


def main(argv=None):
    ap = argparse.ArgumentParser(description="T1 client (one or more sources)")
    ap.add_argument("--sources", default="0", help="e.g. 0-11 or 0,3,5")
    ap.add_argument("--host", default="127.0.0.1:31100", help="host (or link emulator) address")
    ap.add_argument("--port-base", type=int, default=32000, help="local UDP port = base + source id (0: ephemeral)")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--manifest", default=None, help="JSON {vid: payload file} (live-VLM runs: the 448 px JPEGs)")
    a = ap.parse_args(argv)
    raise_timer_resolution()
    h, p = a.host.rsplit(":", 1)
    asyncio.run(run_clients(parse_sources(a.sources), h, int(p), a.port_base, a.duration, a.manifest))


if __name__ == "__main__":
    main()
