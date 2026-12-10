"""Software link emulator (the loopback stand-in for `tc netem`/`tbf`, which Windows lacks).

Clients send their UDP datagrams to the relay's client-side port; the relay forwards them to the
host from one host-side socket per client, so the host sees every client at a distinct address and
its replies come back through the same socket (downlink). The client is identified by its local UDP
port: source id = port - port_base.

Uplink (client -> host), per client: token-bucket rate limit following a per-source rate schedule
(bits/s per slot of `delta` seconds from a START time, i.e. the realised channel path of the
scheduler's Markov model), a bounded FIFO queue (tail drop beyond `queue_ms` of queuing delay),
optional random loss, and a fixed one-way propagation delay. Downlink (host -> client): delay only.

    python -m transport.netem.relay --listen 31100 --host 127.0.0.1:31000 --schedule sched.json \
        --delay 0.005 --queue-ms 100 --port-base 32000

Control (UDP, port listen+1): {"m":"START","t0":<time.time()>} aligns the schedule; {"m":"STATS"} is
answered with per-source counters. Both transports (T1 and QUIC) run through the same relay.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import deque
from typing import Dict, Optional

from ..common.timing import raise_timer_resolution, start_loop_ticker, udp_socket


class _ClientLink:
    def __init__(self, relay: "Relay", client_addr, source: int):
        self.relay = relay
        self.client_addr = client_addr
        self.source = source
        self.q: deque = deque()
        self.q_bytes = 0
        self.tokens = 0.0
        self.last = time.perf_counter()
        self.host_tr = None
        self.wake = asyncio.Event()
        self.task: Optional[asyncio.Task] = None
        self.n_in = self.n_out = self.n_drop = self.n_loss = 0
        self.bytes_in = self.bytes_out = 0

    def enqueue(self, data: bytes):
        r = self.relay.rate(self.source)
        self.n_in += 1
        self.bytes_in += len(data)
        if self.relay.loss > 0 and random.random() < self.relay.loss:
            self.n_loss += 1
            return
        if r > 0 and (self.q_bytes + len(data)) * 8.0 / r > self.relay.queue_ms / 1000.0:
            self.n_drop += 1
            return
        self.q.append(data)
        self.q_bytes += len(data)
        self.wake.set()

    async def serve(self):
        loop = asyncio.get_event_loop()
        while True:
            if not self.q:
                self.wake.clear()
                await self.wake.wait()
                self.last = time.perf_counter()
                self.tokens = 0.0
                continue
            now = time.perf_counter()
            r = self.relay.rate(self.source)
            burst = max(2 * 1500, r / 8.0 * 0.005)             # 5 ms of tokens at most
            self.tokens = min(burst, self.tokens + (now - self.last) * r / 8.0)
            self.last = now
            head = self.q[0]
            if self.tokens >= len(head):
                self.q.popleft()
                self.q_bytes -= len(head)
                self.tokens -= len(head)
                self.n_out += 1
                self.bytes_out += len(head)
                if self.host_tr is not None:
                    if self.relay.delay > 0:
                        loop.call_later(self.relay.delay, self._fwd, head)
                    else:
                        self._fwd(head)
            else:
                need = (len(head) - self.tokens) * 8.0 / max(r, 1.0)
                await asyncio.sleep(max(need, 0.0005))

    def _fwd(self, data):
        try:
            self.host_tr.sendto(data, self.relay.host_addr)
        except Exception:
            pass


class _HostSide(asyncio.DatagramProtocol):
    """Per-client socket facing the host; host replies are the downlink."""

    def __init__(self, relay: "Relay", link: _ClientLink):
        self.relay, self.link = relay, link

    def connection_made(self, transport):
        self.link.host_tr = transport

    def datagram_received(self, data, addr):
        self.relay.n_down += 1
        if self.relay.delay > 0:
            asyncio.get_event_loop().call_later(self.relay.delay, self.relay.client_tr.sendto, data, self.link.client_addr)
        else:
            self.relay.client_tr.sendto(data, self.link.client_addr)

    def error_received(self, exc):
        pass


class _ClientSide(asyncio.DatagramProtocol):
    def __init__(self, relay: "Relay"):
        self.relay = relay

    def connection_made(self, transport):
        self.relay.client_tr = transport

    def datagram_received(self, data, addr):
        self.relay.on_client_datagram(data, addr)

    def error_received(self, exc):
        pass


class _Ctrl(asyncio.DatagramProtocol):
    def __init__(self, relay: "Relay"):
        self.relay = relay

    def connection_made(self, transport):
        self.tr = transport

    def datagram_received(self, data, addr):
        try:
            msg = json.loads(data.decode())
        except ValueError:
            return
        if msg.get("m") == "START":
            self.relay.t0 = float(msg["t0"])
            self.tr.sendto(b'{"m":"STARTED"}', addr)
        elif msg.get("m") == "STATS":
            self.tr.sendto(json.dumps(self.relay.stats()).encode(), addr)
        elif msg.get("m") == "QUIT":
            self.relay.quit.set()


class Relay:
    def __init__(self, listen: int, host_addr, schedule: Optional[dict], delay: float = 0.005, queue_ms: float = 100.0,
                 loss: float = 0.0, port_base: int = 32000, default_rate: float = 5e6, bind_ip: str = "127.0.0.1"):
        self.listen = listen
        self.host_addr = host_addr
        self.schedule = schedule or {}
        self.delta = float(self.schedule.get("delta", 0.025))
        self.rates = {int(k): v for k, v in self.schedule.get("rates", {}).items()}
        self.default_rate = float(self.schedule.get("default_rate", default_rate))
        self.delay = delay
        self.queue_ms = queue_ms
        self.loss = loss
        self.port_base = port_base
        self.bind_ip = bind_ip
        self.t0: Optional[float] = None
        self.links: Dict[tuple, _ClientLink] = {}
        self.client_tr = None
        self.n_down = 0
        self.quit = asyncio.Event()

    def rate(self, source: int) -> float:
        arr = self.rates.get(source)
        if not arr:
            return self.default_rate
        if self.t0 is None:
            return float(arr[0])
        i = int((time.time() - self.t0) / self.delta)
        return float(arr[min(max(i, 0), len(arr) - 1)])

    def on_client_datagram(self, data, addr):
        link = self.links.get(addr)
        if link is None:
            source = addr[1] - self.port_base
            link = _ClientLink(self, addr, source)
            self.links[addr] = link
            loop = asyncio.get_event_loop()
            link.task = loop.create_task(self._open_host_side(link))
        link.enqueue(data)

    async def _open_host_side(self, link: _ClientLink):
        loop = asyncio.get_event_loop()
        sock = udp_socket((self.bind_ip, 0))
        await loop.create_datagram_endpoint(lambda: _HostSide(self, link), sock=sock)
        await link.serve()

    async def run(self):
        loop = asyncio.get_event_loop()
        start_loop_ticker(loop)          # 1 ms timer granularity for the token bucket and the delay line
        await loop.create_datagram_endpoint(lambda: _ClientSide(self), sock=udp_socket((self.bind_ip, self.listen)))
        await loop.create_datagram_endpoint(lambda: _Ctrl(self), sock=udp_socket((self.bind_ip, self.listen + 1)))
        print(f"[relay] listening {self.bind_ip}:{self.listen} -> host {self.host_addr}, delay {self.delay*1e3:.1f} ms, "
              f"queue {self.queue_ms:.0f} ms, loss {self.loss}, {len(self.rates)} scheduled sources", flush=True)
        await self.quit.wait()

    def stats(self) -> dict:
        return {str(l.source): dict(n_in=l.n_in, n_out=l.n_out, drop=l.n_drop, loss=l.n_loss, bytes_in=l.bytes_in,
                                    bytes_out=l.bytes_out, queued=l.q_bytes) for l in self.links.values()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="software link emulator")
    ap.add_argument("--listen", type=int, default=31100)
    ap.add_argument("--host", default="127.0.0.1:31000")
    ap.add_argument("--schedule", default=None, help="JSON {delta, rates:{source:[bps per slot]}, default_rate}")
    ap.add_argument("--delay", type=float, default=0.005, help="one-way propagation delay (s)")
    ap.add_argument("--queue-ms", type=float, default=100.0)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--rate", type=float, default=5e6, help="default uplink rate (bit/s) without a schedule")
    ap.add_argument("--port-base", type=int, default=32000)
    a = ap.parse_args(argv)
    raise_timer_resolution()
    sched = None
    if a.schedule:
        with open(a.schedule) as f:
            sched = json.load(f)
    h, p = a.host.rsplit(":", 1)
    relay = Relay(a.listen, (h, int(p)), sched, a.delay, a.queue_ms, a.loss, a.port_base, a.rate)
    try:
        asyncio.run(relay.run())
    except KeyboardInterrupt:
        pass
    print("[relay] stats " + json.dumps(relay.stats()), flush=True)


if __name__ == "__main__":
    main()
