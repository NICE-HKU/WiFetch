"""Clocks and Windows timer resolution.

All host-side timestamps are `perf_counter()` seconds relative to a run start; cross-process
alignment (host <-> link emulator) uses `time.time()` once, at START.
"""
from __future__ import annotations

import sys
import time

now = time.perf_counter
wall = time.time


def raise_timer_resolution() -> None:
    """Windows: 1 ms scheduler tick (asyncio.sleep / time.sleep granularity drops from ~15 ms to ~1 ms)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass


def start_loop_ticker(loop=None, period: float = 0.001, gate=None):
    """Wake the asyncio loop every `period` s from a helper thread. On this Windows host the Proactor loop's wait
    fell back to the 15.6 ms system tick inside processes with active sockets (an asyncio.sleep(0.001) took 10-16 ms
    although timeBeginPeriod(1) was set), which quantised the link emulator's token bucket and forwarding delay, the
    sources' pacing and the host's slots. time.sleep uses a high-resolution waitable timer (Python >= 3.11), so a
    thread that sleeps 1 ms and posts a no-op restores ~1 ms timer granularity. Returns a stop() callable.
    `gate` (threading.Event, optional): tick only while it is set; the live host sets it only while its loop waits
    for the next slot, so the ticker never contends for the interpreter lock during a scheduler epoch (an ungated
    1 kHz ticker made the epochs ~20 % slower)."""
    import asyncio
    import threading
    loop = loop or asyncio.get_event_loop()
    running = [True]

    def _noop():
        pass

    def _tick():
        while running[0]:
            if gate is not None:
                gate.wait(0.5)
            time.sleep(period)
            try:
                loop.call_soon_threadsafe(_noop)
            except RuntimeError:          # loop closed
                return
    threading.Thread(target=_tick, name="loop-ticker", daemon=True).start()

    def stop():
        running[0] = False
    return stop


def udp_socket(bind=None, rcvbuf: int = 4 << 20):
    """UDP socket with a large receive buffer and, on Windows, ICMP port-unreachable resets disabled
    (otherwise one datagram to a closed port kills the asyncio datagram transport)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, rcvbuf)
    if sys.platform == "win32":
        try:
            s.ioctl(socket.SIO_UDP_CONNRESET, False)
        except (AttributeError, OSError):
            pass
    if bind is not None:
        s.bind(bind)
    s.setblocking(False)
    return s
