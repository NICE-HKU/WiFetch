"""Memory back-ends for the slot pool: pinned host slots, device slots, asynchronous placement
copies with completion events, forced quiescence, and the GPU-side consumer.

`CudaBackend` (torch): host pool is pinned, device pool is CUDA memory, every placement is an
asynchronous H2D copy on one copy stream (in order, so one event recorded after the last placement
covers all earlier ones), the consumer runs on a per-task stream that waits for the commit event,
emulates g seconds of GPU work and reads the slot (byte sum, compared with the sender's).
Forced quiescence = synchronizing the copy stream.

`HostBackend` (no GPU): the "device" is a second host array and the copy engine is a worker thread
that applies copies in order after an optional delay, which makes outstanding placements and stalls
deterministic for the fault-injection tests. The semantics (events, quiescence, consumer) are the same.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Dict, Optional

import numpy as np


class HostEvent:
    __slots__ = ("_ev", "result")

    def __init__(self):
        self._ev = threading.Event()
        self.result = None

    def query(self) -> bool:
        return self._ev.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._ev.wait(timeout)

    def set(self):
        self._ev.set()


def wait_event(ev, timeout: Optional[float], poll: float = 0.0002) -> bool:
    """Wait for a backend event (CUDA or host) with a timeout; True if it fired."""
    if ev is None:
        return True
    if isinstance(ev, HostEvent):
        return ev.wait(timeout)
    # CUDA event (torch.cuda.Event.wait() means "make a stream wait", so never call it here)
    if timeout is None:
        ev.synchronize()
        return True
    deadline = time.perf_counter() + timeout
    while not ev.query():
        if time.perf_counter() >= deadline:
            return False
        time.sleep(poll)
    return True


class Backend:
    """Interface. `host` is a (n_slots, slot_bytes) uint8 array the receive path writes into."""
    name = "base"

    def __init__(self, n_slots: int, slot_bytes: int):
        self.n_slots = n_slots
        self.slot_bytes = slot_bytes
        self.host: np.ndarray

    def place(self, slot: int, offset: int, data) -> object:
        """Host memcpy of `data` at [offset, offset+len) and an asynchronous copy of that range to the
        device slot; returns the event recorded after the copy."""
        raise NotImplementedError

    def record(self, slot: int) -> object:
        """Event that fires once every placement issued so far has landed (visibility step)."""
        raise NotImplementedError

    def force_quiescence(self, timeout: float) -> bool:
        """Synchronize the copy engine; True if quiescence was confirmed within `timeout`."""
        raise NotImplementedError

    def consume(self, slot: int, nbytes: int, hold: float, after, key: int) -> object:
        """GPU-side consumer: wait for `after` (commit event), hold the GPU for `hold` seconds, read the
        slot. Returns an event whose `.result` (set when it fires) is the byte sum read."""
        raise NotImplementedError

    def readback(self, slot: int, nbytes: int) -> bytes:
        raise NotImplementedError

    def stall_copies(self, seconds: float) -> None:
        """Test hook: occupy the copy engine for `seconds` so later placements stay outstanding."""
        raise NotImplementedError

    def close(self):
        pass


def _delay(seconds: float) -> None:
    """Accurate delay: sleep for the bulk, spin for the last 2 ms (Windows sleeps are ~1 ms granular)."""
    end = time.perf_counter() + seconds
    if seconds > 0.003:
        time.sleep(seconds - 0.002)
    while time.perf_counter() < end:
        pass


# ----------------------------------------------------------------------------- host-only backend
class HostBackend(Backend):
    name = "host"

    def __init__(self, n_slots: int, slot_bytes: int, copy_delay: float = 0.0):
        super().__init__(n_slots, slot_bytes)
        self.host = np.zeros((n_slots, slot_bytes), dtype=np.uint8)
        self.dev = np.zeros((n_slots, slot_bytes), dtype=np.uint8)
        self.copy_delay = copy_delay
        self._q: "queue.SimpleQueue" = queue.SimpleQueue()
        self._copy_thread = threading.Thread(target=self._copy_loop, name="host-copy-engine", daemon=True)
        self._copy_thread.start()
        self._consumers: Dict[int, "queue.SimpleQueue"] = {}
        self._consumer_threads: Dict[int, threading.Thread] = {}
        self._lock = threading.Lock()

    def _copy_loop(self):
        while True:
            job = self._q.get()
            if job is None:
                return
            kind = job[0]
            if kind == "copy":
                _, slot, off, n, ev = job
                if self.copy_delay > 0:
                    _delay(self.copy_delay)
                self.dev[slot, off:off + n] = self.host[slot, off:off + n]
                ev.set()
            elif kind == "mark":
                job[1].set()
            elif kind == "stall":
                _delay(job[1])

    def place(self, slot, offset, data):
        n = len(data)
        self.host[slot, offset:offset + n] = np.frombuffer(data, dtype=np.uint8)
        ev = HostEvent()
        self._q.put(("copy", slot, offset, n, ev))
        return ev

    def record(self, slot):
        ev = HostEvent()
        self._q.put(("mark", ev))
        return ev

    def force_quiescence(self, timeout):
        ev = HostEvent()
        self._q.put(("mark", ev))
        return ev.wait(timeout)

    def stall_copies(self, seconds):
        self._q.put(("stall", seconds))

    def _consumer_loop(self, q):
        while True:
            job = q.get()
            if job is None:
                return
            slot, n, hold, after, ev = job
            wait_event(after, None)
            if hold > 0:
                time.sleep(hold)
            ev.result = int(self.dev[slot, :n].sum(dtype=np.int64))
            ev.set()

    def consume(self, slot, nbytes, hold, after, key):
        with self._lock:
            q = self._consumers.get(key)
            if q is None:
                q = queue.SimpleQueue()
                self._consumers[key] = q
                th = threading.Thread(target=self._consumer_loop, args=(q,), name=f"consumer-{key}", daemon=True)
                th.start()
                self._consumer_threads[key] = th
        ev = HostEvent()
        q.put((slot, nbytes, hold, after, ev))
        return ev

    def readback(self, slot, nbytes):
        self.force_quiescence(None)
        return self.dev[slot, :nbytes].tobytes()

    def close(self):
        self._q.put(None)
        for q in self._consumers.values():
            q.put(None)


# ----------------------------------------------------------------------------- CUDA backend
class CudaBackend(Backend):
    name = "cuda"

    def __init__(self, n_slots: int, slot_bytes: int, n_consumer_streams: int = 8, device: str = "cuda"):
        super().__init__(n_slots, slot_bytes)
        import torch
        self.torch = torch
        assert torch.cuda.is_available(), "CudaBackend needs a CUDA device"
        self.device = torch.device(device)
        self.host_t = torch.empty((n_slots, slot_bytes), dtype=torch.uint8, pin_memory=True)
        self.host = self.host_t.numpy()
        self.dev = torch.zeros((n_slots, slot_bytes), dtype=torch.uint8, device=self.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.consumer_streams = [torch.cuda.Stream(device=self.device) for _ in range(n_consumer_streams)]
        self._stream_of: Dict[int, int] = {}
        self._results: Dict[int, object] = {}
        self._lock = threading.Lock()
        self._warmup()
        self.cycles_per_second = self._calibrate_sleep()
        torch.cuda.synchronize()

    def _warmup(self):
        """Load every kernel the receive / consume paths use once: CUDA loads modules lazily and the
        load synchronizes with work in flight (a 300 ms stall on the first consumer op otherwise)."""
        torch = self.torch
        with torch.cuda.stream(self.copy_stream):
            self.dev[0, :16].copy_(self.host_t[0, :16], non_blocking=True)
            torch.cuda.Event().record(self.copy_stream)
        for s in self.consumer_streams:
            with torch.cuda.stream(s):
                torch.cuda._sleep(1000)
                self.dev[0, :self.slot_bytes].sum(dtype=torch.int64)
                torch.cuda.Event().record(s)
        torch.cuda.synchronize()

    def _calibrate_sleep(self) -> float:
        torch = self.torch
        torch.cuda.synchronize()
        best = 0.0
        for cycles in (20_000_000, 50_000_000):
            t0 = time.perf_counter()
            torch.cuda._sleep(cycles)
            torch.cuda.synchronize()
            best = max(best, cycles / max(time.perf_counter() - t0, 1e-6))
        return best

    def place(self, slot, offset, data):
        torch = self.torch
        n = len(data)
        self.host[slot, offset:offset + n] = np.frombuffer(data, dtype=np.uint8)
        with torch.cuda.stream(self.copy_stream):
            self.dev[slot, offset:offset + n].copy_(self.host_t[slot, offset:offset + n], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        return ev

    def record(self, slot):
        ev = self.torch.cuda.Event()
        ev.record(self.copy_stream)
        return ev

    def force_quiescence(self, timeout):
        done = threading.Event()

        def sync():
            self.copy_stream.synchronize()
            done.set()

        th = threading.Thread(target=sync, daemon=True)
        th.start()
        return done.wait(timeout)

    def stall_copies(self, seconds):
        with self.torch.cuda.stream(self.copy_stream):
            self.torch.cuda._sleep(int(seconds * self.cycles_per_second))

    def consume(self, slot, nbytes, hold, after, key):
        torch = self.torch
        with self._lock:
            idx = self._stream_of.get(key)
            if idx is None:
                idx = len(self._stream_of) % len(self.consumer_streams)
                self._stream_of[key] = idx
        s = self.consumer_streams[idx]
        with torch.cuda.stream(s):
            if after is not None:
                s.wait_event(after)
            if hold > 0:
                torch.cuda._sleep(int(hold * self.cycles_per_second))
            res = self.dev[slot, :nbytes].sum(dtype=torch.int64)
            ev = torch.cuda.Event()
            ev.record(s)
        ev.result = None
        ev._wr_res = res          # read once the event has fired
        return ev

    @staticmethod
    def consume_result(ev) -> int:
        if ev.result is None and hasattr(ev, "_wr_res"):
            ev.result = int(ev._wr_res.item())
        return ev.result

    def readback(self, slot, nbytes):
        self.torch.cuda.synchronize()
        return self.dev[slot, :nbytes].cpu().numpy().tobytes()


def consume_result(ev) -> int:
    """Byte sum read by the consumer, once its event has fired (both back-ends)."""
    if hasattr(ev, "_wr_res"):
        return CudaBackend.consume_result(ev)
    return ev.result


def make_backend(kind: str, n_slots: int, slot_bytes: int, **kw) -> Backend:
    if kind == "cuda":
        return CudaBackend(n_slots, slot_bytes, **kw)
    if kind == "host":
        return HostBackend(n_slots, slot_bytes, **kw)
    if kind == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                return CudaBackend(n_slots, slot_bytes, **{k: v for k, v in kw.items() if k != "copy_delay"})
        except Exception:
            pass
        return HostBackend(n_slots, slot_bytes, **kw)
    raise ValueError(kind)
