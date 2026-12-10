"""Fault injection on the real write lifecycle (paper Section 5.5, (I1)-(I5)) plus the capacity
boundary stress test. Runs on the host-only back-end (deterministic copy engine) and on CUDA.

Segments are crafted and fed straight into the T1 receive path (`T1Host.on_datagram`), so the tests
exercise exactly the production validation / placement / commit / drain code without sockets.

    e0\\.venv\\Scripts\\python.exe -m pytest transport/tests -q
"""
from __future__ import annotations

import random
import time
import zlib

import numpy as np
import pytest

from transport.common import proto
from transport.common.backend import make_backend
from transport.common.slots import (COMMITTED, CONSUMED, DRAINING, FREE, QUARANTINED, RESERVED, WRITING,
                                    DrainConfig, SlotAllocator)
from transport.t1.host import T1Host

SEG = proto.SEG_PAYLOAD


class FakeUDP:
    def __init__(self):
        self.sent = []

    def sendto(self, data, addr):
        self.sent.append((data, addr))

    def close(self):
        pass


class Rig:
    """Receiver under test: allocator + T1 host receive path, one fake source."""

    def __init__(self, kind, n_slots=2, slot_bytes=256_000, drain=None, copy_delay=0.0):
        kw = {"copy_delay": copy_delay} if kind == "host" else {}
        self.be = make_backend(kind, n_slots, slot_bytes, **kw)
        self.alloc = SlotAllocator(self.be, drain or DrainConfig(0.05, 0.05, 0.1))
        self.host = T1Host(self.alloc)
        self.host._udp = FakeUDP()
        self.addr = ("127.0.0.1", 1)
        self.host.sources[0] = self.addr
        self.events = []
        self.kind = kind

    def reserve(self, vid, size, task=0):
        assert self.host.reserve(vid, task, 0, size)
        s = self.alloc.lookup(vid)
        data = proto.view_bytes(vid, size)
        crc, bsum = proto.view_checks(data)
        self.alloc.set_expected(vid, crc, bsum)
        return s, data, s.key, s.version

    def segs(self, data, key, version, vid, offsets=None):
        n = len(data)
        offs = range(0, n, SEG) if offsets is None else offsets
        return [proto.pack_segment(key, version, vid, o, data[o:o + SEG]) for o in offs]

    def feed(self, dgrams):
        for d in dgrams:
            self.host.on_datagram(d, self.addr)

    def poll(self):
        evs = self.host.poll_events()
        self.events.extend(evs)
        return evs

    def wait(self, kind, vid, timeout=2.0):
        """First matching event not yet returned by a previous wait (events arrive in batches)."""
        t_end = time.perf_counter() + timeout
        while True:
            for e in self.events:
                if e.kind == kind and e.vid == vid and not getattr(e, "_seen", False):
                    e._seen = True
                    return e
            if time.perf_counter() >= t_end:
                return None
            self.poll()
            time.sleep(0.002)

    def kinds(self, vid):
        return [e.kind for e in self.events if e.vid == vid]

    def close(self):
        self.alloc.close()


# ----------------------------------------------------------------------------- I1
def test_i1_late_segments_after_revoke(backend_kind):
    r = Rig(backend_kind, n_slots=1)
    s, data, key, ver = r.reserve(10, 120_000)
    segs = r.segs(data, key, ver, 10)
    r.feed(segs[:50])
    assert s.state == WRITING and s.received == 50 * SEG
    t_c = time.perf_counter()
    r.host.cancel(10, "test")
    assert s.state == DRAINING
    r.feed(segs[50:])                                  # late segments after revoke: all dropped
    assert r.alloc.rejected["late"] == len(segs) - 50 and s.received == 50 * SEG
    e = r.wait("RECLAIMED", 10)
    assert e is not None and e.info["how"] == "cancel"
    assert s.state == FREE and "COMMIT" not in r.kinds(10)
    assert e.t - t_c <= r.alloc.drain.delta_g + 0.03
    assert e.info["late_segments"] == len(segs) - 50
    # the slot is reused with a new version: old-version segments are rejected, new data commits
    s2, data2, key2, ver2 = r.reserve(11, 120_000)
    assert s2.idx == s.idx and ver2 != ver and key2 != key
    r.feed(segs[50:60])
    assert r.alloc.rejected["late"] == len(segs) - 50 + 10
    r.feed(r.segs(data2, key2, ver2, 11))
    e = r.wait("COMMIT", 11)
    assert e is not None and r.be.readback(s2.idx, 120_000) == data2
    r.close()


# ----------------------------------------------------------------------------- I2
def test_i2_duplicates_and_reordering(backend_kind):
    r = Rig(backend_kind)
    s, data, key, ver = r.reserve(20, 150_000)
    segs = r.segs(data, key, ver, 20)
    rng = random.Random(3)
    stream = segs + segs[::3] + segs                   # every segment at least twice
    rng.shuffle(stream)
    r.feed(stream)
    # every repeated segment is either a duplicate (before the view completed) or rejected by state
    # (after it completed); none is placed twice and the view commits exactly once
    assert s.received == 150_000 and s.duplicates + r.alloc.rejected["state"] == len(stream) - len(segs)
    assert s.duplicates > 0
    e = r.wait("COMMIT", 20)
    assert e is not None and r.kinds(20).count("COMMIT") == 1
    assert r.be.readback(s.idx, 150_000) == data
    before = r.alloc.rejected["state"]
    r.feed(segs[:5])                                   # duplicates after commit: rejected by state
    assert r.alloc.rejected["state"] == before + 5 and s.received == 150_000
    r.close()


# ----------------------------------------------------------------------------- I3
def test_i3_stale_version_wrong_key_bounds(backend_kind):
    r = Rig(backend_kind)
    s, data, key, ver = r.reserve(30, 60_000)
    good = r.segs(data, key, ver, 30)
    stale = r.segs(data, key, ver - 1, 30)
    wrongkey = r.segs(data, key ^ 0x5A5A, ver, 30)
    r.feed(stale[:10] + wrongkey[:10])
    assert r.alloc.rejected["version"] == 10 and r.alloc.rejected["key"] == 10 and s.received == 0
    # bounds: offset beyond the view, and a payload overrunning the end
    r.feed([proto.pack_segment(key, ver, 30, 60_000, b"x" * 100), proto.pack_segment(key, ver, 30, 59_000, b"y" * 2000)])
    assert r.alloc.rejected["bounds"] == 2 and s.received == 0
    # corrupted payload: per-segment CRC
    bad = bytearray(good[0])
    bad[-1] ^= 0xFF
    r.feed([bytes(bad)])
    assert r.host.n_bad_crc == 1 and s.received == 0
    # unknown vid
    r.feed([proto.pack_segment(key, ver, 999, 0, b"z" * 10)])
    assert r.alloc.rejected["no_slot"] == 1
    r.feed(good)
    assert r.wait("COMMIT", 30) is not None and r.be.readback(s.idx, 60_000) == data
    r.close()


def test_integrity_failure_cancels_not_commits(backend_kind):
    r = Rig(backend_kind)
    s, data, key, ver = r.reserve(35, 30_000)
    r.alloc.set_expected(35, 12345, 0)                 # wrong sender checksum
    r.feed(r.segs(data, key, ver, 35))
    e = r.wait("INTEGRITY_FAIL", 35)
    assert e is not None and s.state in (DRAINING, FREE)
    e2 = r.wait("RECLAIMED", 35)
    assert e2 is not None and e2.info["reason"] == "integrity" and "COMMIT" not in r.kinds(35)
    r.close()


# ----------------------------------------------------------------------------- I4
def test_i4_revoke_during_gpu_read(backend_kind):
    r = Rig(backend_kind, n_slots=2)
    sA, dA, kA, vA = r.reserve(40, 200_000, task=7)
    sB, dB, kB, vB = r.reserve(41, 200_000, task=7)
    r.feed(r.segs(dA, kA, vA, 40))
    e = r.wait("COMMIT", 40)
    assert e is not None
    r.host.consume(40, 0.3, key=7)                    # GPU reads A for 300 ms
    r.feed(r.segs(dB, kB, vB, 41)[:40])
    time.sleep(0.05)
    t_c = time.perf_counter()
    r.host.cancel(41, "terminate")                     # task terminated while the GPU reads A
    assert sB.state == DRAINING and sA.state == COMMITTED
    eB = r.wait("RECLAIMED", 41)
    assert eB is not None and eB.t - t_c <= r.alloc.drain.delta_g + 0.03
    assert sA.state == COMMITTED                      # A still held while being read
    eA = r.wait("CONSUMED", 40)
    assert eA is not None and eA.info["sum_ok"] and eA.t - e.t >= 0.28
    assert r.wait("RECLAIMED", 40) is not None and sA.state == FREE
    # A's slot is reused only now; its data read by the GPU matched the sender's checksum
    r.close()


# ----------------------------------------------------------------------------- I5
def _stall(r: Rig, seconds: float):
    r.be.stall_copies(seconds)


def test_i5_copy_outstanding_then_immediate_reassignment(backend_kind):
    # one slot: revoke while placements are still in the copy engine, reserve the same slot at once
    drain = DrainConfig(completion_timeout=0.3, force_budget=0.05, grace=0.05)
    r = Rig(backend_kind, n_slots=1, drain=drain)
    s, data, key, ver = r.reserve(50, 200_000)
    _stall(r, 0.2)                                      # copies issued now land ~200 ms later
    r.feed(r.segs(data, key, ver, 50)[:100])
    t_c = time.perf_counter()
    r.host.cancel(50, "test")
    # immediate reassignment pressure: the only slot is DRAINING, reservations must fail until FREE
    assert not r.alloc.can_reserve(1) and r.alloc.reserve(51, 200_000) is None
    assert r.alloc.held_bytes <= r.alloc.mbar
    e = r.wait("RECLAIMED", 50)
    assert e is not None
    assert e.info["t_quiescent"] - t_c >= 0.15, "quiescence confirmed before the outstanding copies landed"
    assert not e.info["forced"] and e.t - t_c <= drain.delta_g + 0.03
    assert s.state == FREE
    s2, data2, key2, ver2 = r.reserve(51, 200_000)
    assert s2.idx == s.idx and ver2 == ver + 2
    r.feed(r.segs(data2, key2, ver2, 51))
    assert r.wait("COMMIT", 51) is not None
    assert r.be.readback(s2.idx, 200_000) == data2      # no old-version placement landed on the new data
    r.close()


def test_i5_forced_quiescence_path(backend_kind):
    drain = DrainConfig(completion_timeout=0.05, force_budget=0.5, grace=0.05)
    r = Rig(backend_kind, n_slots=1, drain=drain)
    s, data, key, ver = r.reserve(52, 100_000)
    _stall(r, 0.2)
    r.feed(r.segs(data, key, ver, 52)[:20])
    t_c = time.perf_counter()
    r.host.cancel(52, "test")
    e = r.wait("RECLAIMED", 52)
    assert e is not None and e.info["forced"], "completion timeout should have triggered forced quiescence"
    assert e.info["t_quiescent"] - t_c >= 0.15 and e.t - t_c <= drain.delta_g + 0.03
    assert r.alloc.n_forced == 1 and s.state == FREE
    r.close()


def test_i5_quarantine_when_quiescence_cannot_be_confirmed(backend_kind):
    drain = DrainConfig(completion_timeout=0.05, force_budget=0.05, grace=0.05, force_quiescence=False)
    r = Rig(backend_kind, n_slots=1, drain=drain)
    s, data, key, ver = r.reserve(53, 100_000)
    _stall(r, 0.4)
    r.feed(r.segs(data, key, ver, 53)[:20])
    r.host.cancel(53, "test")
    e = r.wait("QUARANTINED", 53)
    assert e is not None and s.state == QUARANTINED
    assert r.alloc.held_bytes == r.alloc.slot_bytes and not r.alloc.can_reserve(1)
    time.sleep(0.5)                                      # even after the copies land: never reused
    r.poll()
    assert s.state == QUARANTINED and r.alloc.reserve(54, 1000) is None
    assert "RECLAIMED" not in r.kinds(53)
    r.close()


# ----------------------------------------------------------------------------- stress
def test_stress_alternating_revoke_reserve_at_capacity(backend_kind):
    drain = DrainConfig(0.05, 0.05, 0.08)
    n_slots = 6
    r = Rig(backend_kind, n_slots=n_slots, slot_bytes=128_000, drain=drain, copy_delay=0.00005 if backend_kind == "host" else 0.0)
    rng = random.Random(11)
    live = {}                                            # vid -> (slot, data, key, ver, segs, sent)
    vid = 100
    n_commit = n_cancel = n_refused = 0
    t_end = time.perf_counter() + 6.0
    while time.perf_counter() < t_end:
        assert r.alloc.held_bytes <= r.alloc.mbar
        op = rng.random()
        if op < 0.3:
            size = rng.randint(20_000, 128_000)
            if r.alloc.can_reserve(1):
                s, data, key, ver = r.reserve(vid, size)
                live[vid] = [s, data, key, ver, r.segs(data, key, ver, vid), 0]
                vid += 1
            else:
                n_refused += 1          # capacity gate: no free slot (DRAINING ones hold their memory)
        elif op < 0.88 and live:
            v = rng.choice(list(live))
            st = live[v]
            k = rng.randint(max(1, (len(st[4]) - st[5]) // 2), max(1, len(st[4]) - st[5]))
            r.feed(st[4][st[5]:st[5] + k])
            st[5] += k
            if st[5] >= len(st[4]):
                live.pop(v)
                n_commit += 1
        elif live:
            v = rng.choice(list(live))
            st = live.pop(v)
            if rng.random() < 0.3:
                r.be.stall_copies(0.01)
            r.host.cancel(v, "stress")
            if rng.random() < 0.5:                        # late segments after the revoke
                r.feed(st[4][st[5]:st[5] + 5])
            n_cancel += 1
        for e in r.poll():
            if e.kind == "COMMIT":                        # executor: verify the data, read it, release
                s = r.alloc.slots[e.info["slot"]]
                assert r.be.readback(s.idx, s.size) == proto.view_bytes(e.vid, s.size)
                r.host.consume(e.vid, 0.002, key=1)
            elif e.kind == "CONSUMED":
                assert e.info["sum_ok"]
        time.sleep(0.001)
    for v in list(live):                                  # drain what is still open
        r.host.cancel(v, "end")
    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline and any(s.state not in (FREE, QUARANTINED) for s in r.alloc.slots):
        for e in r.poll():
            if e.kind == "COMMIT":
                r.host.consume(e.vid, 0.0, key=1)
        time.sleep(0.01)
    r.poll()
    commits = [e for e in r.events if e.kind == "COMMIT"]
    reclaims = [e for e in r.events if e.kind == "RECLAIMED" and e.info["how"] == "cancel"]
    assert n_commit > 20 and n_cancel > 20 and n_refused > 0, (n_commit, n_cancel, n_refused)
    assert len(commits) == n_commit
    assert r.alloc.n_quarantined == 0 and r.alloc.drain_violations == 0
    assert all(e.info["drain_duration"] <= drain.delta_g + 0.03 for e in reclaims)
    assert r.alloc.peak_held <= r.alloc.mbar and r.alloc.rejected["late"] > 0
    assert all(s.state == FREE for s in r.alloc.slots)
    r.close()


def test_commit_then_immediate_readback_matches_sender(backend_kind):
    r = Rig(backend_kind, n_slots=4, slot_bytes=400_000)
    for i in range(12):
        v = 200 + i
        s, data, key, ver = r.reserve(v, 50_000 + 25_000 * i)
        r.feed(r.segs(data, key, ver, v))
        e = r.wait("COMMIT", v)
        assert e is not None
        assert r.be.readback(s.idx, s.size) == data      # immediately after the commit event
        r.host.consume(v, 0.0, key=1)
        ec = r.wait("CONSUMED", v)
        assert ec is not None and ec.info["sum_ok"]
        assert r.wait("RECLAIMED", v) is not None
    r.close()
