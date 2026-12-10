"""T1 wire format and the small reliable control layer shared by host and clients.

Datagram types (all big-endian):
  DATA  magic(2) type(1) flags(1) key(8) version(4) vid(4) gid(4) offset(4) length(2) crc32(4) | payload
        crc32 over the header with the crc field zeroed plus the payload (per-segment integrity);
        gid = the grant under which the segment was sent (host-side control-lag attribution only).
  CTRL  magic(2) type(1) flags(1) seq(4) | JSON   flags & 1: needs ACK
  ACK   magic(2) type(1) flags(1) seq(4)

Control messages are JSON dicts with an "m" field (HELLO, RESERVE, DESC_ACK, GRANT, CANCEL,
CANCEL_ACK, COMMIT, START). GRANTs are time-critical and unacknowledged (like trigger frames);
everything else is retransmitted until acknowledged.
"""
from __future__ import annotations

import asyncio
import json
import struct
import time
import zlib
from collections import deque
from typing import Callable, Dict, Optional, Tuple

MAGIC = 0x5752                      # 'WR'
T_DATA, T_CTRL, T_ACK = 1, 2, 3
SEG_HDR = struct.Struct("!HBBQIIIIHI")  # 34 bytes
CTRL_HDR = struct.Struct("!HBBI")       # 8 bytes
SEG_PAYLOAD = 1200                      # <= QUIC's 1200-byte datagram payload, no IP fragmentation

Addr = Tuple[str, int]


def pack_segment(key: int, version: int, vid: int, offset: int, payload: bytes, gid: int = 0) -> bytes:
    hdr0 = SEG_HDR.pack(MAGIC, T_DATA, 0, key, version, vid, gid, offset, len(payload), 0)
    crc = zlib.crc32(payload, zlib.crc32(hdr0))
    return SEG_HDR.pack(MAGIC, T_DATA, 0, key, version, vid, gid, offset, len(payload), crc) + payload


def unpack_segment(d: bytes):
    """-> (key, version, vid, offset, payload, gid) or None when the header is bad, "crc" on a CRC error."""
    if len(d) < SEG_HDR.size:
        return None
    magic, typ, flags, key, version, vid, gid, offset, length, crc = SEG_HDR.unpack_from(d)
    if magic != MAGIC or typ != T_DATA or len(d) != SEG_HDR.size + length:
        return None
    payload = d[SEG_HDR.size:]
    hdr0 = SEG_HDR.pack(MAGIC, T_DATA, flags, key, version, vid, gid, offset, length, 0)
    if zlib.crc32(payload, zlib.crc32(hdr0)) != crc:
        return "crc"
    return key, version, vid, offset, payload, gid


def datagram_type(d: bytes) -> int:
    if len(d) < 4 or d[0] != 0x57 or d[1] != 0x52:
        return 0
    return d[2]


class ReliableControl:
    """Per-peer sequence numbers, ACKs, retransmission and duplicate suppression for CTRL messages.
    `send_raw(data, addr)` is the underlying datagram send."""

    def __init__(self, send_raw: Callable[[bytes, Addr], None], rto: float = 0.05, max_tries: int = 40,
                 on_give_up: Optional[Callable[[Addr, dict], None]] = None):
        self.send_raw = send_raw
        self.rto = rto
        self.max_tries = max_tries
        self.on_give_up = on_give_up
        self._next: Dict[Addr, int] = {}
        self._pending: Dict[Tuple[Addr, int], list] = {}      # (addr, seq) -> [data, t_next, tries, msg]
        self._seen: Dict[Addr, deque] = {}
        self._task: Optional[asyncio.Task] = None
        self.n_retx = 0

    def start(self):
        if self._task is None:
            self._task = asyncio.get_event_loop().create_task(self._retx_loop())

    def stop(self):
        if self._task is not None:
            self._task.cancel()
            self._task = None

    def send(self, addr: Addr, msg: dict, reliable: bool = True) -> None:
        seq = self._next.get(addr, 1)
        self._next[addr] = (seq + 1) & 0xFFFFFFFF
        data = CTRL_HDR.pack(MAGIC, T_CTRL, 1 if reliable else 0, seq) + json.dumps(msg, separators=(",", ":")).encode()
        self.send_raw(data, addr)
        if reliable:
            self._pending[(addr, seq)] = [data, time.monotonic() + self.rto, 1, msg]

    def on_datagram(self, data: bytes, addr: Addr) -> Optional[dict]:
        """Feed a CTRL or ACK datagram. Returns the decoded message for a new CTRL, else None."""
        typ = data[2]
        magic, _, flags, seq = CTRL_HDR.unpack_from(data)
        if typ == T_ACK:
            self._pending.pop((addr, seq), None)
            return None
        if flags & 1:
            self.send_raw(CTRL_HDR.pack(MAGIC, T_ACK, 0, seq), addr)
            seen = self._seen.setdefault(addr, deque(maxlen=1024))
            if seq in seen:
                return None
            seen.append(seq)
        try:
            return json.loads(data[CTRL_HDR.size:].decode())
        except ValueError:
            return None

    async def _retx_loop(self):
        while True:
            await asyncio.sleep(self.rto / 2)
            t = time.monotonic()
            for key, rec in list(self._pending.items()):
                if rec[1] <= t:
                    if rec[2] >= self.max_tries:
                        self._pending.pop(key, None)
                        if self.on_give_up:
                            self.on_give_up(key[0], rec[3])
                        continue
                    self.send_raw(rec[0], key[0])
                    rec[1] = t + self.rto * min(8, rec[2])
                    rec[2] += 1
                    self.n_retx += 1


def view_bytes(vid: int, size: int) -> bytes:
    """Deterministic pseudo-random payload of a view (sender and tests regenerate it from vid)."""
    import numpy as np
    return np.random.default_rng(vid + 1).integers(0, 256, size, dtype=np.uint8).tobytes()


def view_checks(data: bytes):
    """(crc32, byte sum) of a payload, the two integrity values the sender reports."""
    import numpy as np
    return zlib.crc32(data) & 0xFFFFFFFF, int(np.frombuffer(data, dtype=np.uint8).sum(dtype=np.int64))
