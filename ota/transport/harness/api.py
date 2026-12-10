"""Interface between the real-time scheduler harness and a host-side transport.

Both transports (T1, QUIC) implement `HostTransport`; the harness only ever calls these methods and
reads the transport's `allocator`, so the grant / reserve / cancel sequence it issues is identical.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol

from ..common.slots import SlotAllocator, SlotEvent


@dataclass
class Grant:
    gid: int
    vid: int
    source: int
    nbytes: int
    start_rel: float        # window start, seconds after the grant is sent
    end_rel: float          # window end
    slot: int = 0           # harness slot index
    t_sent: float = 0.0     # filled by the transport (host clock)


@dataclass
class GrantRecord:
    """Host-side bookkeeping of one grant for the control-lag / airtime-deviation metrics.
    bytes_total: bytes sent under this grant (tagged with its gid) that arrived;
    bytes_in_window: of those, the ones that arrived within one window length of the first byte
    (pacing fidelity, independent of the propagation delay)."""
    g: Grant
    t_first_byte: Optional[float] = None
    t_last_byte: Optional[float] = None
    bytes_in_window: int = 0
    bytes_total: int = 0
    unique_bytes: int = 0
    authorized_unique_bytes: int = 0
    progress_bins: set = field(default_factory=set)
    cold: bool = False          # nothing of the source's previous grant was still in flight when sent


@dataclass
class TransportEvent:
    kind: str               # COMMIT, CONSUMED, RECLAIMED, QUARANTINED, INTEGRITY_FAIL, ARRIVAL, DESC_ACK, CANCEL_ACK, SOURCE_UP
    vid: int
    t: float
    info: dict = field(default_factory=dict)

    @classmethod
    def from_slot(cls, e: SlotEvent) -> "TransportEvent":
        info = dict(e.info)
        info["slot"] = e.slot
        return cls(e.kind, e.vid, e.t, info)


class HostTransport(Protocol):
    name: str
    allocator: SlotAllocator

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def sources_ready(self) -> set: ...
    def reserve(self, vid: int, task: int, source: int, size: int, hold: float = 0.0) -> bool: ...
    def grant(self, grants: List[Grant]) -> None: ...
    def cancel(self, vid: int, reason: str = "revoke") -> None: ...
    def consume(self, vid: int, hold: float, key: int) -> None: ...
    def poll_events(self) -> List[TransportEvent]: ...
    def grant_records(self) -> List[GrantRecord]: ...
    def bytes_received(self) -> int: ...
    def stats(self) -> dict: ...


class ArrivalTracker:
    """Shared host-side logic: attribute arriving bytes to the latest grant of the source and record
    per-view arrival progress. Used by both transports so the metrics are computed identically."""

    def __init__(self, clock):
        self.clock = clock
        self.records: List[GrantRecord] = []
        self.by_gid: Dict[int, GrantRecord] = {}
        self._last_of: Dict[int, GrantRecord] = {}
        self.view_bytes: Dict[int, int] = {}
        self.total = 0
        self.untagged = 0
        self.rx_cpu = 0.0           # thread CPU seconds spent in the receive path (filled by the transport)
        self.rx_elapsed = 0.0

    def on_grant(self, g: Grant):
        rec = GrantRecord(g)
        prev = self._last_of.get(g.source)
        rec.cold = prev is None or (prev.t_last_byte is not None and prev.bytes_total >= prev.g.nbytes) or \
            (prev.t_first_byte is None and g.t_sent - prev.g.t_sent > 0.5)
        self._last_of[g.source] = rec
        self.records.append(rec)
        self.by_gid[g.gid] = rec
        if len(self.by_gid) > 20000:
            for k in list(self.by_gid)[:5000]:
                self.by_gid.pop(k, None)

    def on_bytes(self, source: int, vid: int, n: int, gid: int = 0, t: Optional[float] = None, unique: Optional[int] = None):
        t = self.clock() if t is None else t
        self.total += n
        self.view_bytes[vid] = self.view_bytes.get(vid, 0) + n
        rec = self.by_gid.get(gid) if gid else None
        if rec is None:
            self.untagged += n
            return
        if rec.t_first_byte is None:
            rec.t_first_byte = t
        rec.t_last_byte = t
        rec.bytes_total += n
        rec.unique_bytes += n if unique is None else unique
        if (n if unique is None else unique) > 0:
            rec.progress_bins.add(int(t * 100))
        if rec.g.t_sent + rec.g.start_rel <= t <= rec.g.t_sent + rec.g.end_rel:
            rec.authorized_unique_bytes += n if unique is None else unique
        if t <= rec.t_first_byte + (rec.g.end_rel - rec.g.start_rel) + 1e-9:
            rec.bytes_in_window += n
