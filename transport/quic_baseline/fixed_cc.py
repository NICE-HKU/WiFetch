"""Congestion control and pacing for the grant-paced QUIC variant.

The grant already decides *when* and *how many* bytes a source may send; on the loopback emulator the
only losses are tail drops of a 100 ms queue, which the grant pacing itself avoids. So this variant
removes the two rate controls of the QUIC stack that would otherwise re-shape the grant's timing:

  * `FixedWindowCongestionControl`: a congestion window fixed at 1 GiB that no loss, RTT sample or
    persistent-congestion signal changes (bytes-in-flight bookkeeping is kept so that loss detection
    and retransmission work exactly as in the standard baseline). Registered as "wifetch_fixed".
  * `NoPacer`: aioquic's token-bucket pacer spreads a congestion window over one RTT and, even with
    a huge window, lets one packet per event-loop iteration through; it is replaced by a pacer that
    never holds a packet back, so the only pacing left is the application's grant pacing.

On a real link one would keep loss recovery (it is kept) but would have to decide whether the grant
or a congestion controller is the authority on rate; here the grant is.
"""
from __future__ import annotations

from collections.abc import Iterable

from aioquic.quic.congestion.base import QuicCongestionControl, register_congestion_control
from aioquic.quic.connection import QuicConnection
from aioquic.quic.packet_builder import QuicSentPacket

FIXED_WINDOW = 1 << 30
CC_NAME = "wifetch_fixed"
# one T1-size segment (1200 B payload + 22 B descriptor header) per QUIC packet: 1280 - 11 (short header)
# - 16 (AEAD tag) - <= 9 (STREAM frame header) >= 1222; with the standard 1200-byte datagram a segment
# spills into two packets and the wire overhead doubles
PACED_DATAGRAM = 1280


class FixedWindowCongestionControl(QuicCongestionControl):
    def __init__(self, *, max_datagram_size: int) -> None:
        super().__init__(max_datagram_size=max_datagram_size)
        self.congestion_window = FIXED_WINDOW
        self.ssthresh = None

    def on_packet_acked(self, *, now: float, packet: QuicSentPacket) -> None:
        self.bytes_in_flight -= packet.sent_bytes

    def on_packet_sent(self, *, packet: QuicSentPacket) -> None:
        self.bytes_in_flight += packet.sent_bytes

    def on_packets_expired(self, *, packets: Iterable[QuicSentPacket]) -> None:
        for p in packets:
            self.bytes_in_flight -= p.sent_bytes

    def on_packets_lost(self, *, now: float, packets: Iterable[QuicSentPacket]) -> None:
        for p in packets:
            self.bytes_in_flight -= p.sent_bytes

    def on_persistent_congestion(self) -> None:
        pass

    def on_rtt_measurement(self, *, now: float, rtt: float) -> None:
        pass


register_congestion_control(CC_NAME, FixedWindowCongestionControl)


class NoPacer:
    """Drop-in for `aioquic.quic.recovery.QuicPacketPacer` that never delays a packet."""
    packet_time = None
    bucket_max = 0.0
    bucket_time = 0.0
    evaluation_time = 0.0

    def next_send_time(self, now: float):
        return None

    def update_after_send(self, now: float) -> None:
        pass

    def update_bucket(self, now: float) -> None:
        pass

    def update_rate(self, congestion_window: int, smoothed_rtt: float) -> None:
        pass


def disable_stack_pacing(conn: QuicConnection) -> None:
    conn._loss._pacer = NoPacer()


def configure_fixed(cfg) -> None:
    """Apply to a QuicConfiguration (client or server)."""
    cfg.congestion_control_algorithm = CC_NAME
    cfg.max_datagram_size = PACED_DATAGRAM
