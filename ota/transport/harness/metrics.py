"""Host-side measurement log: per-grant, per-commit, per-cancel and per-epoch rows, CPU and GPU
samplers, CSV output and a one-row summary."""
from __future__ import annotations

import csv
import json
import math
import os
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from .api import GrantRecord, TransportEvent


def _pct(xs, p):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return float(np.percentile(xs, p)) if xs else math.nan


def _mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return float(np.mean(xs)) if xs else math.nan


class GpuSampler:
    """GPU utilisation samples through NVML (idle fraction = share of samples with 0 % utilisation)."""

    def __init__(self, period: float = 0.1):
        self.period = period
        self.samples: List[int] = []
        self.mem_used: List[int] = []
        self._stop = threading.Event()
        self._th = None
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.ok = True
        except Exception:
            self._nv = None

    def start(self):
        if self.ok:
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()

    def _run(self):
        while not self._stop.wait(self.period):
            try:
                u = self._nv.nvmlDeviceGetUtilizationRates(self._h)
                self.samples.append(int(u.gpu))
                self.mem_used.append(int(self._nv.nvmlDeviceGetMemoryInfo(self._h).used))
            except Exception:
                pass

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=1.0)

    def summary(self) -> dict:
        if not self.samples:
            return dict(gpu_idle_frac=math.nan, gpu_util_mean=math.nan, gpu_samples=0)
        s = np.array(self.samples)
        return dict(gpu_idle_frac=float((s == 0).mean()), gpu_util_mean=float(s.mean()), gpu_samples=len(s))


class MetricsLog:
    def __init__(self, t0: float, clock=time.perf_counter):
        self.t0 = t0
        self.clock = clock
        self.commits: List[dict] = []
        self.consumed: List[dict] = []
        self.cancels: List[dict] = []
        self.controls: List[dict] = []
        self.epochs: List[dict] = []
        self.extra: Dict[str, object] = {}
        self._proc = None
        self._cpu0 = None
        try:
            import psutil
            self._proc = psutil.Process()
            self._cpu0 = self._proc.cpu_times()
        except Exception:
            pass
        self.gpu = GpuSampler()
        self.gpu.start()
        self._wall0 = time.perf_counter()
        self.vid_meta: Dict[int, dict] = {}

    def rel(self, t: Optional[float]) -> Optional[float]:
        return None if t is None else t - self.t0

    # ------------------------------------------------------------------ events
    def on_event(self, e: TransportEvent):
        i = e.info
        meta = self.vid_meta.get(e.vid, {})
        if e.kind in ('DESC_ACK', 'CANCEL_ACK') and i.get('t_control') is not None:
            self.controls.append(dict(vid=e.vid,kind=e.kind,t=self.rel(e.t),rtt_ms=(e.t-i['t_control'])*1000))
        if e.kind == "COMMIT":
            self.commits.append(dict(vid=e.vid, task=meta.get("task"), source=meta.get("source"), size=i.get("size"),
                                     t_reserved=self.rel(i.get("t_reserved")), t_first=self.rel(i.get("t_first")),
                                     t_last=self.rel(i.get("t_last")), t_crc_ok=self.rel(i.get("t_crc_ok")),
                                     t_visible=self.rel(e.t),
                                     vis_latency_ms=(e.t - i["t_last"]) * 1e3 if i.get("t_last") else math.nan,
                                     crc_to_visible_ms=(e.t - i["t_crc_ok"]) * 1e3 if i.get("t_crc_ok") else math.nan,
                                     transfer_ms=(i["t_last"] - i["t_first"]) * 1e3 if i.get("t_first") else math.nan,
                                     duplicates=i.get("duplicates", 0)))
        elif e.kind == "CONSUMED":
            self.consumed.append(dict(vid=e.vid, task=meta.get("task"), t_visible=self.rel(i.get("t_visible")),
                                      t_consumed=self.rel(e.t), sum_ok=bool(i.get("sum_ok")),
                                      hold=meta.get("hold")))
        elif e.kind == "RECLAIMED" and i.get("how") == "cancel":
            self.cancels.append(dict(vid=e.vid, task=meta.get("task"), source=meta.get("source"), reason=i.get("reason"),
                                     t_cancel=self.rel(i.get("t_cancel")), t_quiescent=self.rel(i.get("t_quiescent")),
                                     t_free=self.rel(e.t), drain_ms=i.get("drain_duration", math.nan) * 1e3,
                                     quiescence_ms=(i["t_quiescent"] - i["t_cancel"]) * 1e3 if i.get("t_quiescent") else math.nan,
                                     forced=bool(i.get("forced")), violation=bool(i.get("violation")),
                                     late_segments=i.get("late_segments", 0), late_bytes=i.get("late_bytes", 0),
                                     received=i.get("received"), size=i.get("size"), outcome="FREE",
                                     t_reset=self.rel(i.get("t_reset")) if i.get("t_reset") else None,
                                     t_late_last=self.rel(i.get("t_late_last")) if i.get("t_late_last") else None,
                                     late_last_ms=(i["t_late_last"] - i["t_cancel"]) * 1e3 if i.get("t_late_last") and i.get("t_cancel") else math.nan))
        elif e.kind == "QUARANTINED":
            self.cancels.append(dict(vid=e.vid, task=meta.get("task"), source=meta.get("source"), reason=i.get("reason"),
                                     t_cancel=self.rel(i.get("t_cancel")), t_quiescent=None, t_free=None, drain_ms=math.nan,
                                     quiescence_ms=math.nan, forced=bool(i.get("forced")), violation=False,
                                     late_segments=0, late_bytes=0, received=None, size=None, outcome="QUARANTINED",
                                     t_reset=None, t_late_last=None, late_last_ms=math.nan))

    def on_epoch(self, row: dict):
        self.epochs.append(row)

    # ------------------------------------------------------------------ output
    def cpu_seconds(self) -> float:
        if self._proc is None:
            return math.nan
        c = self._proc.cpu_times()
        return (c.user - self._cpu0.user) + (c.system - self._cpu0.system)

    def grant_rows(self, recs: List[GrantRecord]) -> List[dict]:
        rows = []
        for r in recs:
            g = r.g
            rows.append(dict(gid=g.gid, slot=g.slot, vid=g.vid, source=g.source, t_sent=self.rel(g.t_sent),
                             start_rel=g.start_rel, end_rel=g.end_rel, bytes_granted=g.nbytes,
                             t_first_byte=self.rel(r.t_first_byte), t_last_byte=self.rel(r.t_last_byte),
                             lag_ms=(r.t_first_byte - g.t_sent - g.start_rel) * 1e3 if r.t_first_byte else math.nan,
                             bytes_in_window=r.bytes_in_window, bytes_total=r.bytes_total, unique_bytes=r.unique_bytes,
                             authorized_unique_bytes=r.authorized_unique_bytes,
                             realized_ratio=min(r.unique_bytes,g.nbytes) / g.nbytes if g.nbytes else math.nan,
                             in_window_ratio=min(r.authorized_unique_bytes,g.nbytes) / g.nbytes if g.nbytes else math.nan,
                             spread_ms=(r.t_last_byte - r.t_first_byte) * 1e3 if r.t_last_byte else math.nan,
                             window_ms=(g.end_rel - g.start_rel) * 1e3, cold=r.cold))
        return rows

    def summary(self, transport: str, mode: str, duration: float, recs: List[GrantRecord], bytes_rx: int,
                transport_stats: dict, sched_cpu: float = 0.0, engine_metrics: Optional[dict] = None) -> dict:
        grants = self.grant_rows(recs)
        lags = [g["lag_ms"] for g in grants]
        cold = [g["lag_ms"] for g in grants if g["cold"]]
        ratios = [g["realized_ratio"] for g in grants if g["bytes_granted"] > 0]
        inwin = [g["in_window_ratio"] for g in grants if g["bytes_granted"] > 0]
        spread = [g["spread_ms"] / g["window_ms"] for g in grants if g["t_last_byte"] is not None and g["window_ms"] > 0]
        cpu = self.cpu_seconds()
        rx_cpu = transport_stats.get("rx_cpu_s", math.nan)
        gb = bytes_rx / 1e9
        dr = [c["drain_ms"] for c in self.cancels if c["outcome"] == "FREE"]
        qs = [c["quiescence_ms"] for c in self.cancels if c["outcome"] == "FREE"]
        rs = [(c["t_reset"] - c["t_cancel"]) * 1e3 for c in self.cancels if c.get("t_reset") is not None and c.get("t_cancel") is not None]
        ll = [c["late_last_ms"] for c in self.cancels if c.get("late_last_ms") is not None]
        app_cpu = transport_stats.get("app_cpu_s", math.nan)
        out = dict(transport=transport, mode=mode, duration_s=duration, bytes_rx=bytes_rx,
                   n_grants=len(grants), n_grants_with_data=sum(1 for g in grants if g["t_first_byte"] is not None),
                   lag_ms_p50=_pct(lags, 50), lag_ms_p90=_pct(lags, 90), lag_ms_p99=_pct(lags, 99), lag_ms_mean=_mean(lags),
                   n_grants_cold=sum(1 for g in grants if g["cold"]),
                   lag_cold_ms_p50=_pct(cold, 50), lag_cold_ms_p90=_pct(cold, 90), lag_cold_ms_mean=_mean(cold),
                   grants_unanswered_frac=sum(1 for g in grants if g["t_first_byte"] is None) / max(len(grants), 1),
                   realized_ratio_mean=_mean(ratios), realized_ratio_p10=_pct(ratios, 10), realized_ratio_p90=_pct(ratios, 90),
                   airtime_abs_dev_mean=_mean([abs(1 - r) for r in ratios]),
                   in_window_ratio_mean=_mean(inwin), in_window_ratio_p10=_pct(inwin, 10),
                   spread_over_window_p50=_pct(spread, 50), spread_over_window_p90=_pct(spread, 90),
                   n_commits=len(self.commits),
                   vis_ms_p50=_pct([c["vis_latency_ms"] for c in self.commits], 50),
                   vis_ms_p90=_pct([c["vis_latency_ms"] for c in self.commits], 90),
                   vis_ms_max=max([c["vis_latency_ms"] for c in self.commits], default=math.nan),
                   crc_to_vis_ms_p50=_pct([c["crc_to_visible_ms"] for c in self.commits], 50),
                   n_consumed=len(self.consumed), n_sum_ok=sum(1 for c in self.consumed if c["sum_ok"]),
                   n_cancels=len(self.cancels), n_quarantined=sum(1 for c in self.cancels if c["outcome"] == "QUARANTINED"),
                   n_forced=sum(1 for c in self.cancels if c["forced"]),
                   c2r_ms_p50=_pct(dr, 50), c2r_ms_p90=_pct(dr, 90), c2r_ms_max=max(dr, default=math.nan),
                   quiescence_ms_p50=_pct(qs, 50), quiescence_ms_max=max(qs, default=math.nan),
                   n_resets=len(rs), reset_ms_p50=_pct(rs, 50), reset_ms_p90=_pct(rs, 90), reset_ms_max=max(rs, default=math.nan),
                   n_cancels_with_late=sum(1 for x in ll if math.isfinite(x)),
                   late_last_ms_p50=_pct(ll, 50), late_last_ms_p90=_pct(ll, 90), late_last_ms_max=max([x for x in ll if math.isfinite(x)], default=math.nan),
                   drain_violations=sum(1 for c in self.cancels if c["violation"]),
                   late_segments=sum(c["late_segments"] for c in self.cancels),
                   late_bytes=sum(c["late_bytes"] for c in self.cancels),
                   cpu_s_total=cpu, cpu_s_sched=sched_cpu, cpu_s_rx=rx_cpu,
                   cpu_s_per_GB=(cpu - sched_cpu) / gb if gb > 0 else math.nan,
                   cpu_s_per_GB_total=cpu / gb if gb > 0 else math.nan,
                   rx_cpu_s_per_GB=rx_cpu / gb if gb > 0 else math.nan,
                   rx_elapsed_s_per_GB=transport_stats.get('rx_elapsed_s',math.nan) / gb if gb > 0 else math.nan,
                   app_cpu_s_per_GB=app_cpu / gb if gb > 0 else math.nan,
                   epoch_ms_mean=_mean([e["epoch_ms"] for e in self.epochs]),
                   epoch_ms_max=max([e["epoch_ms"] for e in self.epochs], default=math.nan),
                   overrun_ms_p90=_pct([e["overrun_ms"] for e in self.epochs], 90),
                   slots_skipped=sum(e.get("skipped", 0) for e in self.epochs),
                   m_mismatch_epochs=sum(1 for e in self.epochs if e.get("mismatch")),
                   m_peak_frac=max([e["m_alloc"] / e["mbar"] for e in self.epochs if e.get("mbar")], default=math.nan))
        out.update(self.gpu.summary())
        for k, v in transport_stats.items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    out[f"{k}_{k2}"] = v2
            else:
                out[f"tx_{k}"] = v
        if engine_metrics:
            out.update({f"eng_{k}": v for k, v in engine_metrics.items()})
        out.update(self.extra)
        from testbed.delivery import delivery_summary
        out.update(delivery_summary(recs,self.commits,self.controls))
        out['delivery_by_source']={str(s):delivery_summary([r for r in recs if r.g.source==s],
                                    [c for c in self.commits if c.get('source')==s],[])
                                   for s in sorted({r.g.source for r in recs})}
        return out

    def write(self, out_dir: str, prefix: str, recs: List[GrantRecord], summary: dict):
        os.makedirs(out_dir, exist_ok=True)
        _write_csv(os.path.join(out_dir, f"{prefix}_grants.csv"), self.grant_rows(recs))
        _write_csv(os.path.join(out_dir, f"{prefix}_commits.csv"), self.commits)
        _write_csv(os.path.join(out_dir, f"{prefix}_consumed.csv"), self.consumed)
        _write_csv(os.path.join(out_dir, f"{prefix}_cancels.csv"), self.cancels)
        _write_csv(os.path.join(out_dir, f"{prefix}_epochs.csv"), self.epochs)
        _write_csv(os.path.join(out_dir, f"{prefix}_controls.csv"), self.controls)
        _write_csv(os.path.join(out_dir, f"{prefix}_summary.csv"), [summary])
        with open(os.path.join(out_dir, f"{prefix}_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, default=str)

    def close(self):
        self.gpu.stop()


def _write_csv(path: str, rows: List[dict]):
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
