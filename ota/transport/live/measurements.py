"""Task outcomes and aggregate metrics from live inference."""
from __future__ import annotations
import math
from typing import TYPE_CHECKING, List
import numpy as np
from .workload import GROUP

if TYPE_CHECKING:
    from .engine import LiveEngine
    from ..harness.metrics import MetricsLog

def timeline(tr, k) -> dict:
    """Per-task timestamps relative to the arrival (s; '' if the step never happened) - the same fields for the live
    and the simulated run, so the two can be compared task by task."""
    def rel(x):
        return round(x - k.arrival, 4) if x is not None and math.isfinite(x) else ""
    c1 = tr.commits[0][0] if tr.commits else None
    se = [f for f in tr.stage_end.values() if math.isfinite(f)]
    return dict(t_commit1=rel(c1), n_commits=len(tr.commits), t_stage1=rel(min(se)) if se else "",
                t_ans_req=rel(tr.answer_req_t), t_ans_start=rel(tr.answer_start), t_term=rel(tr.term_time),
                terminated_by=tr.terminated_by, n_bundles=tr.n_bundles, n_revoked=tr.n_revoked)

def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else math.nan

def task_rows(eng: LiveEngine, inst) -> List[dict]:
    rows = []
    for k in inst.tasks:
        tr = eng.runs.get(k.tid)
        vm = float(k.meta.get("value", 1.0))
        a = eng.answers.get(k.tid, {})
        on_time = int(bool(tr is not None and tr.on_time and tr.n_used > 0))
        correct = int(a.get("correct", 0)) if on_time else 0
        rows.append(dict(tid=k.tid, type=k.meta["type"], group=GROUP.get(k.meta["type"], ""),
                         fanin=int(k.meta.get("fanin_src") == "realfanin"), value=vm, id=k.meta["id"], m=k.m,
                         arrival=round(k.arrival, 4), deadline=round(k.deadline, 4),
                         answer_time=round(tr.answer_time, 4) if tr is not None and tr.answer_time is not None else "",
                         answered=int(bool(a)), on_time=on_time, n_used=int(tr.n_used) if tr is not None else 0,
                         used=a.get("used", ""), pred=a.get("pred", ""), correct_model=int(a.get("correct", 0)) if a else "",
                         timely_correct=correct, u=vm * correct, u_table=a.get("u_table", "") if a else "",
                         u_table_timely=(a.get("u_table", 0.0) if on_time else 0.0), late_ms=a.get("late_ms", ""),
                         terminated_by=tr.terminated_by if tr is not None else "not_arrived",
                         fallback=int(tr.fallback) if tr is not None else 0, revoked=tr.n_revoked if tr is not None else 0,
                         **({k2: v2 for k2, v2 in timeline(tr, k).items() if k2 not in ("terminated_by",)} if tr is not None else {})))
    return rows

def summarize(rows: List[dict], eng: LiveEngine, sch, host, metrics: MetricsLog, alloc, wall: float) -> dict:
    n = max(len(rows), 1)
    s = dict(n_tasks=len(rows), dca=sum(r["timely_correct"] for r in rows) / n, wutil=sum(r["u"] for r in rows) / n,
             ontime=sum(r["on_time"] for r in rows) / n,
             dca_table=sum(float(r["u_table_timely"]) for r in rows) / n,
             wutil_table=sum(float(r["u_table_timely"]) * r["value"] for r in rows) / n,
             model_vs_table=float(np.mean([r["correct_model"] - float(r["u_table"]) for r in rows if r["answered"]]))
             if any(r["answered"] for r in rows) else math.nan,
             views=float(np.mean([r["n_used"] for r in rows if r["on_time"]])) if any(r["on_time"] for r in rows) else math.nan,
             late_answers=sum(1 for r in rows if r["answered"] and not r["on_time"]))
    for g in ("safety", "fan-in", "background"):
        rs = [r for r in rows if r["group"] == g]
        if rs:
            s[f"ontime_{g}"] = sum(r["on_time"] for r in rs) / len(rs)
            s[f"dca_{g}"] = sum(r["timely_correct"] for r in rs) / len(rs)
            s[f"n_{g}"] = len(rs)
    st = [j["dur_ms"] for j in eng.job_rows if j["kind"] == "stage" and not j["error"]]
    an = [j["dur_ms"] for j in eng.job_rows if j["kind"] == "answer" and not j["error"]]
    for name, x in (("g_ms", st), ("h_ms", an)):
        s[f"{name}_mean"] = float(np.mean(x)) if x else math.nan
        for q in (5, 50, 95, 99):
            s[f"{name}_p{q}"] = _pct(x, q)
        s[f"{name}_n"] = len(x)
    for part in ("decode_ms", "encode_ms", "prefill_ms"):
        x = [j[part] for j in eng.job_rows if j["kind"] == "stage" and not j["error"]]
        s[f"stage_{part}_p50"] = _pct(x, 50)
    s["dispatch_gap_ms_p50"] = 1e3 * _pct(eng.dispatch_gaps, 50)
    s["dispatch_gap_ms_p95"] = 1e3 * _pct(eng.dispatch_gaps, 95)
    s["gpu_busy"] = eng.gpu_real_busy / wall if wall > 0 else math.nan
    s["gpu_dropped"] = eng.gpu_dropped
    s["gpu_late"] = eng.gpu_late
    s["job_errors"] = eng.n_job_errors
    s["pool_refusals"] = eng.n_pool_refusals
    s["regrants"] = eng.n_regrants
    s["sched_on_start_s"] = getattr(eng, "on_start_s", math.nan)
    s["dup_segments"] = host.allocator.rejected.get("dup", 0) + host.allocator.rejected.get("state", 0)
    s["mem_peak_frac"] = eng.mem_peak / eng.inst.mbar
    ep = eng.epoch_ms
    s.update(n_epochs=len(ep), epoch_ms_mean=float(np.mean(ep)) if ep else math.nan, epoch_ms_p95=_pct(ep, 95),
             epoch_ms_max=float(max(ep)) if ep else math.nan, overruns=eng.n_overruns, skipped_slots=eng.n_skipped,
             run_wall_s=wall)
    em = eng.metrics()
    s.update(waf=em.waf, revoked=em.revoked, terminated_early=em.terminated_early, fallbacks=em.fallbacks,
             lam_mean=float(em.extra.get("lam_mean", 0.0)), mu_mean=float(em.extra.get("mu_mean", 0.0)),
             nu_mean=float(em.extra.get("nu_mean", 0.0)))
    ts = metrics.summary("t1", "live", wall, host.grant_records(), host.bytes_received(), host.stats(), engine_metrics=None)
    for k in ("n_commits", "n_cancels", "lag_ms_p50", "lag_ms_p90", "vis_ms_p50", "vis_ms_p90", "c2r_ms_p50", "c2r_ms_max",
              "n_forced", "n_quarantined", "drain_violations", "late_segments", "m_mismatch_epochs", "gpu_idle_frac",
              "gpu_util_mean", "realized_ratio_mean", "in_window_ratio_mean", "bytes_rx", "rx_cpu_s_per_GB"):
        if k in ts:
            s[f"tx_{k}"] = ts[k]
    return s
