"""Evaluate one policy on a paired task and channel realization."""

from __future__ import annotations

import gc

import math

import time

import numpy as np

from sim.wrsim.baselines import EXEC_MODE, make_baseline

from sim.wrsim.engine import Engine

from sim.wrsim.real_workload import RealConfig, make_real_instance

from sim.wrsim.wifetch import WiFetch, WiFetchConfig

TERM_KEYS = {"term_index": "term_p2_index",            # (a) index below the price at admission ('holding' rule)
             "term_unservable": "term_p2_noeval",      # no deliverable bundle: the required view's staged label has passed
             #                                           while the task waited (or b < fan-in) -> expiry before admission
             "rej_qmin": "rej_joint_qmin",             # (b) q^joint < q_min at admission (deferral events)
             "rej_gain": "rej_joint_gain",             # G^joint < 0 at admission (deferral events)
             "rej_other": "rej_joint_other",           # an admitted task's G^joint would turn negative (deferral events)
             "rej_index_events": "rej_index",          # index-test failures of waiting tasks (events)
             "rej_demand_events": "rej_demand",        # demand-filter failures (events)
             "term_p1_gain": "term_p1_gain",           # (c) continuation gain <= -eps_h in Phase 1
             "term_p1_qmin": "term_p1_qmin",           # (d) last in-flight view revoked for q^joint < q_min in Phase 1
             "term_expired": "term_p1_expired",        # (e) a required view's staged label expired while admitted
             "waits_gated": "waits_gated", "p1_gain_gated": "p1_gain_gated"}

def peak_rss_mb() -> float:
    """Peak working set of this process in MB (Windows: psapi; elsewhere: resource)."""
    try:
        import ctypes, ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t),
                        ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]
        f = ctypes.windll.psapi.GetProcessMemoryInfo
        f.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        g = ctypes.windll.kernel32.GetCurrentProcess
        g.restype = wt.HANDLE
        p = PMC(); p.cb = ctypes.sizeof(PMC)
        f(g(), ctypes.byref(p), p.cb)
        return p.PeakWorkingSetSize / 2 ** 20
    except Exception:
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            return math.nan

def run_job(job: dict, inst=None) -> dict:
    cfg = RealConfig(**job["cfg"])
    if inst is None:
        rng = np.random.default_rng([job["seed"], int(round(cfg.load * 1000)), int(round(cfg.slack * 100)),
                                     {"real": 0, "synth": 1, "mixed": 2}[cfg.kind], int(round(cfg.mbar / 1e6)),
                                     0 if cfg.timing == "8b" else 1])
        inst = make_real_instance(rng, cfg)
    method = job["method"]
    wr_kw = dict(job.get("wr_kw", {}))
    exec_mode = job.get("exec_mode") or EXEC_MODE.get(method, "progressive")
    if method.startswith("WiFetch"):
        wr_kw.setdefault("exec_mode", exec_mode)
        wr_kw.setdefault("H", cfg.rollout_H)
        wr_kw.setdefault("lam0", inst.meta.get("lam0", 0.0))
        if wr_kw.pop("price_arrivals", cfg.price_arrivals):
            wr_kw.setdefault("arrival_demand", inst.meta.get("index_curve"))
        if wr_kw.pop("optional_price_floor", cfg.optional_price_floor):
            # the floor is the equilibrium price of the warm start; computed even at loads where lam0 = 0
            from sim.wrsim.real_workload import warm_start_price, load_pools
            wr_kw.setdefault("lam_floor_optional", inst.meta.get("lam_floor", inst.meta.get("lam0", 0.0)))
        wr_kw.setdefault("overload_rule", cfg.overload_rule)
        if wr_kw.get("memory_price_bounded", WiFetchConfig.memory_price_bounded):
            wr_kw.setdefault("mu0", inst.meta.get("mu0", 0.0))      # R3c warm start (bounded rule, the default)
        if wr_kw.get("gpu_price"):
            # R2b Fix B: warm start and optional-view floor of the GPU price from the arrival rate (meta['nu0'])
            wr_kw.setdefault("nu0", inst.meta.get("nu0", 0.0))
            wr_kw.setdefault("nu_floor_optional", inst.meta.get("nu0", 0.0))
        sch = WiFetch(WiFetchConfig(seed=job["seed"], name=method, **wr_kw))
    else:
        if method.startswith("SEDF-SAF"):
            wr_kw.setdefault("H", cfg.rollout_H)
        else:
            wr_kw = {}      # the simple schedulers take no WiFetch options
        sch = make_baseline(method, view_select=job.get("view_select", "solo"), seed=job["seed"], **wr_kw)
    t0 = time.perf_counter()
    eng = Engine(inst, sch, exec_mode=exec_mode, **job.get("engine_kw", {}))
    m = eng.run()
    per = {"real": [], "synth": []}
    ont = {"real": [], "synth": []}
    used = []
    fan_done = []
    fan_sets = []      # (uav1 only, uav2 only, both) for m = 2 fan-in tasks
    for k in inst.tasks:
        if k.meta["kind"] == "synth":
            tr = eng.runs[k.tid]
            if k.meta.get("structure") == "learned":
                req = [v.vid for v in k.views]          # 'complete' = both views used, as under the declared structure
            else:
                req = [v.vid for v in k.views if tr.ut.is_required(v.vid)]
            fan_done.append(1.0 if tr.on_time and all(v in tr.used for v in req) else 0.0)
            if k.m == 2:
                u1, u2 = (k.views[0].vid in tr.used), (k.views[1].vid in tr.used)
                ok = tr.on_time and tr.n_used > 0
                fan_sets.append((float(ok and u1 and not u2), float(ok and u2 and not u1), float(ok and u1 and u2)))
    for k in inst.tasks:
        tr = eng.runs[k.tid]
        timely = tr.on_time and tr.u_real > 0
        per[k.meta["kind"]].append((tr.u_real if timely else 0.0, 1.0 if timely else 0.0))
        # answered on time with at least one view, whether or not the answer was correct: the 'binding'
        # indicator of a sweep point (DCA == coverage here because u is 0/1)
        ont[k.meta["kind"]].append(1.0 if tr.on_time else 0.0)
        if timely:
            used.append(tr.n_used)
    out = dict(seed=job["seed"], method=job.get("label", method), tag=job.get("tag", ""), time=time.perf_counter() - t0,
               dca=m.dca, coverage=m.coverage, apc=m.apc, waf=m.waf, p95_latency=m.p95_latency,
               mean_latency=m.mean_latency, memtime_per_answer=m.memtime_per_answer,
               lam_mean=m.extra.get("lam_mean", 0.0), mu_mean=m.extra.get("mu_mean", 0.0),
               revoked=m.revoked, terminated_early=m.terminated_early, fallbacks=m.fallbacks,
               busy=m.total_airtime / (inst.n_slots * inst.delta),
               peak_mem=max(x for _, x in eng.mem_trace) / cfg.mbar if eng.mem_trace else 0.0,
               n_tasks=m.n_tasks,
               dca_real=float(np.mean([u for u, _ in per["real"]])) if per["real"] else math.nan,
               dca_synth=float(np.mean([u for u, _ in per["synth"]])) if per["synth"] else math.nan,
               cov_real=float(np.mean([c for _, c in per["real"]])) if per["real"] else math.nan,
               cov_synth=float(np.mean([c for _, c in per["synth"]])) if per["synth"] else math.nan,
               pbar=inst.meta["pbar"], gamma=inst.meta["gamma"], gpu_occupancy=inst.meta["gpu_occupancy"],
               lam_arr=inst.meta["lam_arr"], load_all_views=inst.meta["load_all_views"],
               mean_views_used=float(np.mean(used)) if used else math.nan,
               lam0=inst.meta.get("lam0", 0.0), peak_rss_mb=peak_rss_mb(),
               ontime=float(np.mean(ont["real"] + ont["synth"])),
               ontime_real=float(np.mean(ont["real"])) if ont["real"] else math.nan,
               ontime_synth=float(np.mean(ont["synth"])) if ont["synth"] else math.nan,
               load_eff=inst.meta.get("load_eff", cfg.load),
               gpu_util=m.gpu.get("util", math.nan), gpu_work=m.gpu.get("work", math.nan),
               gpu_late_frac=m.gpu.get("late", 0) / max(m.n_tasks, 1), gpu_dropped=m.gpu.get("dropped", 0),
               gpu_wait=m.gpu.get("wait", 0.0),
               # index terminations of tasks that hold no committed view (a revoked bundle left only the workspace):
               # the 'give-up' part of term_index; the rest is the normal 'answer now' end of a task whose remaining
               # optional bundle is not worth the price
               term_index_empty=float(sum(1 for tr in eng.runs.values() if tr.terminated_by == "p2_index" and not tr.S)),
               dec_n=float(m.dec.get("n", 0)), dec_mean_s=m.dec.get("mean_s", 0.0), dec_p95_s=m.dec.get("p95_s", 0.0),
               dec_frac_pending=m.dec.get("frac_pending", 0.0), dec_mean_active=m.dec.get("mean_active", math.nan),
               rho_wireless=inst.meta.get("load_eff", cfg.load), rho_gpu=inst.meta["gpu_occupancy"],
               nu_mean=float(m.extra.get("nu_mean", 0.0)), qd_mean=float(m.extra.get("qd_mean", 0.0)),
               nu0=inst.meta.get("nu0", 0.0),
               mu_pos_frac=float(m.extra.get("mu_pos_frac", 0.0)), mu_max=float(m.extra.get("mu_max", 0.0)),
               mu0=inst.meta.get("mu0", 0.0),
               fanin_complete=float(np.mean(fan_done)) if fan_done else math.nan,
               fanin_uav1_only=float(np.mean([s[0] for s in fan_sets])) if fan_sets else math.nan,
               fanin_uav2_only=float(np.mean([s[1] for s in fan_sets])) if fan_sets else math.nan,
               fanin_both=float(np.mean([s[2] for s in fan_sets])) if fan_sets else math.nan,
               floor_on_frac=float(m.extra.get("floor_on_frac", math.nan)),
               **{k: float(m.extra.get(v, 0)) for k, v in TERM_KEYS.items()})
    if job.get("keep_recall"):
        out["recall"] = m.extra.get("recall", [])
    if job.get("keep_admissions") and hasattr(sch, "admission_log"):
        # E7 calibration: join every admission record with the task's realised outcome
        recs = []
        for a in sch.admission_log:
            tr = eng.runs[a["tid"]]
            mask = 0
            for v in tr.used:
                mask |= tr.bit[v]
            recs.append(dict(a, kind=tr.task.meta.get("kind", ""),
                             committed=[v in tr.S for v in a["vids"]],
                             cancel=[tr.cancel_reason.get(v, "") for v in a["vids"]],
                             on_time=int(tr.on_time), timely_correct=int(tr.on_time and tr.u_real > 0),
                             u_real=tr.u_real, uhat_used=float(tr.u_tab[mask]) if tr.on_time else 0.0,
                             n_used=tr.n_used, answer_time=tr.answer_time, deadline=tr.task.deadline))
        out["admissions"] = recs
    if job.get("keep_epochs") and hasattr(sch, "epoch_records"):
        out["epochs"] = list(sch.epoch_records)
    if job.get("keep_tasks"):
        # R3: per-task outcome (type, kind, deadline class, value, on time, timely-correct, realised u)
        out["tasks"] = [dict(id=k.meta.get("id"), src=k.meta.get("fanin_src") or k.meta.get("kind"),
                             kind=k.meta.get("kind"), type=k.meta.get("type"), dclass=k.meta.get("deadline_class"),
                             value=k.meta.get("value", 1.0), on_time=int(eng.runs[k.tid].on_time),
                             timely=int(eng.runs[k.tid].on_time and eng.runs[k.tid].u_real > 0),
                             u=eng.runs[k.tid].u_real, n_used=eng.runs[k.tid].n_used) for k in inst.tasks]
    # the engine / scheduler / task-run objects form reference cycles that hold the per-source commit-probability
    # tables (hundreds of MB with H = 1000); without an explicit collection a worker's working set grows by
    # ~0.4 GB per job and twelve workers exhausted 64 GB of RAM
    del eng, sch, inst
    gc.collect()
    return out
