"""Real-workload instances for E4/E5: AirCopBench questions and synthetic fan-in scenes with
measured utilities (Qwen3-VL-8B NF4, 448 px, mode P; e0/build_utility_tables.py).

A task is one question (kind 'real': Quality / Usability Assessment, Scene Description,
Object Grounding; one required view = the target UAV, the other m - 1 views optional) or one
synthetic counting scene (kind 'synth': r in {2,3} required views, m - r optional views).
Tasks arrive as a Poisson process (rate load / E[bundle airtime]); every task is drawn with
replacement from the pool (W1: independent groups per task; the test pool has ~600 questions /
150 scenes, so groups repeat within and across instances).

  * u_k(S)  (ground truth, realised by the executor): correct(S) in {0, 1} from
    e0/results/utility_{real,synth}_test_sets.csv (subsets that were not evaluated are
    approximated there and flagged); u(empty) = 0 by the paper's convention.
  * û_k(S)  (scheduler-visible): the calibration tables e0/results/uhat_{real,synth}_table.csv
    (real: val accuracy per (task type, |S|, target in S); synthetic: accuracy per
    (r, #required in S, #optional in S) on separate calibration scenes). Groups with fewer than
    `min_group` rows fall back to coarser levels.
  * L_v: bytes of the 448 x 448 JPEG re-encoding (column view_bytes_448).
  * g from pipeline_timing.csv and h from short_answer_timing.csv in e0/results,
    RTX 5070 Ti Laptop in Performance mode,
    448 px, mode P: 8B g = 203.68 ms, h = 121.38 ms; 2B g = 64.95 ms, h = 55.56 ms.
    kappa_st remains 29 MB (8B) or 22 MB (2B) per consumed view.
  * Channel: the 12-source 3-state Markov uplinks of workload.py (states x{1.6, 1.0, 0.4}, mean
    holding 50 ms), with nominal rates log-uniform in [rho_max / ratio, rho_max]. The default
    here is 1-10 Mbit/s (rho_max = 1.25 MB/s, ratio 10) instead of the synthetic 25-100 Mbit/s:
    a ~70 KB view then takes ~220 ms of airtime on average (the upper end of the 24-240 ms band
    of Section 3.1) and gamma = g / p-bar is about 0.9 for the 8B, the regime of the synthetic
    study; at 25-100 Mbit/s a view would take ~10 ms against g = 203.68 ms, the channel would be
    irrelevant and the arrival rate needed for any channel load would exceed the GPU's capacity
    many times over (`meta['gpu_occupancy']` reports that ratio for every instance).
  * Deadline: alpha + slack * (nominal bundle airtime + m g + h), as in the synthetic workload.
  * Load: lambda_arr * E[airtime of the REQUIRED views] (the traffic every method must carry: in
    optional-view mode the stand-alone selection sends 1 of 2-6 views for a real question, so a
    load defined on all candidate views would overstate the channel demand ~3x and no method
    would ever contend). `meta['load_all_views']` gives the all-candidate-view equivalent.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .channel import heterogeneous_ctmc
from .engine import SlotInstance
from .model import Task, View
from .utility import AnswerStep, Utility

MB = 1e6
E0_RESULTS = Path(__file__).resolve().parents[2] / "e0" / "results"

TIMING = {
    # RTX 5070 Ti Laptop, Performance: pipeline_timing.csv, 448 px, mode P.
    # g: mean of six view medians; h: short_answer_timing.csv median, in seconds.
    "8b": dict(g=0.20368192500124374, h=0.12137614999664947, kappa_st=29 * MB),
    "2b": dict(g=0.0649491416697856, h=0.0555574499303475, kappa_st=22 * MB),
}


@dataclass
class RealConfig:
    delta: float = 0.004
    n_sources: int = 12
    rho_max: float = 1.25e6            # 10 Mbit/s
    rate_ratio: float = 10.0           # nominal rates log-uniform in [rho_max / ratio, rho_max]
    state_factors: tuple = (1.6, 1.0, 0.4)
    hold: float = 0.05
    kind: str = "mixed"                # 'real' | 'synth' | 'mixed'
    p_real: float = 2.0 / 3.0          # share of real tasks in 'mixed'
    timing: str = "8b"                 # '8b' | '2b' (g, h, kappa_st presets)
    g: Optional[float] = None          # overrides of the preset
    h: Optional[float] = None
    kappa_st: Optional[float] = None
    m_ws: float = 48 * MB
    mbar: float = 8000 * MB            # ~ the KV headroom of the 16 GB GPU with the 8B-NF4 (MODEL_CHOICE §3)
    slack: float = 2.0
    load: float = 0.8
    n_tasks: int = 40
    delta_g_slots: int = 2
    tail_slots: int = 50
    uhat: str = "table"                # 'table' (calibration tables) | 'oracle' (û = u, control)
    value_mult: str = "none"           # task-value heterogeneity (E4b): 'none' | 'uniform' (per-task multiplier
    #                                    U[0.3, 1] on u and û) | 'twotier' (20 % of tasks x1, 80 % x0.4) |
    #                                    'threetier' (20 % x1, 40 % x0.6, 40 % x0.3)
    deadline_classes: Optional[tuple] = None   # (E4c axis f) relative deadlines in seconds drawn uniformly and
    #                                    independently of the task's airtime, e.g. (1.0, 2.0, 4.0); None: slack rule
    semantic_classes: Optional[dict] = None    # (R3) application mix: task type -> (relative deadline s, value): the
    #                                    deadline and the value multiplier (on u and û alike, known to every scheduler
    #                                    as part of Z_k) follow the task's semantics, e.g. {'Object Grounding': (1, 2),
    #                                    'Quality Assessment': (1, 2), 'Scene Description': (4, 1),
    #                                    'Usability Assessment': (4, 1), 'count': (2, 1)}; overrides deadline_classes
    #                                    and value_mult. meta['value'] and meta['deadline_class'] record the draw
    slack_on: str = "all"              # deadline slack applied to 'all' candidate views (synthetic rule) or to the
    #                                    'required' views only: alpha + slack (required airtime + r g + h)
    mode: str = "optional"             # 'optional' (required view(s) + optional views) | 'fixed' (every view
    #                                    required, all-or-nothing u(all) and û(all); diagnostic, as e4_synth 'fixed')
    min_group: int = 20
    price_arrivals: bool = False       # the dual price update counts the expected arrivals' airtime demand (those
    #                                    with index >= lambda) from the same statistics as the warm start. Tested and
    #                                    rejected (E5 row): it pins lambda at the nominal-rate equilibrium (2.3-3.2/s),
    #                                    which is above the state-aware index of the fan-in tasks, so they are never
    #                                    admitted (mixed DCA 0.40 / 0.33 at loads 1.5 / 2.0 vs 0.49 / 0.47 without)
    optional_price_floor: bool = True  # charge bundles with an optional view the warm-start equilibrium price (E4c axis
    #                                    p: never loses, +0.013 on single-view workloads; default since 2026-11-08, the
    #                                    E4/E5/oracle tables in the README predate it)
    overload_rule: bool = False        # Phase 3 readiness-per-airtime ordering when the demand condition fails
    warm_start: bool = True            # price warm start: lambda_0 = stand-alone index of the required bundle at the
    #                                    quantile where the admitted required-view airtime equals the capacity at the
    #                                    arrival rate (pool û and sizes, nominal rates, arrival rate: no test labels);
    #                                    0 when the required-view load is <= 1
    rollout_H: int = 1000              # WiFetch look-ahead (slots): must cover the staged deadlines (2.7-4 s here;
    #                                    the synthetic default of 300 slots = 1.2 s truncates them, q^joint is then
    #                                    pessimistic and Phase 1 revokes views that would have committed)
    # ---- E7 robustness switches (defaults reproduce E4/E5 bit for bit) ----
    uhat_scale: float = 1.0            # miscalibrated û: every scheduler-visible cell (point, lo, hi) is scaled ...
    uhat_noise: float = 0.0            # ... and shifted by one N(0, noise) draw per cell (same draw for point/lo/hi,
    #                                    clipped at 0); the executor's u is untouched. Drawn after everything else, so the
    #                                    instance (tasks, channels, paths) is identical to the unperturbed one
    views: str = "all"                 # 'all' candidate views | 'required' only (purely independent single-view
    #                                    requests for kind 'real': m = 1, no optional views; fan-in tasks keep r views)
    lam_arr: Optional[float] = None    # arrival rate override (tasks/s); `load` is then only the nominal label and
    #                                    meta['load_eff'] reports lam_arr * E[required airtime] at the instance's rates
    burst: bool = False                # every task arrives at t = 0 (scheduler-overhead measurement); prices and the
    #                                    warm start still use the arrival rate of `load`
    fanin_pool: str = "synth"          # (R4) source of the fan-in tasks: 'synth' (the synthetic counting scenes) or
    #                                    'realfanin' (Real2 Scene Comparison, m = r = 2, option-order-robust u in
    #                                    {0, .25, .5, .75, 1}, leave-one-question-out û). With 'realfanin', kind 'synth'
    #                                    is real fan-in only and kind 'mixed' the all-real mixture (p_real : 1 - p_real);
    #                                    meta['kind'] stays 'synth' for the fan-in slot, meta['fanin_src'] records the pool
    realfanin_protocol: str = "loo"    # (review 3) 'loo': all 83 real fan-in questions are drawn, each with a leave-one-
    #                                    question-out û; 'strict': only the 12 test-split questions are drawn and their û
    #                                    (both structures) is fitted on the 71 train + val questions only (mean perm4 u per
    #                                    subset, Wilson bounds on the 4 x 71 probes)
    realfanin_structure: str = "declared"   # (R4b) 'declared': both views required (r = 2, the anchor's metadata);
    #                                    'learned': no required set (both views optional) and û keyed by the actual
    #                                    subset — û({UAV1}), û({UAV2}), û({UAV1, UAV2}) — from the other 82 questions'
    #                                    perm4 u (leave-one-question-out, Wilson bounds on the 4 x 82 probes). Applied
    #                                    after every random draw, so the instance (arrivals, sources, deadlines, the
    #                                    arrival rate, which is defined on the declared required airtime) is identical
    results_dir: str = str(E0_RESULTS)

    def timing_values(self) -> Tuple[float, float, float]:
        t = TIMING[self.timing]
        return (self.g if self.g is not None else t["g"], self.h if self.h is not None else t["h"],
                self.kappa_st if self.kappa_st is not None else t["kappa_st"])


# ------------------------------------------------------------------------------------------ pools
@dataclass
class PoolEntry:
    kind: str
    ident: str
    ttype: str                     # task type (real) or 'count' (synth)
    m: int
    required: List[int]            # 1-based view indices
    sizes: List[float]             # bytes per view (448 px JPEG)
    u_true: np.ndarray             # over bitmasks (bit j-1 = view j)
    u_hat: np.ndarray              # point estimate
    u_hat_lo: np.ndarray = None    # pessimistic: Wilson lower bound for every set with an optional view, the point
    #                                estimate for required-only sets (so an optional view with a CI that contains 0
    #                                gain is never requested); = u_hat for the oracle
    u_hat_hi: np.ndarray = None    # optimistic: Wilson upper bound for every set; = u_hat for the oracle
    extra: dict = field(default_factory=dict)


def _read(path: Path) -> List[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _cell(r: dict) -> Tuple[int, float, float, float]:
    """(n, acc, lo, hi) of a û-table row; lo/hi = Wilson 95 % bounds (acc if the table has none)."""
    acc = float(r["acc"])
    return int(r["n"]), acc, float(r.get("lo") or acc), float(r.get("hi") or acc)


class UhatReal:
    """û(S) for a real question: val accuracy per (task type, m, |S|, target in S), falling back to
    (type, |S|, target in S), (type, target in S), type when a cell has fewer than min_group rows.
    Returns (point estimate, Wilson lower, Wilson upper) of the cell used."""

    def __init__(self, rows: List[dict], min_group: int):
        self.tab: Dict[tuple, Tuple[int, float, float, float]] = {}
        for r in rows:
            self.tab[(r["level"], r["task_type"], int(r.get("m", -1) or -1), int(r["k"]), int(r["target_in"]))] = _cell(r)
        self.min_group = min_group

    def __call__(self, ttype: str, m: int, k: int, tin: int) -> Tuple[float, float, float]:
        for key in (("type_m_k_target", ttype, m, k, tin), ("type_k_target", ttype, -1, k, tin),
                    ("type_target", ttype, -1, -1, tin), ("type", ttype, -1, -1, -1)):
            v = self.tab.get(key)
            if v is not None and v[0] >= self.min_group:
                return v[1], v[2], v[3]
        v = self.tab.get(("type", ttype, -1, -1, -1))
        return (v[1], v[2], v[3]) if v else (0.5, 0.0, 1.0)


class UhatSynth:
    def __init__(self, rows: List[dict], min_group: int):
        self.tab: Dict[tuple, Tuple[int, float, float, float]] = {}
        for r in rows:
            if r["level"] == "all_req_in":
                self.tab[("all_req_in", int(r["all_req_in"]))] = _cell(r)
            else:
                self.tab[(r["level"], int(r["r"]), int(r["n_req_in"]), int(r["n_opt_in"]))] = _cell(r)
        self.min_group = min_group

    def __call__(self, r: int, n_req_in: int, n_opt_in: int) -> Tuple[float, float, float]:
        for key in (("r_nreq_nopt", r, n_req_in, n_opt_in), ("r_nreq", r, n_req_in, -1), ("all_req_in", int(n_req_in == r))):
            v = self.tab.get(key)
            if v is not None and v[0] >= self.min_group:
                return v[1], v[2], v[3]
        v = self.tab.get(("all_req_in", int(n_req_in == r)))
        return (v[1], v[2], v[3]) if v else (0.5, 0.0, 1.0)


@lru_cache(maxsize=None)
def load_pools(results_dir: str, uhat: str, min_group: int) -> Dict[str, List[PoolEntry]]:
    d = Path(results_dir)
    pools: Dict[str, List[PoolEntry]] = {"real": [], "synth": []}
    # ---- real
    uh_real = UhatReal(_read(d / "uhat_real_table.csv"), min_group)
    sets: Dict[tuple, Dict[int, int]] = {}
    for r in _read(d / "utility_real_test_sets.csv"):
        sets.setdefault((r["question_id"], r["group_id"]), {})[int(r["mask"])] = int(r["u"])
    for r in _read(d / "utility_real_test_tasks.csv"):
        m = int(r["n_views"])
        tgt = int(r["target_idx"])
        tab = np.zeros(1 << m)
        hat = np.zeros(1 << m); lo = np.zeros(1 << m); hi = np.zeros(1 << m)
        s = sets[(r["question_id"], r["group_id"])]
        req_mask = 1 << (tgt - 1)
        for mask in range(1, 1 << m):
            tab[mask] = s[mask]
            k = bin(mask).count("1")
            tin = int(mask >> (tgt - 1) & 1)
            p, l, h = uh_real(r["task_type"], m, k, tin)
            hat[mask] = p
            lo[mask] = p if (mask & ~req_mask) == 0 else l
            hi[mask] = h
        sizes = [float(x) for x in r["view_bytes_448"].split("|")]
        if uhat == "oracle":
            hat, lo, hi = tab.copy(), tab.copy(), tab.copy()
        pools["real"].append(PoolEntry("real", f"{r['question_id']}@{r['group_id']}", r["task_type"], m, [tgt], sizes,
                                       tab, hat, lo, hi, dict(source=r["source"], acc_none=int(r["acc_none"]))))
    # ---- synth
    uh_syn = UhatSynth(_read(d / "uhat_synth_table.csv"), min_group)
    ssets: Dict[str, Dict[int, int]] = {}
    for r in _read(d / "utility_synth_test_sets.csv"):
        ssets.setdefault(r["scene_id"], {})[int(r["mask"])] = int(r["u"])
    for r in _read(d / "utility_synth_test_tasks.csv"):
        m, rr = int(r["m"]), int(r["r"])
        req = [int(x) for x in r["required"].split("|")]
        req_mask = sum(1 << (v - 1) for v in req)
        tab = np.zeros(1 << m)
        hat = np.zeros(1 << m); lo = np.zeros(1 << m); hi = np.zeros(1 << m)
        s = ssets[r["scene_id"]]
        for mask in range(1, 1 << m):
            tab[mask] = s[mask]
            nri = bin(mask & req_mask).count("1")
            noi = bin(mask & ~req_mask).count("1")
            p, l, h = uh_syn(rr, nri, noi)
            hat[mask] = p
            lo[mask] = p if noi == 0 else l
            hi[mask] = h
        sizes = [float(x) for x in r["view_bytes_448"].split("|")]
        if uhat == "oracle":
            hat, lo, hi = tab.copy(), tab.copy(), tab.copy()
        pools["synth"].append(PoolEntry("synth", r["scene_id"], "count", m, req, sizes, tab, hat, lo, hi,
                                        dict(acc_none=int(r["acc_none"]))))
    assert pools["real"] and pools["synth"], "utility tables missing: run e0/build_utility_tables.py"
    pools["realfanin"] = _load_realfanin(d, uhat, min_group)
    return pools


def _read_skip_comment(path: Path) -> List[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _load_realfanin(d: Path, uhat: str, min_group: int) -> List[PoolEntry]:
    """R4: the real fan-in anchor (Real2 Scene Comparison, m = 2, both views required) from the option-order-robust
    tables (e0/results/utility_realfanin_perm4_{tasks,sets}.csv: u = mean correctness over the 4 cyclic option
    rotations, used as an expected utility) and the leave-one-question-out scheduler table
    uhat_realfanin_perm4_table.csv (rows with holdout_question_id = the task's question id). Empty if absent."""
    tp, sp, up = d / "utility_realfanin_perm4_tasks.csv", d / "utility_realfanin_perm4_sets.csv", d / "uhat_realfanin_perm4_table.csv"
    if not (tp.exists() and sp.exists() and up.exists()):
        return []
    sets: Dict[str, Dict[int, float]] = {}
    for r in _read(sp):
        sets.setdefault(r["scene_id"], {})[int(r["mask"])] = float(r["u"])
    loo: Dict[str, List[dict]] = {}
    for r in _read_skip_comment(up):
        loo.setdefault(r["holdout_question_id"], []).append(r)
    # R4b learned structure: leave-one-question-out mean of u per subset (view identity), Wilson 95 % on the 4 x (Q - 1)
    # probes behind it (each u is the mean of the 4 option rotations)
    task_rows = _read(tp)
    by_q = {r["question_id"]: sets[r["scene_id"]] for r in task_rows}
    z = 1.959963984540054

    def wilson(p, n):
        den = 1.0 + z * z / n
        c = (p + z * z / (2 * n)) / den
        hw = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n)) / den
        return max(c - hw, 0.0), min(c + hw, 1.0)

    # review 3, strict protocol: one table fitted on the train + val questions only (used for the test questions)
    fit = [by_q[r["question_id"]] for r in task_rows if r["split"] in ("train", "val")]
    n_fit = 4 * len(fit)
    strict_hat = np.zeros(4); strict_lo = np.zeros(4); strict_hi = np.zeros(4)
    for mask in (1, 2, 3):
        p = float(np.mean([s[mask] for s in fit]))
        strict_hat[mask] = p
        strict_lo[mask], strict_hi[mask] = wilson(p, n_fit)
    learned: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for q in by_q:
        others = [s for q2, s in by_q.items() if q2 != q]
        n_probe = 4 * len(others)
        hat = np.zeros(4); lo = np.zeros(4); hi = np.zeros(4)
        for mask in (1, 2, 3):
            p = float(np.mean([s[mask] for s in others]))
            hat[mask] = p
            lo[mask], hi[mask] = wilson(p, n_probe)
        learned[q] = (hat, lo, hi)
    out = []
    for r in task_rows:
        m, rr = int(r["m"]), int(r["r"])
        req = [int(x) for x in r["required"].split("|")]
        req_mask = sum(1 << (v - 1) for v in req)
        uh = UhatSynth(loo[r["question_id"]], min_group)
        tab = np.zeros(1 << m)
        hat = np.zeros(1 << m); lo = np.zeros(1 << m); hi = np.zeros(1 << m)
        s = sets[r["scene_id"]]
        for mask in range(1, 1 << m):
            tab[mask] = s[mask]
            nri = bin(mask & req_mask).count("1")
            noi = bin(mask & ~req_mask).count("1")
            p, l, h = uh(rr, nri, noi)
            hat[mask] = p
            lo[mask] = p if noi == 0 else l
            hi[mask] = h
        if uhat == "oracle":
            hat, lo, hi = tab.copy(), tab.copy(), tab.copy()
        sizes = [float(x) for x in r["view_bytes_448"].split("|")]
        lh, ll, lhi = learned[r["question_id"]]
        if uhat == "oracle":
            lh, ll, lhi = tab.copy(), tab.copy(), tab.copy()
        sh, sl, shi = strict_hat.copy(), strict_lo.copy(), strict_hi.copy()
        if uhat == "oracle":
            sh, sl, shi = tab.copy(), tab.copy(), tab.copy()
        out.append(PoolEntry("synth", r["scene_id"], "Scene Comparison", m, req, sizes, tab, hat, lo, hi,
                             dict(acc_none=float(r["acc_none"]), source="realfanin", split=r["split"],
                                  learned=(lh, ll, lhi), strict=(sh, sl, shi))))
    return out


def _strict_realfanin_pool(pool: List[PoolEntry]) -> List[PoolEntry]:
    """Review 3: the test-split questions only, with the train+val-fitted û. Declared structure (both views required):
    û = the fitted subset means, pessimistic = point (no optional view), optimistic = Wilson upper bound; the learned
    structure reads extra['strict'] in _apply_learned_structure."""
    from dataclasses import replace
    out = []
    for e in pool:
        if e.extra["split"] != "test":
            continue
        sh, sl, shi = e.extra["strict"]
        out.append(replace(e, u_hat=sh.copy(), u_hat_lo=sh.copy(), u_hat_hi=shi.copy(), extra=dict(e.extra, learned=(sh, sl, shi))))
    return out


def _apply_learned_structure(tasks: List[Task], pool: List[PoolEntry]):
    """R4b: turn every real fan-in task into an m = 2 task without a required set, with the leave-one-question-out
    û keyed by the actual subset (value multiplier applied as for every other table). The executor's u is unchanged."""
    by_id = {e.ident: e for e in pool}
    for task in tasks:
        if task.meta.get("fanin_src") != "realfanin":
            continue
        e = by_id[task.meta["id"]]
        lh, ll, lhi = e.extra["learned"]
        vm = float(task.meta.get("value", 1.0))
        vids = task.utility.vids
        for v in task.views:
            v.required = False
        task.utility = Utility(vids, task.utility.table.copy(), required_mask=0)
        task.utility_hat = Utility(vids, lh * vm, required_mask=0)
        task.utility_hat_lo = Utility(vids, ll * vm, required_mask=0)
        task.utility_hat_hi = Utility(vids, lhi * vm, required_mask=0)
        task.meta["n_req"] = 0
        task.meta["structure"] = "learned"


def _project_table(tab: np.ndarray, keep: List[int]) -> np.ndarray:
    """Restrict a utility table over m views to the views at 0-based indices `keep` (bit i of the new table
    is view keep[i]); the dropped views are absent, i.e. never committed."""
    out = np.zeros(1 << len(keep))
    for mk in range(1 << len(keep)):
        old = 0
        for i, j in enumerate(keep):
            if mk >> i & 1:
                old |= 1 << j
        out[mk] = tab[old]
    return out


def pool_stats(pools: Dict[str, List[PoolEntry]], kind: str, p_real: float) -> dict:
    def st(entries):
        return dict(n=len(entries), mean_bytes=float(np.mean([sum(e.sizes) for e in entries])),
                    mean_req_bytes=float(np.mean([sum(e.sizes[v - 1] for v in e.required) for e in entries])),
                    mean_m=float(np.mean([e.m for e in entries])),
                    mean_req=float(np.mean([len(e.required) for e in entries])),
                    mean_u_all=float(np.mean([e.u_true[-1] for e in entries])),
                    mean_u_req=float(np.mean([e.u_true[sum(1 << (v - 1) for v in e.required)] for e in entries])),
                    mean_u_max=float(np.mean([e.u_true.max() for e in entries])))
    if kind == "real":
        return st(pools["real"])
    if kind == "synth":
        return st(pools["synth"])
    a, b = st(pools["real"]), st(pools["synth"])
    return {k: (p_real * a[k] + (1 - p_real) * b[k]) if k != "n" else a["n"] + b["n"] for k in a}


def index_curve(pools: Dict[str, List[PoolEntry]], cfg: RealConfig, inv_rate: float, lam_arr: float):
    """Expected arrivals' stand-alone indices û(req)/airtime(req) (descending) and the cumulative airtime per
    second they offer: cum_rate[i] = lambda_arr * sum_{j <= i} w_j air_j. Pool û and sizes, nominal rates and
    the arrival rate only."""
    items = []
    for kind, w in (("real", cfg.p_real), ("synth", 1.0 - cfg.p_real)):
        if cfg.kind != "mixed":
            w = 1.0 if kind == cfg.kind else 0.0
        if w <= 0:
            continue
        ents = pools[kind]
        for e in ents:
            req = list(range(1, e.m + 1)) if cfg.mode == "fixed" else e.required
            air = sum(e.sizes[v - 1] for v in req) * inv_rate
            # the scheduler's belief: a miscalibrated (scaled) û scales its warm start and price floor alike
            u = e.u_hat[sum(1 << (v - 1) for v in req)] * cfg.uhat_scale
            items.append((u / air if air > 0 else 0.0, air, w / len(ents)))
    items.sort(key=lambda x: -x[0])
    idx = np.array([i for i, _, _ in items])
    cum = np.cumsum([lam_arr * w * air for _, air, w in items])
    return idx, cum


def warm_start_price(pools: Dict[str, List[PoolEntry]], cfg: RealConfig, inv_rate: float, lam_arr: float) -> float:
    """lambda_0: the index of the arrival at which the cumulative offered required-view airtime per second
    (descending index) first exceeds the channel's capacity 1; 0 when the required-view load is <= 1."""
    idx, cum = index_curve(pools, cfg, inv_rate, lam_arr)
    k = int(np.searchsorted(cum, 1.0, side="right"))
    return float(idx[k]) if k < len(idx) else 0.0


def warm_start_gpu_price(pools: Dict[str, List[PoolEntry]], cfg: RealConfig, g: float, h: float, lam_arr: float) -> float:
    """nu_0 (R2b): the GPU index û(req) / (r g + h) of the arrival at which the cumulative offered GPU time per second
    of the required prefill + answer steps (descending GPU index) first exceeds the GPU's capacity 1; 0 when
    rho_GPU <= 1. Pool û, fan-in and the arrival rate only (the GPU analogue of warm_start_price)."""
    items = []
    for kind, w in (("real", cfg.p_real), ("synth", 1.0 - cfg.p_real)):
        if cfg.kind != "mixed":
            w = 1.0 if kind == cfg.kind else 0.0
        if w <= 0:
            continue
        ents = pools[kind]
        for e in ents:
            req = list(range(1, e.m + 1)) if cfg.mode == "fixed" else e.required
            gt = len(req) * g + h
            u = e.u_hat[sum(1 << (v - 1) for v in req)] * cfg.uhat_scale
            items.append((u / gt if gt > 0 else 0.0, gt, w / len(ents)))
    items.sort(key=lambda x: -x[0])
    cum = np.cumsum([lam_arr * w * gt for _, gt, w in items])
    k = int(np.searchsorted(cum, 1.0, side="right"))
    return float(items[k][0]) if k < len(items) else 0.0


def warm_start_memory_price(pools: Dict[str, List[PoolEntry]], cfg: RealConfig, g: float, h: float, inv_rate: float,
                            lam_arr: float, kappa: float, mbar: float) -> float:
    """mu_0 (R3c, utility per Mbar-second): the memory index û(req) · Mbar / (memory held by the required bundle x its
    holding time) of the arrival at which the offered memory-time per second (descending index) first exceeds the
    capacity Mbar; 0 when the memory load is <= 1. Memory held = required bytes + r kappa_st + m_ws; holding time =
    required airtime + r g + h (commit to answer). Pool û, sizes, nominal rates and the arrival rate only."""
    if not math.isfinite(mbar):
        return 0.0
    items = []
    for kind, w in (("real", cfg.p_real), ("synth", 1.0 - cfg.p_real)):
        if cfg.kind != "mixed":
            w = 1.0 if kind == cfg.kind else 0.0
        if w <= 0:
            continue
        ents = pools[kind]
        for e in ents:
            req = list(range(1, e.m + 1)) if cfg.mode == "fixed" else e.required
            byt = sum(e.sizes[v - 1] for v in req)
            hold = byt * inv_rate + len(req) * g + h
            memtime = (byt + len(req) * kappa + cfg.m_ws) * hold
            u = e.u_hat[sum(1 << (v - 1) for v in req)] * cfg.uhat_scale
            items.append((u * mbar / memtime if memtime > 0 else 0.0, memtime, w / len(ents)))
    items.sort(key=lambda x: -x[0])
    cum = np.cumsum([lam_arr * w * mt for _, mt, w in items])
    k = int(np.searchsorted(cum, mbar, side="right"))
    return float(items[k][0]) if k < len(items) else 0.0


# ------------------------------------------------------------------------------------------ instance
def make_real_instance(rng: np.random.Generator, cfg: RealConfig, seed_tag: int = 0, pools=None) -> SlotInstance:
    if pools is None:
        pools = load_pools(cfg.results_dir, cfg.uhat, cfg.min_group)
    if cfg.fanin_pool == "realfanin":
        assert pools["realfanin"], "real fan-in tables missing (e0/results/utility_realfanin_perm4_*.csv)"
        rf = pools["realfanin"]
        if cfg.realfanin_protocol == "strict":
            rf = _strict_realfanin_pool(rf)                    # review 3: test questions, train+val-fitted û
        else:
            assert cfg.realfanin_protocol == "loo", cfg.realfanin_protocol
        pools = dict(pools, synth=rf, realfanin=rf)            # the fan-in slot draws from the real fan-in anchor
    chans = heterogeneous_ctmc(rng, cfg.n_sources, cfg.delta, cfg.rho_max, cfg.rate_ratio, cfg.state_factors, cfg.hold)
    mean_rates = np.array([c.mean_rate() for c in chans])
    inv_rate = float(np.mean(1.0 / mean_rates))
    g, h, kappa = cfg.timing_values()
    ps = pool_stats(pools, cfg.kind, cfg.p_real)
    bundle_air = ps["mean_bytes"] * inv_rate                   # E[airtime of all candidate views] at nominal rates
    req_air = ps["mean_req_bytes"] * inv_rate                  # E[airtime of the required views]
    if cfg.mode == "fixed":
        req_air = bundle_air                                   # every view is required
        ps = dict(ps, mean_req=ps["mean_m"])
    if cfg.views == "required":
        bundle_air = req_air                                   # only the required views exist
        ps = dict(ps, mean_m=ps["mean_req"])
    pbar = bundle_air / ps["mean_m"]                           # mean view airtime
    lam_arr = cfg.lam_arr if cfg.lam_arr else cfg.load / req_air
    lam0 = warm_start_price(pools, cfg, inv_rate, lam_arr) if cfg.warm_start else 0.0
    curve = index_curve(pools, cfg, inv_rate, lam_arr)
    # price floor for optional views: the equilibrium price at which the required traffic alone fills the channel;
    # below load 1 that is 0 (optional views only compete with idle capacity)
    lam_floor = warm_start_price(pools, cfg, inv_rate, lam_arr)
    gpu_occ = lam_arr * (ps["mean_req"] * g + h)               # GPU busy fraction if the required views of every
    #                                                            task were processed sequentially (Assumption 3 check)
    nu0 = warm_start_gpu_price(pools, cfg, g, h, lam_arr)      # R2b: warm start / optional-view floor of the GPU price
    mu0 = warm_start_memory_price(pools, cfg, g, h, inv_rate, lam_arr, kappa, cfg.mbar)   # R3c
    tasks: List[Task] = []
    vid = 0
    t = 0.0
    n_real = 0
    for k in range(cfg.n_tasks):
        if not cfg.burst:
            t += rng.exponential(1.0 / lam_arr)
        if cfg.kind == "mixed":
            kind = "real" if rng.random() < cfg.p_real else "synth"
        else:
            kind = cfg.kind
        pool = pools[kind]
        e = pool[int(rng.integers(len(pool)))]
        n_real += kind == "real"
        m = e.m
        srcs = rng.choice(cfg.n_sources, m, replace=False)
        required = list(range(1, m + 1)) if cfg.mode == "fixed" else e.required
        sizes = list(e.sizes)
        t_true, t_hat, t_lo, t_hi = e.u_true.copy(), e.u_hat.copy(), e.u_hat_lo.copy(), e.u_hat_hi.copy()
        if cfg.views == "required":
            keep = [v - 1 for v in required]
            t_true, t_hat, t_lo, t_hi = (_project_table(x, keep) for x in (t_true, t_hat, t_lo, t_hi))
            sizes = [sizes[j] for j in keep]
            srcs = srcs[keep]
            m = len(keep)
            required = list(range(1, m + 1))
        views = [View(vid + j, k, int(srcs[j]), float(sizes[j]), required=((j + 1) in required), pose=0.0)
                 for j in range(m)]
        vids = [v.vid for v in views]
        req_mask = sum(1 << (v - 1) for v in required)
        if cfg.mode == "fixed":
            full = (1 << m) - 1
            t_true = np.zeros(1 << m); t_true[full] = e.u_true[full]
            t_hat = np.zeros(1 << m); t_hat[full] = e.u_hat[full]
            t_lo = np.zeros(1 << m); t_lo[full] = e.u_hat[full]        # all views required: no optional gain to bound
            t_hi = np.zeros(1 << m); t_hi[full] = e.u_hat_hi[full]
        vm = 1.0
        if cfg.semantic_classes is not None:
            # R3: deadline and value from the task's type (semantics), not drawn
            sem_d, vm = cfg.semantic_classes[e.ttype]
            vm = float(vm)
            t_true, t_hat, t_lo, t_hi = t_true * vm, t_hat * vm, t_lo * vm, t_hi * vm
        elif cfg.value_mult != "none":
            # task value heterogeneity: the scheduler knows the multiplier (it is part of Z_k, the task's value)
            if cfg.value_mult == "uniform":
                vm = float(rng.uniform(0.3, 1.0))
            elif cfg.value_mult == "twotier":
                vm = 1.0 if rng.random() < 0.2 else 0.4
            elif cfg.value_mult == "threetier":
                r_ = rng.random()
                vm = 1.0 if r_ < 0.2 else (0.6 if r_ < 0.6 else 0.3)
            else:
                raise ValueError(cfg.value_mult)
            t_true, t_hat, t_lo, t_hi = t_true * vm, t_hat * vm, t_lo * vm, t_hi * vm
        ut = Utility(vids, t_true, required_mask=req_mask)
        uh = Utility(vids, t_hat, required_mask=req_mask)
        uh_lo = Utility(vids, t_lo, required_mask=req_mask)
        uh_hi = Utility(vids, t_hi, required_mask=req_mask)
        dclass = None
        if cfg.semantic_classes is not None:
            dclass = float(sem_d)
            D = t + dclass
        elif cfg.deadline_classes:
            dclass = float(cfg.deadline_classes[int(rng.integers(len(cfg.deadline_classes)))])
            D = t + dclass
        elif cfg.slack_on == "required":
            nominal_air = float(sum(sizes[v - 1] / mean_rates[srcs[v - 1]] for v in required))
            D = t + cfg.slack * (nominal_air + len(required) * g + h)
        else:
            nominal_air = float(sum(sizes[j] / mean_rates[srcs[j]] for j in range(m)))
            D = t + cfg.slack * (nominal_air + m * g + h)
        tasks.append(Task(k, float(t), float(D), views, g=[g] * m, h=h, utility=ut, utility_hat=uh,
                          utility_hat_lo=uh_lo, utility_hat_hi=uh_hi, answer_step=AnswerStep(h, 0.0),
                          meta={"kind": kind, "type": e.ttype, "id": e.ident, "m": m, "n_req": len(required),
                                "deadline_class": dclass, "value": vm, "fanin_src": cfg.fanin_pool if kind == "synth" else ""},
                          kappa_st=kappa, m_ws=cfg.m_ws))
        vid += m
    horizon = max(k.deadline for k in tasks) + cfg.tail_slots * cfg.delta
    n_slots = int(math.ceil(horizon / cfg.delta)) + 1
    paths = {i: chans[i].sample_path(rng, n_slots) for i in range(cfg.n_sources)}
    channels = {i: chans[i] for i in range(cfg.n_sources)}
    if cfg.uhat_scale != 1.0 or cfg.uhat_noise > 0.0:
        # miscalibrated scheduler-visible û (E7): drawn last so that everything above is unchanged
        for task in tasks:
            eps = rng.normal(0.0, cfg.uhat_noise, size=1 << task.m) if cfg.uhat_noise > 0 else 0.0
            vids_ = task.utility_hat.vids
            rm = task.utility_hat.required_mask
            task.utility_hat = Utility(vids_, np.clip(cfg.uhat_scale * task.utility_hat.table + eps, 0.0, None), rm)
            task.utility_hat_lo = Utility(vids_, np.clip(cfg.uhat_scale * task.utility_hat_lo.table + eps, 0.0, None), rm)
            task.utility_hat_hi = Utility(vids_, np.clip(cfg.uhat_scale * task.utility_hat_hi.table + eps, 0.0, None), rm)
    if cfg.fanin_pool == "realfanin" and cfg.realfanin_structure == "learned":
        _apply_learned_structure(tasks, pools["realfanin"])          # after every random draw: same instance
    else:
        assert cfg.realfanin_structure == "declared", cfg.realfanin_structure
    return SlotInstance(tasks, channels, paths, cfg.delta, n_slots, mbar=cfg.mbar,
                        delta_g=cfg.delta_g_slots * cfg.delta, name=f"real_{cfg.kind}_{cfg.timing}_L{cfg.load}",
                        meta={"pbar": pbar, "g": g, "h": h, "lam_arr": lam_arr, "bundle_air": bundle_air,
                              "req_air": req_air, "load_all_views": cfg.load * bundle_air / req_air, "lam0": lam0,
                              "index_curve": curve, "lam_floor": lam_floor, "load_eff": lam_arr * req_air,
                              "gpu_occupancy": gpu_occ, "gamma": g / pbar, "n_real": n_real, "pool": ps, "nu0": nu0, "mu0": mu0})
