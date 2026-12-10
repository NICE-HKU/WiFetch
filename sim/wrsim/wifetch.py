"""WiFetch: the readiness-priced grant scheduler of Algorithm 1 (Section 4.5).

Per decision epoch:
  Phase 1  continuation / termination of admitted tasks: joint rollouts of the
           SEDF-SAF schedule of the admitted set; views with q^joint < q_min are
           revoked, the rollouts are replayed on the pruned schedule, and a task
           whose continuation gain G^joint_k(R_k) <= -eps_h is TERMINATEd.
  Phase 2  admission: every ACTIVE task outside A proposes the bundle B_k (1 <= |B| <= b)
           maximising the stand-alone index (eq. index); tasks are processed in
           decreasing index; a bundle with index < (1 - eps_f) * lambda is rejected and its
           task terminated if it holds committed views or memory (otherwise it waits);
           any other bundle (including the margin band of slightly negative stand-alone gain)
           is admitted if the demand filter, the joint rollouts of the admitted views plus B_k
           (G^joint >= 0, all q^joint >= q_min, no admitted task pushed below zero gain)
           and RESERVE all pass.
  Phase 3  sequencing: SEDF-SAF labels of the admitted views, EDF over labels; prices
           lambda, mu updated by projected subgradient steps.

Every ablation of E5 is a flag in `WiFetchConfig`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .channel import MarkovChannel, SoloTables
from .engine import ACTIVE, COMMITTED, Engine, Scheduler, TaskRun, WRITING, RESERVED
from .pipeline import prefix_outcome
from .rollout import RolloutConfig, RolloutProblem, RTask, RView, pad_channels, theta_table


@dataclass
class WiFetchConfig:
    b: int = 5                       # max bundle size (>= largest required fan-in)
    R: int = 32                      # rollouts per batch
    H: int = 300                     # max look-ahead (slots)
    eps_f: float = 0.2               # index-test margin
    eps_h: float = 0.02              # termination hysteresis
    q_min: float = 0.1
    eta_lam: float = 0.1             # subgradient step for lambda, relative to the running mean index of candidates
    eta_mu: float = 0.05             # subgradient step for mu (utility per Mbar-second per epoch)
    lam0: float = 0.0
    mu0: float = 0.0
    prices: bool = True              # lambda updates (False: lambda = lam0 fixed)
    memory_price: bool = True        # mu updates (False: mu = 0)
    phase1: bool = True              # continuation / termination of admitted tasks
    terminate_before_admission: str = "holding"   # Phase 2, best stand-alone gain <= 0:
                                     # 'always' (Algorithm 1 as written), 'holding' (only if the task
                                     # already holds committed views or memory; a task with nothing
                                     # loses nothing by waiting), 'never'
    channel_prediction: bool = True  # False: frozen chains (instantaneous rates)
    dependency: bool = True          # False: additive utility surrogate, per-write EDF, b = 1
    deadline_mode: str = "staged"    # 'staged' | 'batch' | 'task'
    full_set_theta: bool = False     # deadlines from the full candidate set instead of S âˆª B
    exec_mode: str = "progressive"   # engine execution mode assumed in rollouts
    pipeline_sim: bool = True
    all_or_nothing: bool = False
    demand_filter: bool = True
    eps_demand: float = 0.5          # (1 - eps)-quantile stand-alone airtimes in the demand filter
    joint_rollouts: bool = True      # False: admit on the stand-alone gain alone (index policy, E5 small instances)
    admission: str = "alg"           # 'alg' (Algorithm 1) | 'all' (admit every selected view; SEDF-SAF baseline)
    view_select: str = "solo"        # for admission='all': 'all' views or the best stand-alone bundle at zero prices
    measure_recall: bool = False     # run the joint rollout for every candidate (recall of the index)
    arrival_demand: Optional[tuple] = None   # (indices descending, cumulative airtime-rate) of the expected arrivals:
                                     # the dual price update adds the airtime per second of future arrivals whose
                                     # stand-alone index is >= lambda to the demand ratio (otherwise only bundles
                                     # already in the system count and under sustained overload the price decays to
                                     # the level of the few bundles present, not of the offered load)
    overload_rule: bool = False      # Phase 3 under overload: when the demand condition (eq. demand) fails for the
                                     # admitted labels, order tasks by readiness per airtime = û(S ∪ R) · Π q(v) /
                                     # remaining bundle airtime (q from the last joint rollout, else stand-alone), SAF
                                     # within a task; otherwise SEDF-SAF as in Algorithm 1 (Thm 3(iii): grant argmax Ψ)
    floor_mode: str = "static"       # R4e adds 'resource_aware': the floors apply while the channel (GPU) busy fraction OR the
                                     # memory occupancy (eq. mem / Mbar, window mean) is >= floor_busy_threshold.
                                     # R4d: 'static' (the optional-view floors max(lambda, lam_floor_optional) and
                                     # max(nu, nu_floor_optional) always apply) or 'slack_aware' (they apply only while the
                                     # measured busy fraction of the channel / of the shared GPU over the last
                                     # floor_window_s is >= floor_busy_threshold; otherwise optional views pay the running
                                     # price alone). The floor stands in for the saturated equilibrium price
    floor_busy_threshold: float = 0.9
    floor_window_s: float = 2.0
    floor_memory_signal: str = "occupancy"   # R4e, resource_aware only: 'occupancy' = committed memory / Mbar (window
                                     # mean, Engine.memory_occupancy); 'demand' = (committed memory + the reservations the
                                     # capacity gate refused in the epoch) / Mbar, mean over the epochs of the window — the
                                     # demand-ratio form of lambda's update. With indivisible bundles (70-114 MB in 120 MB)
                                     # the gate binds at 50-65 % occupancy, so only 'demand' sees memory saturation
    floor_exempt_first_view: bool = True     # R4c (default): for a task with an EMPTY required set that holds no view,
                                     # the first view of its bundle (SAF order) pays the running price, not the floor
                                     # below; only the views beyond it are "optional" for the floor. No effect on tasks
                                     # with a non-empty required set (every pre-R4b workload)
    lam_floor_optional: float = 0.0  # price floor charged to bundles that contain an optional view (the warm-start
                                     # equilibrium price, which includes expected future arrivals); required-only
                                     # bundles clear at the running lambda
    ci_aware: bool = True            # CI-aware readiness gain: admission (stand-alone index, admission rollouts) uses
                                     # the task's pessimistic û table (u_tab_lo), Phase 1 continuation/termination the
                                     # optimistic one (u_tab_hi); False: point estimate everywhere
    memory_gated_termination: bool = False   # E7 follow-up: terminate on the *price* only when the bundle's memory term
                                     # binds (mu * EM_B / Mbar > mem_gate_eps). With mu ~ 0 a task that fails the index
                                     # test (Phase 2) keeps waiting as a candidate instead of being terminated, and the
                                     # Phase 1 continuation test uses the unpriced gain E[u] - u_now (hopelessness) instead
                                     # of G^joint; the q_min revocations and the label-expiry rule are unchanged
    mem_gate_eps: float = 1e-6
    log_admissions: bool = False     # E7 calibration: record, for every admitted bundle, the joint-rollout q^joint of
                                     # its views and E[û(U_B)] (pessimistic and point-estimate table) at admission
    record_epochs: bool = False      # E7 overhead: record (t, active tasks, rollouts, wall-clock seconds) per epoch
    # ---- R2b: pricing GPU time (both default off; the default path is unchanged) ----
    gpu_queue_aware: bool = False    # Fix A (Section 4.6): the scheduler's g_{k,j} and h_k are inflated by the GPU queueing
                                     # delay the executor measures online (`Engine.gpu_queue_delay`, EWMA of the stage /
                                     # answer waits), so staged deadlines tighten and optional-view gains shrink when the
                                     # GPU is busy; the executor's own g, h are untouched
    gpu_price: bool = False          # Fix B: a third Lagrange price nu on GPU time: G_k(B) -= nu * E[GPU time B adds]
                                     # (g of the views that commit + the change of h), in the stand-alone index, the joint
                                     # rollouts (admission and Phase 1) alike; nu follows the projected subgradient of
                                     # lambda on the GPU demand ratio of the window, warm-started at nu0; a bundle with an
                                     # optional view pays max(nu, nu_floor_optional) (the GPU analogue of lam_floor_optional)
    nu0: float = 0.0
    eta_nu: float = 0.1              # step relative to the running mean GPU index (utility per GPU-second) of candidates
    nu_floor_optional: float = 0.0
    # ---- R3c: bounded memory price (default off) ----
    memory_price_bounded: bool = True    # DEFAULT since 2026-11-08 (R3c; the tables archived in sim/results/pre_bounded_mu/
                                     # and the E4c/E5/E7 numbers quoted before "R3c" in the README were produced with
                                     # False). mu takes lambda's form: a projected subgradient on the bounded demand ratio
                                     # D_mem / (Mbar * window): the memory-time that the non-negative-gain bundles (admitted
                                     # + admissible candidates) would hold up to their label deadlines, over the memory-time
                                     # the capacity offers in the tightest window; mu decays when the memory idles. Step
                                     # eta_mu_bounded x the running mean memory index (utility per Mbar-second) of the
                                     # candidates; warm start mu0 (real_workload.warm_start_memory_price). The default
                                     # rule (False) is eta_mu * (min((committed + refused reservations) / Mbar, 3) - 1)
    eta_mu_bounded: float = 0.1
    # ---- R3b: value-aware SEDF-SAF baseline (admission='all' only; default off) ----
    value_aware_edf: bool = False    # the admit-all loop reserves tasks in decreasing value û(S ∪ P ∪ R) (so the memory
                                     # gate is value-aware), the label order breaks equal labels by value, and while the
                                     # demand test over the admitted labels fails the lowest-value admitted task is
                                     # terminated (a cheap value-aware admission without prices)
    seed: int = 0
    name: str = "WiFetch"


class WiFetch(Scheduler):
    def __init__(self, cfg: WiFetchConfig = WiFetchConfig()):
        self.cfg = cfg
        self.name = cfg.name
        self.A: List[int] = []
        self.lam = cfg.lam0
        self.mu = cfg.mu0 if cfg.memory_price else 0.0
        self.rng = np.random.default_rng([cfg.seed, 7])
        self.models: Dict[int, MarkovChannel] = {}
        self.solo: Dict[int, SoloTables] = {}
        self.n_rollouts = 0
        self.n_admitted = 0
        self.n_rejected_index = 0
        self.n_rejected_joint = 0
        self.n_rejected_reserve = 0
        self.n_rejected_demand = 0
        self.n_term_p1 = 0
        self.n_term_p2 = 0
        self.n_revoked_p1 = 0
        # termination / rejection split (E7 follow-up): (a) index below the price at admission, (b) q^joint < q_min at
        # admission (a deferral, not a termination), (c) negative continuation gain in Phase 1, (d) q^joint < q_min in
        # Phase 1 for an in-flight write (the task's last admitted view), (e) staged-label expiry of a required view
        self.n_term_p2_index = 0
        self.n_term_p2_noeval = 0
        self.n_rej_joint_qmin = 0
        self.n_rej_joint_gain = 0
        self.n_rej_joint_other = 0
        self.n_term_p1_gain = 0
        self.n_term_p1_qmin = 0
        self.n_term_p1_expired = 0
        self.n_waits_gated = 0          # price-only failures left waiting under memory_gated_termination
        self.n_p1_gain_gated = 0        # Phase 1 terminations avoided because only the price made G negative
        self.recall_records: List[Tuple[float, float, float, float]] = []   # (index, lam, Gjoint, Gsolo)
        self.lam_trace: List[float] = []
        self.mu_trace: List[float] = []
        self.epoch_time = 0.0
        self.admission_log: List[dict] = []
        self.epoch_records: List[Tuple[float, int, int, float]] = []
        self._sched_utab: Dict[int, np.ndarray] = {}
        self._index_scale: Optional[float] = None      # running mean of candidate indices (price step scale)
        # R2b
        self.nu = cfg.nu0 if cfg.gpu_price else 0.0
        self.nu_trace: List[float] = []
        self.qd = 0.0                                  # GPU queueing delay the scheduler currently adds to g and h
        self.qd_trace: List[float] = []
        self._gpu_index_scale: Optional[float] = None
        self._pending_gpu: List[Tuple[float, float]] = []
        self._mem_index_scale: Optional[float] = None     # R3c
        self._pending_memtime: List[Tuple[float, float]] = []
        self._floor_on = True                             # R4d: airtime floor active this epoch
        self._gpu_floor_on = True                         # R4d: GPU floor active this epoch
        self._floor_epochs = 0
        self._floor_on_epochs = 0
        self._mem_demand_hist: List[Tuple[float, float]] = []   # R4e: (t, memory demand ratio) per epoch

    # ------------------------------------------------------------------ scheduler-side g, h (R2b Fix A)
    def _g(self, tr: TaskRun, n: int) -> np.ndarray:
        g = tr.g_positions(n)
        return g + self.qd if self.qd > 0.0 else g

    def _htab(self, tr: TaskRun) -> np.ndarray:
        return tr.h_tab + self.qd if self.qd > 0.0 else tr.h_tab

    def _h_of(self, tr: TaskRun):
        if self.qd > 0.0:
            qd, h_of = self.qd, tr.task.h_of
            return lambda n: h_of(n) + qd
        return tr.task.h_of

    # ------------------------------------------------------------------ setup
    def on_start(self, eng: Engine):
        c = self.cfg
        for s, ch in eng.channels.items():
            m = ch if c.channel_prediction else ch.frozen()
            self.models[s] = m
            beta = float(min(ch.rates)) * eng.delta / 8.0
            self.solo[s] = SoloTables(m, c.H, beta)
        self.mbar = eng.inst.mbar if math.isfinite(eng.inst.mbar) else 1.0
        self.b = 1 if not c.dependency else c.b

    def _utab(self, tr: TaskRun, mode: str = "pess") -> np.ndarray:
        """Utility table the scheduler reasons with: 'pess' (admission: pessimistic û), 'opt' (Phase 1
        continuation: optimistic û) when ci_aware, else the point estimate; additive surrogate without
        task dependency."""
        if self.cfg.dependency:
            if not self.cfg.ci_aware:
                return tr.u_tab
            return tr.u_tab_lo if mode == "pess" else tr.u_tab_hi
        tid = tr.task.tid
        if tid not in self._sched_utab:
            m = tr.m
            per = tr.ut.max_value() / m
            self._sched_utab[tid] = np.array([per * bin(mk).count("1") for mk in range(1 << m)])
        return self._sched_utab[tid]

    def _theta_tab(self, tr: TaskRun, n_total: int) -> np.ndarray:
        c = self.cfg
        task = tr.task
        g = self._g(tr, max(n_total, task.m))
        h_of = self._h_of(tr)
        if c.full_set_theta:
            full = theta_table(task.deadline, g, h_of, task.m, c.deadline_mode)
            tab = np.full((n_total + 1, max(n_total, 1)), -np.inf)
            tab[1:, :n_total] = full[task.m, :n_total]
            return tab
        return theta_table(task.deadline, g, h_of, n_total, c.deadline_mode)

    # ------------------------------------------------------------------ stand-alone estimates
    def _view_solo(self, eng: Engine, tr: TaskRun, vid: int):
        v = tr.view[vid]
        x = eng.state_now(v.source)
        rem = tr.remaining.get(vid, v.size)
        st = self.solo[v.source]
        air = st.expected_slots(x, rem) * eng.delta
        return x, rem, air, st

    def solo_evaluate(self, eng: Engine, tr: TaskRun, lam: float, mu: float, b: Optional[int] = None):
        """Best bundle B âŠ† P_k by the stand-alone index (eq. index). Returns a dict with
        vids, index, G_solo, EA, Eu, EM, thetas; or None if nothing is evaluable."""
        c = self.cfg
        b = self.b if b is None else b
        t = eng.t
        pend = list(tr.P)
        p = len(pend)
        if p == 0:
            return None
        task = tr.task
        D = task.deadline
        u_tab = self._utab(tr)
        known_tau, known_bits = tr.known_arrays()
        c0 = len(known_tau)
        h_tab = self._htab(tr)
        h_of = self._h_of(tr)
        # answer-now outcome
        o_now = prefix_outcome(known_tau[None, :], known_bits[None, :], self._g(tr, c0), h_tab, u_tab, D,
                               c.exec_mode, t_min=np.array([t]))
        u_now = float(o_now["u"][0]) if o_now["nstar"][0] > 0 else 0.0
        T_now = float(o_now["T_ans"][0]) if o_now["nstar"][0] > 0 else t
        n_cons = tr.consumed_count(t)
        raw_now = sum(tr.view[v].size for v in tr.S if tr.slot[v] == COMMITTED)
        hold_exist = task.kappa_st * n_cons + task.m_ws + raw_now
        # per pending view
        xs, rems, airs, tabs = [], [], [], []
        for vid in pend:
            x, rem, air, st = self._view_solo(eng, tr, vid)
            xs.append(x); rems.append(rem); airs.append(air); tabs.append(st)
        airs = np.array(airs); rems = np.array(rems)
        sizes = np.array([tr.view[v].size for v in pend])
        bits = np.array([tr.bit[v] for v in pend], dtype=np.int64)
        req_mask = 0
        for i, vid in enumerate(pend):
            if tr.ut.is_required(vid) and c.dependency:
                req_mask |= 1 << i
        tau_hat = t + airs
        nC = 1 << p
        Cm = np.arange(nC)
        inC = ((Cm[:, None] >> np.arange(p)[None, :]) & 1).astype(float)          # (nC, p)
        g_all = self._g(tr, c0 + p)
        if c.pipeline_sim:
            taus = np.concatenate([np.tile(known_tau, (nC, 1)), np.where(inC > 0, tau_hat[None, :], np.inf)], axis=1)
            bts = np.concatenate([np.tile(known_bits, (nC, 1)), np.tile(bits, (nC, 1))], axis=1)
            o = prefix_outcome(taus, bts, g_all, h_tab, u_tab, D, c.exec_mode, t_min=np.full(nC, t))
            u_pipe = o["u"]
            T_ans = np.minimum(o["T_ans"], D)
            st_end = o["stage_end"][:, c0:]
            used = o["used"][:, c0:]
        else:
            kmask = int(np.bitwise_or.reduce(known_bits)) if c0 else 0
            cmask = (inC.astype(np.int64) * bits[None, :]).sum(axis=1)
            u_pipe = u_tab[kmask | cmask]
            T_ans = np.minimum(np.where(inC.sum(1) > 0, np.max(np.where(inC > 0, tau_hat[None, :], -np.inf), axis=1), T_now)
                               + g_all[min(c0, len(g_all) - 1)] + h_of(c0 + 1), D)
            st_end = np.where(inC > 0, tau_hat[None, :] + g_all[min(c0, len(g_all) - 1)], np.inf)
            used = inC > 0
        rel = np.where(inC > 0, np.where(used, st_end, T_ans[:, None]), 0.0)
        vecC = (sizes[None, :] * np.maximum(rel - t, 0.0) * (inC > 0)).sum(axis=1)
        vecC += hold_exist * np.maximum(T_ans - T_now, 0.0)
        vecC += task.kappa_st * (np.where(used & (inC > 0), np.maximum(T_ans[:, None] - st_end, 0.0), 0.0)).sum(axis=1)
        best = None
        records = []
        for B in range(1, nC):
            nb = bin(B).count("1")
            if nb > b or (B & req_mask) != req_mask:
                continue
            idx = [i for i in range(p) if B >> i & 1]
            order = sorted(idx, key=lambda i: airs[i])                       # SAF within the bundle
            n = c0 + nb
            th_tab = self._theta_tab(tr, n)
            th = np.empty(p)
            q = np.zeros(p)
            for r_, i in enumerate(order):
                th[i] = th_tab[n, c0 + r_]
                nsl = int(math.floor((th[i] - t) / eng.delta + 1e-9))
                q[i] = float(tabs[i].q(nsl, xs[i], rems[i])) if nsl >= 0 else 0.0
            inB = np.array([(B >> i) & 1 for i in range(p)], dtype=float)
            qc = np.clip(q, 1e-12, 1 - 1e-12)
            logP = inC @ (np.log(qc) * inB) + ((1.0 - inC) * inB[None, :]) @ np.log(1 - qc)
            valid = ((Cm & ~B) == 0)
            P = np.where(valid, np.exp(logP), 0.0)
            if c.all_or_nothing:
                Eu = P[B] * u_pipe[B] + (1.0 - P[B]) * u_now
            else:
                Eu = float(P @ u_pipe)
            slack = np.maximum(th - t, 0.0)
            fail_air = np.minimum(airs, slack)
            EA = float((inB * (q * airs + (1 - q) * fail_air)).sum())
            EM = float(P @ vecC) + float((inB * (1 - q) * sizes * (fail_air + eng.inst.delta_g)).sum())
            if EA <= 0:
                continue
            has_optional = any(not tr.ut.is_required(pend[i]) for i in idx)
            # R4c: a task with an EMPTY required set that holds no view yet is admitted by its first view; that view
            # (the first in SAF order) pays the running price like a required view, only the views beyond it pay the
            # optional-view floor. The price is blended over the bundle's expected airtime / GPU time. Tasks with a
            # non-empty required set are unaffected.
            exempt_first = (c.floor_exempt_first_view and has_optional and c.dependency and tr.ut.required_mask == 0
                            and not tr.S and not tr.R)
            i0 = order[0]
            # R2b Fix B: expected GPU time the bundle adds = g of every view that commits (at its SAF position) plus
            # the answer step it brings about (the whole h if the task holds nothing yet, else the change of h)
            EG = 0.0
            nu_used = 0.0
            if c.gpu_price:
                EG = float(sum(q[i] * g_all[min(c0 + r_, len(g_all) - 1)] for r_, i in enumerate(order)))
                EG += h_of(n) - (h_of(c0) if c0 > 0 else 0.0)
                nu_used = max(self.nu, c.nu_floor_optional) if (has_optional and c.dependency and self._gpu_floor_on) else self.nu
                if exempt_first and EG > 0:
                    eg0 = q[i0] * g_all[min(c0, len(g_all) - 1)] + h_of(c0 + 1)
                    eg0 = min(eg0, EG)
                    nu_used = (self.nu * eg0 + nu_used * (EG - eg0)) / EG
            num = Eu - u_now - mu * EM / self.mbar - nu_used * EG
            I = num / EA
            lam_used = max(lam, c.lam_floor_optional) if (has_optional and c.dependency and self._floor_on) else lam
            if exempt_first:
                ea0 = float(q[i0] * airs[i0] + (1 - q[i0]) * fail_air[i0])
                lam_used = (lam * ea0 + lam_used * (EA - ea0)) / EA
            Gs = num - lam_used * EA
            rec = dict(vids=[pend[i] for i in order], index=I, G=Gs, EA=EA, Eu=Eu, EM=EM, q=q[order].tolist(),
                       thetas=[th[i] for i in order], mask=B, u_now=u_now, lam_used=lam_used, EG=EG,
                       gpu_index=((Eu - u_now) / EG if EG > 0 else 0.0))
            records.append(rec)
            if best is None or (I, Gs) > (best["index"], best["G"]):
                best = rec
        return best

    # ------------------------------------------------------------------ joint rollouts
    def _build_problem(self, eng: Engine, bundles: Dict[int, List[int]], lam: float, mu: float,
                       utab_mode: str = "pess") -> Optional[RolloutProblem]:
        c = self.cfg
        t = eng.t
        srcs: Dict[int, int] = {}
        views: List[RView] = []
        tasks: List[RTask] = []
        tmax = t
        for ti, (tid, vids) in enumerate(bundles.items()):
            tr = eng.runs[tid]
            task = tr.task
            known_tau, known_bits = tr.known_arrays()
            c0 = len(known_tau)
            n_total = c0 + len(vids)
            u_tab = self._utab(tr, utab_mode)
            h_tab = self._htab(tr)
            o_now = prefix_outcome(known_tau[None, :], known_bits[None, :], self._g(tr, c0), h_tab, u_tab,
                                   task.deadline, c.exec_mode, t_min=np.array([t]))
            u_now = float(o_now["u"][0]) if o_now["nstar"][0] > 0 else 0.0
            T_now = float(o_now["T_ans"][0]) if o_now["nstar"][0] > 0 else t
            th_tab = self._theta_tab(tr, n_total)
            tmax = max(tmax, float(np.max(th_tab[n_total, :n_total])) if n_total else t)
            rt = RTask(tid=tid, D=task.deadline, g=self._g(tr, n_total), h_tab=h_tab, u_tab=u_tab,
                       known_tau=known_tau, known_bits=known_bits, theta_tab=th_tab,
                       kappa=task.kappa_st, m_ws=task.m_ws, n_consumed_now=tr.consumed_count(t),
                       raw_now=sum(tr.view[v].size for v in tr.S if tr.slot[v] == COMMITTED),
                       T_now=T_now, u_now=u_now, exec_mode=c.exec_mode)
            tasks.append(rt)
            for vid in vids:
                v = tr.view[vid]
                if v.source not in srcs:
                    srcs[v.source] = len(srcs)
                views.append(RView(vid=vid, ti=ti, src=srcs[v.source], rem=tr.remaining.get(vid, v.size),
                                   size=v.size, required=(tr.ut.is_required(vid) and c.dependency), bit=tr.bit[vid]))
        if not views:
            return None
        chans = [self.models[s] for s in srcs]
        rate_tab, cumP = pad_channels(chans)
        state0 = np.array([eng.state_now(s) for s in srcs], dtype=np.int64)
        H = int(min(c.H, max(1, math.ceil((tmax - t) / eng.delta) + 1)))
        rc = RolloutConfig(R=c.R, H=H, delta=eng.delta, delta_g=eng.inst.delta_g, lam=lam, mu=mu / self.mbar,
                           pipeline_sim=c.pipeline_sim, all_or_nothing=c.all_or_nothing, carry_over=eng.carry_over,
                           kill_on_required_loss=c.dependency)
        return RolloutProblem(t, views, tasks, rate_tab, cumP, state0, rc)

    def _rollout(self, eng: Engine, bundles: Dict[int, List[int]], lam=None, mu=None, utab_mode: str = "pess"):
        lam = self.lam if lam is None else lam
        mu = self.mu if mu is None else mu
        prob = self._build_problem(eng, bundles, lam, mu, utab_mode)
        if prob is None:
            return None, None
        res = prob.run(self.rng)
        self.n_rollouts += 1
        if self.cfg.gpu_price:
            # R2b Fix B: charge the GPU time the bundle adds on the sample paths: g at the position of every view that
            # commits plus the answer step it brings about; bundles with an optional view pay the floor
            res.EG = {}
            for ti, tk in enumerate(prob.tasks):
                cols = np.array(tk.cols, dtype=np.int64)
                if len(cols) == 0 or ti not in res.G:
                    continue
                n_known = len(tk.known_tau)
                committed = np.isfinite(res.commit[:, cols])                      # (R, n_new)
                order = np.argsort(res.commit[:, cols], axis=1)                    # commit order per path
                ranks = np.empty_like(order)
                np.put_along_axis(ranks, order, np.arange(len(cols))[None, :].repeat(committed.shape[0], 0), axis=1)
                gpos = np.array([tk.g[min(n_known + r, len(tk.g) - 1)] for r in range(len(cols))])
                gt = (committed * gpos[ranks]).sum(axis=1)
                n_tot = n_known + committed.sum(axis=1)
                tr = eng.runs[tk.tid]
                h_of = self._h_of(tr)
                h_add = np.array([h_of(int(n)) - (h_of(n_known) if n_known > 0 else 0.0) if n > n_known else 0.0 for n in n_tot])
                EG = float((gt + h_add).mean())
                has_optional = any(not prob.views[j].required for j in cols)
                nu_used = (max(self.nu, self.cfg.nu_floor_optional) if (has_optional and self.cfg.dependency and self._gpu_floor_on)
                           else self.nu)
                if (self.cfg.floor_exempt_first_view and has_optional and tr.ut.required_mask == 0 and n_known == 0
                        and len(cols) == 1):
                    nu_used = self.nu        # R4c: the single first view of a task with no required set is its admission
                res.EG[ti] = EG
                res.G[ti] = res.G[ti] - nu_used * EG
        return prob, res

    # ------------------------------------------------------------------ demand filter
    def demand_ok(self, eng: Engine, bundles: Dict[int, List[int]]) -> bool:
        """Demand condition (eq. demand) over the tasks of `bundles`, all released now, with
        (1 - eps_demand)-quantile stand-alone airtimes (slots) and bundle-dependent staged deadlines."""
        t = eng.t
        items = []
        for tid, vids in bundles.items():
            tr = eng.runs[tid]
            c0 = len(tr.S)
            n = c0 + len(vids)
            th_tab = self._theta_tab(tr, n)
            p = []
            for vid in vids:
                x, rem, _, st = self._view_solo(eng, tr, vid)
                if st.ch.S == 1:
                    p.append(rem / st.ch.rates[0])          # constant rate: exact airtime
                else:
                    p.append(st.airtime_quantile(x, rem, 1.0 - self.cfg.eps_demand) * eng.delta)
            p.sort()
            th = sorted(th_tab[n, c0:n].tolist())
            items.append((p, th))
        t2s = sorted({x for _, th in items for x in th})
        for t2 in t2s:
            demand = 0.0
            for p, th in items:
                k = sum(1 for x in th if x <= t2 + 1e-12)
                demand += sum(p[:k])
            if demand > max(t2 - t, 0.0) + 1e-9:
                return False
        return True

    # ------------------------------------------------------------------ epoch
    def on_arrival(self, eng: Engine, tr: TaskRun):
        pass

    def epoch(self, eng: Engine):
        t0 = time.perf_counter()
        c = self.cfg
        t = eng.t
        n_roll0 = self.n_rollouts
        n_active = sum(1 for tr in eng.runs.values() if tr.phase == ACTIVE) if c.record_epochs else 0
        if c.gpu_queue_aware:
            self.qd = float(eng.gpu_queue_delay)
            self.qd_trace.append(self.qd)
        if c.floor_mode in ("slack_aware", "resource_aware"):
            ch, gp = eng.busy_fraction(c.floor_window_s)
            b = c.floor_busy_threshold
            gp_hot = (gp >= b) if gp == gp else False
            if c.floor_mode == "resource_aware":
                # R4e: the floor stands in for the saturated price of whatever an optional view would occupy: charge it
                # while the channel (resp. the GPU) OR the GPU memory is saturated over the window
                if c.floor_memory_signal == "demand":
                    hist = [r for (tt, r) in self._mem_demand_hist if tt >= t - c.floor_window_s]
                    mem_hot = bool(hist) and float(np.mean(hist)) >= b
                else:
                    mem_hot = eng.memory_occupancy(c.floor_window_s) >= b
                self._floor_on = ch >= b or mem_hot
                self._gpu_floor_on = gp_hot or mem_hot
            else:
                self._floor_on = ch >= b
                self._gpu_floor_on = gp_hot
            self._floor_epochs += 1
            self._floor_on_epochs += int(self._floor_on)
        # housekeeping: tasks that are no longer ACTIVE leave A; staged abandonment of expired labels
        self.A = [tid for tid in self.A if eng.runs[tid].phase == ACTIVE]
        self._abandon_expired(eng)
        # ---------------- Phase 1
        self._phase1(eng)
        # ---------------- Phase 2
        if c.admission == "all":
            self._admit_all(eng)
        else:
            self._phase2(eng)
        # tasks with nothing left to request answer now
        for tr in eng.active_runs():
            if not tr.R and not tr.P:
                eng.terminate(tr, "complete")
                if tr.task.tid in self.A:
                    self.A.remove(tr.task.tid)
        if c.floor_mode == "resource_aware" and c.floor_memory_signal == "demand" and math.isfinite(eng.inst.mbar):
            ratio = (eng.memory_committed() + getattr(self, "_pending_mem", 0.0)) / eng.inst.mbar
            self._mem_demand_hist.append((t, ratio))
            if len(self._mem_demand_hist) > 4096:
                self._mem_demand_hist = self._mem_demand_hist[-2048:]
        # ---------------- prices
        if c.prices or c.memory_price:
            self._update_prices(eng)
        self.lam_trace.append(self.lam)
        self.mu_trace.append(self.mu)
        if c.gpu_price:
            self.nu_trace.append(self.nu)
        dt = time.perf_counter() - t0
        self.epoch_time += dt
        if c.record_epochs:
            self.epoch_records.append((t, n_active, self.n_rollouts - n_roll0, dt))

    def _abandon_expired(self, eng: Engine):
        """Revoke admitted views whose current label deadline has passed (the executor would
        not be able to use them: staged-deadline abandonment, as in the rollouts)."""
        t = eng.t
        for tid in list(self.A):
            tr = eng.runs[tid]
            if not tr.R:
                continue
            labels = self._labels(eng, tr)
            expired = [vid for vid, (th, _, _) in labels.items() if th < t - 1e-9]
            if expired:
                eng.revoke(tr, expired, "expired")
                self.n_revoked_p1 += len(expired)
                if self.cfg.dependency and any(tr.ut.is_required(v) for v in expired):
                    # a required view can no longer arrive: nothing further can help
                    eng.terminate(tr, "p1_expired" if self.cfg.phase1 else "expired")
                    self.n_term_p1_expired += 1
                    self.A.remove(tid)

    def _phase1(self, eng: Engine):
        c = self.cfg
        if not self.A:
            return
        # bookkeeping first
        for tid in list(self.A):
            tr = eng.runs[tid]
            if not tr.R and not tr.P:
                eng.terminate(tr, "complete")
                self.A.remove(tid)
            elif not tr.R:
                self.A.remove(tid)        # stays ACTIVE, competes for its next bundle
                tr.admitted = False
        if not c.phase1 or not self.A:
            return
        bundles = {tid: list(eng.runs[tid].R) for tid in self.A}
        prob, res = self._rollout(eng, bundles, utab_mode="opt")
        if res is None:
            return
        qv = {v.vid: res.q[j] for j, v in enumerate(prob.views)}
        self._last_q = dict(qv)
        pruned = False
        for tid in list(self.A):
            tr = eng.runs[tid]
            low = [vid for vid in tr.R if qv[vid] < c.q_min]
            if low:
                eng.revoke(tr, low, "phase1")
                self.n_revoked_p1 += len(low)
                pruned = True
        if pruned:
            bundles = {tid: list(eng.runs[tid].R) for tid in self.A if eng.runs[tid].R}
            for tid in list(self.A):
                if not eng.runs[tid].R:
                    eng.terminate(eng.runs[tid], "p1_qmin")
                    self.n_term_p1 += 1
                    self.n_term_p1_qmin += 1
                    self.A.remove(tid)
            if bundles:
                prob, res = self._rollout(eng, bundles, utab_mode="opt")
            else:
                return
        if res is None:
            return
        for ti, rt in enumerate(prob.tasks):
            if rt.tid not in self.A:
                continue
            G = res.G.get(ti, 0.0)
            if c.memory_gated_termination and self.mu * res.EM.get(ti, 0.0) / self.mbar <= c.mem_gate_eps:
                # memory not binding: only hopelessness (the unpriced continuation gain) terminates
                Gt = res.Eu.get(ti, 0.0) - rt.u_now
                if G <= -c.eps_h and Gt > -c.eps_h:
                    self.n_p1_gain_gated += 1
            else:
                Gt = G
            if Gt <= -c.eps_h:
                eng.terminate(eng.runs[rt.tid], "p1_gain")
                self.n_term_p1 += 1
                self.n_term_p1_gain += 1
                self.A.remove(rt.tid)

    def _task_value(self, tr: TaskRun) -> float:
        """û of the task's planned set S ∪ R ∪ P (point estimate, value multiplier included) — R3b."""
        mask = 0
        for v in tr.S + tr.R + tr.P:
            mask |= tr.bit[v]
        return float(tr.u_tab[mask])

    def _value_drop(self, eng: Engine):
        """R3b: while the demand condition fails for the admitted labels, terminate the lowest-value admitted task."""
        while True:
            bundles = {tid: list(eng.runs[tid].R) for tid in self.A
                       if eng.runs[tid].phase == ACTIVE and eng.runs[tid].R}
            if len(bundles) < 2 or self.demand_ok(eng, bundles):
                return
            worst = min(bundles, key=lambda tid: (self._task_value(eng.runs[tid]), tid))
            eng.terminate(eng.runs[worst], "p2_value_drop")
            self.n_term_p2 += 1
            self.A.remove(worst)

    def _admit_all(self, eng: Engine):
        """Baseline admission: reserve every selected candidate view of every ACTIVE task
        (retry while capacity is short); no rollouts, no prices."""
        runs = eng.active_runs()
        if self.cfg.value_aware_edf:
            runs = sorted(runs, key=lambda tr: (-self._task_value(tr), tr.task.tid))
        for tr in runs:
            if tr.task.tid in self.A or not tr.P:
                continue
            if self.cfg.view_select == "solo" and not tr.S and not tr.R:
                best = self.solo_evaluate(eng, tr, 0.0, 0.0, b=tr.m)
                if best is None or best["G"] <= 0:
                    eng.terminate(tr, "phase2")
                    self.n_term_p2 += 1
                    continue
                sel = best["vids"]
                drop = [v for v in tr.P if v not in sel]
                tr.P = [v for v in tr.P if v in sel]
                if not tr.P:
                    continue
            if eng.reserve(tr, list(tr.P)):
                self.A.append(tr.task.tid)
                tr.admitted = True
                self.n_admitted += 1
            else:
                self.n_rejected_reserve += 1
        if self.cfg.value_aware_edf:
            self._value_drop(eng)

    def _phase2(self, eng: Engine):
        c = self.cfg
        t = eng.t
        cands = []
        for tr in eng.active_runs():
            if tr.task.tid in self.A or not tr.P:
                continue
            best = self.solo_evaluate(eng, tr, self.lam, self.mu)
            if best is None:
                # no evaluable bundle (e.g. b < required fan-in): the task cannot be served
                eng.terminate(tr, "p2_noeval")
                self.n_term_p2 += 1
                self.n_term_p2_noeval += 1
                continue
            cands.append((best["index"], tr, best))
            if best["index"] > 0:
                self._index_scale = best["index"] if self._index_scale is None else 0.9 * self._index_scale + 0.1 * best["index"]
            if c.gpu_price and best.get("gpu_index", 0.0) > 0:
                gi = best["gpu_index"]
                self._gpu_index_scale = gi if self._gpu_index_scale is None else 0.9 * self._gpu_index_scale + 0.1 * gi
            if c.memory_price_bounded and best["EM"] > 0 and best["Eu"] - best["u_now"] > 0:
                mi = (best["Eu"] - best["u_now"]) / (best["EM"] / self.mbar)      # utility per Mbar-second
                self._mem_index_scale = mi if self._mem_index_scale is None else 0.9 * self._mem_index_scale + 0.1 * mi
        cands.sort(key=lambda x: -x[0])
        self._pending_demand = []
        self._pending_gpu = []
        self._pending_memtime = []
        self._pending_mem = 0.0
        for I, tr, best in cands:
            if tr.phase != ACTIVE:
                continue
            B = best["vids"]
            # Stand-alone gain <= 0 is Ĩ <= λ; the margin band (1 - eps_f) λ <= Ĩ <= λ still goes to the
            # joint rollouts (the solo proxy can underestimate a bundle's joint gain). Below the band the
            # task is terminated (Algorithm 1) or waits, depending on `terminate_before_admission`.
            passes = I >= (1.0 - c.eps_f) * best.get("lam_used", self.lam) and (best["G"] > 0 or c.eps_f > 0)
            if not passes:
                self.n_rejected_index += 1
                if c.measure_recall:
                    bundles = {tid: list(eng.runs[tid].R) for tid in self.A}
                    bundles[tr.task.tid] = B
                    prob, res = self._rollout(eng, bundles)
                    ti_new = [i for i, rt in enumerate(prob.tasks) if rt.tid == tr.task.tid][0]
                    self.recall_records.append((I, self.lam, res.G[ti_new], best["G"]))
                tba = c.terminate_before_admission
                if tba == "always" or (tba == "holding" and (tr.S or tr.reserved_any)):
                    if c.memory_gated_termination and self.mu * best["EM"] / self.mbar <= c.mem_gate_eps:
                        # the price alone rejects it and it holds no binding memory: it waits as a candidate
                        self.n_waits_gated += 1
                    else:
                        eng.terminate(tr, "p2_index")
                        self.n_term_p2 += 1
                        self.n_term_p2_index += 1
                continue
            if best["G"] > 0:
                self._pending_demand.append((best["EA"], best["thetas"][-1]))
                if c.gpu_price:
                    self._pending_gpu.append((best.get("EG", 0.0), best["thetas"][-1]))
                if c.memory_price_bounded:
                    self._pending_memtime.append((best["EM"], best["thetas"][-1]))
            if not eng.can_reserve(tr, B):
                self.n_rejected_reserve += 1
                self._pending_mem += eng.reservation_need(tr, B)
                continue
            bundles = {tid: list(eng.runs[tid].R) for tid in self.A}
            bundles[tr.task.tid] = B
            demand_fail = c.demand_filter and not self.demand_ok(eng, bundles)
            if demand_fail:
                self.n_rejected_demand += 1
                if not c.measure_recall:
                    continue
            if not c.joint_rollouts:
                if best["G"] > 0 and not demand_fail and eng.reserve(tr, B):
                    self.A.append(tr.task.tid)
                    tr.admitted = True
                    self.n_admitted += 1
                    self._pending_demand.pop()
                    if c.gpu_price:
                        self._pending_gpu.pop()
                    if c.memory_price_bounded:
                        self._pending_memtime.pop()
                continue
            prob, res = self._rollout(eng, bundles)
            ti_new = [i for i, rt in enumerate(prob.tasks) if rt.tid == tr.task.tid][0]
            G = res.G[ti_new]
            if c.measure_recall:
                self.recall_records.append((I, self.lam, G, best["G"]))
                if demand_fail:
                    continue
            ok = G >= 0
            if not ok:
                self.n_rej_joint_gain += 1
            else:
                qv = res.q
                if np.any(qv < c.q_min - 1e-12):
                    ok = False
                    self.n_rej_joint_qmin += 1
                else:
                    for i, rt in enumerate(prob.tasks):
                        if i != ti_new and res.G.get(i, 0.0) < 0:
                            ok = False
                            self.n_rej_joint_other += 1
                            break
            if not ok:
                self.n_rejected_joint += 1
                continue
            if eng.reserve(tr, B):
                self.A.append(tr.task.tid)
                tr.admitted = True
                self.n_admitted += 1
                if best["G"] > 0:
                    self._pending_demand.pop()
                    if c.gpu_price:
                        self._pending_gpu.pop()
                    if c.memory_price_bounded:
                        self._pending_memtime.pop()
                if c.log_admissions:
                    self._log_admission(eng, tr, B, prob, res, ti_new, best)
            else:
                self.n_rejected_reserve += 1

    def _log_admission(self, eng: Engine, tr: TaskRun, B: List[int], prob: RolloutProblem, res, ti: int, best: dict):
        """E7 calibration record of an admission: per view q^joint, the rollouts' E[û(U_B)] with the table the
        scheduler used (pessimistic when ci_aware) and with the point-estimate table on the same sample paths,
        and the rollouts' probability of an on-time answer with >= 1 view."""
        qv = {prob.views[j].vid: float(res.q[j]) for j in range(len(prob.views))}
        tk = prob.tasks[ti]
        cols = np.array(tk.cols, dtype=np.int64)
        new_tau = res.commit[:, cols]
        R = new_tau.shape[0]
        new_bits = np.array([prob.views[j].bit for j in cols], dtype=np.int64)
        taus = np.concatenate([np.tile(tk.known_tau, (R, 1)), new_tau], axis=1)
        bits = np.concatenate([np.tile(tk.known_bits, (R, 1)), np.tile(new_bits, (R, 1))], axis=1)
        o = prefix_outcome(taus, bits, tk.g, tk.h_tab, tr.u_tab, tk.D, tk.exec_mode)
        self.admission_log.append(dict(
            t=eng.t, tid=tr.task.tid, vids=list(B), q=[qv[v] for v in B],
            required=[bool(tr.ut.is_required(v)) for v in B],
            eu_pess=float(res.Eu[ti]), eu_point=float(o["u"].mean()), p_timely=float((o["nstar"] > 0).mean()),
            u_now=float(tk.u_now), EA=float(res.EA[ti]), G=float(res.G[ti]), lam=self.lam,
            bundle_no=tr.n_bundles, n_known=int(len(tk.known_tau)), index=float(best["index"])))

    def _update_prices(self, eng: Engine):
        c = self.cfg
        t = eng.t
        if c.prices:
            # airtime demanded by non-negative-gain bundles over the airtime available: the
            # tightest window max_{t2} demand(theta <= t2) / (t2 - t), as in the demand condition
            items = list(getattr(self, "_pending_demand", []))     # (airtime, deadline) of unadmitted positive-gain bundles
            for tid in self.A:
                tr = eng.runs[tid]
                n = tr.n_planned
                if not tr.R:
                    continue
                th = self._theta_tab(tr, n)[n, len(tr.S):n]
                airs = sorted(tr.remaining[vid] / self.models[tr.view[vid].source].mean_rate() for vid in tr.R)
                for a, x in zip(airs, sorted(th.tolist())):
                    items.append((a, x))
            # expected airtime per second of future arrivals that are willing to pay the current price
            fut = 0.0
            if c.arrival_demand is not None:
                idx_desc, cum_rate = c.arrival_demand
                k = int(np.searchsorted(-np.asarray(idx_desc), -self.lam, side="right"))   # indices >= lambda
                fut = float(cum_rate[k - 1]) if k > 0 else 0.0
            ratio = fut
            if items:
                items.sort(key=lambda z: z[1])
                cum = 0.0
                for a, x in items:
                    cum += a
                    if x > t:
                        ratio = max(ratio, cum / (x - t) + fut)
                    else:
                        ratio = max(ratio, 5.0)
            scale = self._index_scale if self._index_scale else 0.0
            self.lam = max(0.0, self.lam + c.eta_lam * scale * (min(ratio, 5.0) - 1.0))
        if c.memory_price and math.isfinite(eng.inst.mbar) and c.memory_price_bounded:
            # R3c: lambda's form for mu. Memory-time demanded up to each label deadline x by the non-negative-gain
            # bundles — the admitted tasks' held memory (eq. (mem) plus the model state their pending views will need)
            # until their last label, and the admissible candidates' future memory increment EM — over the memory-time
            # Mbar * (x - t) the capacity offers in the window; bounded at 5 like lambda's ratio
            items = list(getattr(self, "_pending_memtime", []))
            for tid in self.A:
                tr = eng.runs[tid]
                if not tr.R:
                    continue
                n = tr.n_planned
                x = float(np.max(self._theta_tab(tr, n)[n, len(tr.S):n]))
                held = eng.memory_task(tr) + tr.task.kappa_st * len(tr.R)
                items.append((held * max(x - t, 0.0), x))
            ratio = 0.0
            if items:
                items.sort(key=lambda z: z[1])
                cum = 0.0
                for a, x in items:
                    cum += a
                    if x > t:
                        ratio = max(ratio, cum / (eng.inst.mbar * (x - t)))
                    else:
                        ratio = max(ratio, 5.0)
            scale = self._mem_index_scale if self._mem_index_scale else 0.0
            self.mu = max(0.0, self.mu + c.eta_mu_bounded * scale * (min(ratio, 5.0) - 1.0))
        elif c.memory_price and math.isfinite(eng.inst.mbar):
            # memory demanded (promised to admitted views + requested by bundles the capacity gate
            # refused this epoch) over the capacity: the dual subgradient of (C2)
            m = (eng.memory_committed() + getattr(self, "_pending_mem", 0.0)) / eng.inst.mbar
            self.mu = max(0.0, self.mu + c.eta_mu * (min(m, 3.0) - 1.0))
        if c.gpu_price:
            # R2b Fix B: GPU time demanded by non-negative-gain bundles (pending candidates + the admitted tasks'
            # uncommitted views at their label deadlines + their answer steps) over the GPU time available in the
            # tightest window, the same form as lambda's airtime ratio (one GPU: capacity 1)
            items = list(getattr(self, "_pending_gpu", []))
            for tid in self.A:
                tr = eng.runs[tid]
                n = tr.n_planned
                if not tr.R:
                    continue
                th = sorted(self._theta_tab(tr, n)[n, len(tr.S):n].tolist())
                g = self._g(tr, n)
                for r_, x in enumerate(th):
                    items.append((float(g[min(len(tr.S) + r_, len(g) - 1)]), x))
                items.append((self._h_of(tr)(n), th[-1]))
            ratio = 0.0
            if items:
                items.sort(key=lambda z: z[1])
                cum = 0.0
                for a, x in items:
                    cum += a
                    if x > t:
                        ratio = max(ratio, cum / (x - t))
                    else:
                        ratio = max(ratio, 5.0)
            scale = self._gpu_index_scale if self._gpu_index_scale else 0.0
            self.nu = max(0.0, self.nu + c.eta_nu * scale * (min(ratio, 5.0) - 1.0))

    # ------------------------------------------------------------------ Phase 3
    def _labels(self, eng: Engine, tr: TaskRun) -> Dict[int, Tuple[float, float, int]]:
        """SAF labels of the task's admitted views: vid -> (theta_label, bundle_airtime, rank)."""
        c0 = len(tr.S)
        n = c0 + len(tr.R)
        th_tab = self._theta_tab(tr, n)
        airs = []
        for vid in tr.R:
            v = tr.view[vid]
            r = eng.rate_now(v.source)
            airs.append((tr.remaining[vid] / r if r > 0 else math.inf, eng.tiebreak[vid], vid))
        airs.sort()
        total = sum(a for a, _, _ in airs)
        return {vid: (float(th_tab[n, c0 + rank]), total, rank) for rank, (_, _, vid) in enumerate(airs)}

    def _overloaded(self, eng: Engine) -> bool:
        """Demand condition of Theorem 2(iii) over the admitted labels (median stand-alone airtimes)."""
        bundles = {tid: list(eng.runs[tid].R) for tid in self.A
                   if eng.runs[tid].phase == ACTIVE and eng.runs[tid].R}
        if len(bundles) < 2:
            return False
        return not self.demand_ok(eng, bundles)

    def _readiness_per_airtime(self, eng: Engine, tr: TaskRun) -> float:
        """û(S ∪ R) · Π_v q_v / remaining bundle airtime at the current rates."""
        mask = 0
        for v in tr.S:
            mask |= tr.bit[v]
        for v in tr.R:
            mask |= tr.bit[v]
        u = float(self._utab(tr, "pess")[mask])
        q = 1.0
        air = 0.0
        lq = getattr(self, "_last_q", {})
        for vid in tr.R:
            if vid in lq:
                q *= float(lq[vid])
            else:
                x, rem, _, st = self._view_solo(eng, tr, vid)
                n = tr.n_planned
                th = self._theta_tab(tr, n)[n, len(tr.S)]
                nsl = int(math.floor((th - eng.t) / eng.delta + 1e-9))
                q *= float(st.q(nsl, x, rem)) if nsl >= 0 else 0.0
            r = eng.rate_now(tr.view[vid].source)
            air += tr.remaining[vid] / r if r > 0 else 1e9
        return u * q / max(air, 1e-9)

    def sequence(self, eng: Engine) -> List[int]:
        c = self.cfg
        if c.gpu_queue_aware:
            self.qd = float(eng.gpu_queue_delay)
        keys = []
        priced = c.overload_rule and c.dependency and self._overloaded(eng)
        self.n_priced_slots = getattr(self, "n_priced_slots", 0) + (1 if priced else 0)
        for tid in self.A:
            tr = eng.runs[tid]
            if tr.phase != ACTIVE or not tr.R:
                continue
            if c.dependency:
                if priced:
                    key = -self._readiness_per_airtime(eng, tr)
                    for vid, (th, total, rank) in self._labels(eng, tr).items():
                        keys.append((key, rank, tid, 0, vid))
                elif c.value_aware_edf:
                    val = self._task_value(tr)
                    for vid, (th, total, rank) in self._labels(eng, tr).items():
                        keys.append((th, -val, total, tid, rank, vid))
                else:
                    for vid, (th, total, rank) in self._labels(eng, tr).items():
                        keys.append((th, total, tid, rank, vid))
            else:
                for vid in tr.R:
                    keys.append((tr.task.deadline, eng.tiebreak[vid], tid, 0, vid))
        keys.sort()
        return [k[-1] for k in keys]

    def stats(self) -> dict:
        return dict(rollouts=self.n_rollouts, admitted=self.n_admitted, rej_index=self.n_rejected_index,
                    rej_joint=self.n_rejected_joint, rej_reserve=self.n_rejected_reserve,
                    rej_demand=self.n_rejected_demand, term_p1=self.n_term_p1, term_p2=self.n_term_p2,
                    revoked_p1=self.n_revoked_p1,
                    term_p2_index=self.n_term_p2_index, term_p2_noeval=self.n_term_p2_noeval,
                    rej_joint_qmin=self.n_rej_joint_qmin, rej_joint_gain=self.n_rej_joint_gain, rej_joint_other=self.n_rej_joint_other,
                    term_p1_gain=self.n_term_p1_gain, term_p1_qmin=self.n_term_p1_qmin, term_p1_expired=self.n_term_p1_expired,
                    waits_gated=self.n_waits_gated, p1_gain_gated=self.n_p1_gain_gated,
                    lam_mean=float(np.mean(self.lam_trace)) if self.lam_trace else 0.0,
                    mu_mean=float(np.mean(self.mu_trace)) if self.mu_trace else 0.0,
                    lam_max=float(np.max(self.lam_trace)) if self.lam_trace else 0.0,
                    nu_mean=float(np.mean(self.nu_trace)) if self.nu_trace else 0.0,
                    mu_pos_frac=float(np.mean(np.array(self.mu_trace) > 1e-9)) if self.mu_trace else 0.0,
                    floor_on_frac=(self._floor_on_epochs / self._floor_epochs) if self._floor_epochs else 1.0,
                    mu_max=float(np.max(self.mu_trace)) if self.mu_trace else 0.0,
                    qd_mean=float(np.mean(self.qd_trace)) if self.qd_trace else 0.0,
                    priced_slots=getattr(self, "n_priced_slots", 0),
                    epoch_time=self.epoch_time, recall=list(self.recall_records))
