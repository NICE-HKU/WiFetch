"""Joint Monte Carlo rollouts (Section 4.5, 'Deliverability' and 'Priced gain').

A rollout batch simulates R sample paths of the per-source Markov channels over a
look-ahead of H slots, serving the EDF head of the SEDF-SAF labels of all views
under consideration (the admitted set plus a bundle under test), abandoning a view
once its staged deadline has passed, and then simulating the in-order GPU pipeline
with the executor's deadline fallback (`prefix_outcome`) on the views that commit.
It records for every view whether/when it commits and the airtime it consumed, and
for every task the realised utility u(U_B), the airtime A_B, the answer time and the
future memory increment int Delta M_B relative to answering now (eq. dmem).

Everything is vectorised over the R rollouts with numpy; per slot the cost is a
handful of array operations over (R, J) for J views.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .pipeline import prefix_outcome


@dataclass
class RView:
    vid: int
    ti: int                 # task index in RolloutProblem.tasks
    src: int                # index into RolloutProblem.channels
    rem: float              # remaining bytes
    size: float
    required: bool
    bit: int


@dataclass
class RTask:
    tid: int
    D: float
    g: np.ndarray           # g_{k,j} for positions 1..n_total (index 0 = position 1)
    h_tab: np.ndarray       # h over bitmasks
    u_tab: np.ndarray       # u over bitmasks
    known_tau: np.ndarray   # commit times of already committed views (S_k)
    known_bits: np.ndarray
    theta_tab: np.ndarray   # (n_total+1, n_total): theta_tab[n, j] = label deadline of position j+1 when n views are planned
    kappa: float = 0.0      # model-state memory per consumed view
    m_ws: float = 0.0
    n_consumed_now: int = 0
    raw_now: float = 0.0    # bytes of committed, not yet consumed raw views
    T_now: float = 0.0      # answer time if answering now
    u_now: float = 0.0      # utility if answering now (0 if not fallback-feasible)
    exec_mode: str = "progressive"
    cols: List[int] = field(default_factory=list)   # columns of its views in the batch


@dataclass
class RolloutConfig:
    R: int = 32
    H: int = 200
    delta: float = 0.004
    delta_g: float = 0.008          # drain time of a revoked slot (seconds)
    lam: float = 0.0
    mu: float = 0.0
    pipeline_sim: bool = True       # simulate the pipeline (else credit u(S ∪ C_B) when each view met its label deadline)
    all_or_nothing: bool = False    # all-or-nothing q_B credit
    carry_over: bool = True         # leftover of a slot after a commit serves the next head
    kill_on_required_loss: bool = True


@dataclass
class RolloutResult:
    q: np.ndarray                   # (J,) P(commit by staged deadline)
    commit: np.ndarray              # (R, J) commit times (inf if never)
    airtime: np.ndarray             # (R, J)
    G: Dict[int, float]             # per task index: priced gain
    Eu: Dict[int, float]
    EA: Dict[int, float]
    EM: Dict[int, float]
    u_samples: Dict[int, np.ndarray] = field(default_factory=dict)


class RolloutProblem:
    def __init__(self, t0: float, views: Sequence[RView], tasks: Sequence[RTask],
                 rate_tab: np.ndarray, cumP: np.ndarray, state0: np.ndarray, cfg: RolloutConfig):
        """rate_tab (Nsrc, Smax), cumP (Nsrc, Smax, Smax) padded per source; state0 (Nsrc,)."""
        self.t0 = float(t0)
        self.views = list(views)
        self.tasks = list(tasks)
        self.rate_tab = rate_tab
        self.cumP = cumP
        self.state0 = np.asarray(state0, dtype=np.int64)
        self.cfg = cfg
        for j, v in enumerate(self.views):
            self.tasks[v.ti].cols.append(j)

    def run(self, rng: np.random.Generator) -> RolloutResult:
        cfg = self.cfg
        R, J, T = cfg.R, len(self.views), len(self.tasks)
        d = cfg.delta
        t0 = self.t0
        src = np.array([v.src for v in self.views], dtype=np.int64)
        tsk = np.array([v.ti for v in self.views], dtype=np.int64)
        req = np.array([v.required for v in self.views], dtype=bool)
        rem = np.tile(np.array([v.rem for v in self.views], dtype=float), (R, 1))
        alive = np.ones((R, J), dtype=bool)
        commit = np.full((R, J), np.inf)
        aband = np.full((R, J), np.inf)
        air = np.zeros((R, J))
        Nsrc = self.rate_tab.shape[0]
        st = np.tile(self.state0, (R, 1))                      # (R, Nsrc)
        c = np.tile(np.array([len(t.known_tau) for t in self.tasks], dtype=np.int64), (R, 1))   # committed count
        nab = np.zeros((R, T), dtype=np.int64)                 # abandoned count per task
        n_tot = np.array([len(t.known_tau) + len(t.cols) for t in self.tasks], dtype=np.int64)
        task_cols = [np.array(t.cols, dtype=np.int64) for t in self.tasks]
        rows = np.arange(R)
        col_eps = 1e-9 * np.arange(J)                           # deterministic tie-break by column order
        key = np.full((R, J), np.inf)
        if J == 0:
            return self._evaluate(commit, aband, air, rng)
        for s in range(cfg.H):
            t = t0 + s * d
            if not alive.any():
                break
            rate = self.rate_tab[src[None, :], st[:, src]]      # (R, J)
            airt = np.where(alive, rem / rate, np.inf)
            key.fill(np.inf)
            for ti, cols in enumerate(task_cols):
                if len(cols) == 0:
                    continue
                a = airt[:, cols]
                order = np.argsort(a, axis=1, kind="stable")
                ranks = np.argsort(order, axis=1, kind="stable")
                lab = c[:, ti:ti + 1] + ranks                     # 0-based position index
                n_eff = n_tot[ti] - nab[:, ti]                     # planned n after abandonments
                th = self.tasks[ti].theta_tab[n_eff[:, None], np.minimum(lab, n_tot[ti] - 1)]
                key[:, cols] = th
            key[~alive] = np.inf
            # abandonment at the staged deadline
            ab = alive & (key < t - 1e-9)
            if ab.any():
                aband[ab] = t
                alive[ab] = False
                for ti, cols in enumerate(task_cols):
                    if len(cols):
                        nab[:, ti] += ab[:, cols].sum(axis=1)
                if cfg.kill_on_required_loss:
                    lost = ab & req[None, :]
                    if lost.any():
                        dead_t = np.zeros((R, T), dtype=bool)
                        for ti, cols in enumerate(task_cols):
                            if len(cols):
                                dead_t[:, ti] = lost[:, cols].any(axis=1)
                        kill = alive & dead_t[:, tsk]
                        if kill.any():
                            aband[kill] = t
                            alive[kill] = False
                            for ti, cols in enumerate(task_cols):
                                if len(cols):
                                    nab[:, ti] += kill[:, cols].sum(axis=1)
                key[ab] = np.inf
                key[~alive] = np.inf
            keff = key + col_eps[None, :]
            frac = np.ones(R)
            head = np.argmin(keff, axis=1)
            has = np.isfinite(keff[rows, head])
            for _ in range(J):
                act = np.nonzero(has & (frac > 1e-12))[0]
                if len(act) == 0:
                    break
                h = head[act]
                r_ = rate[act, h]
                cap = r_ * d * frac[act]
                need = rem[act, h]
                done = need <= cap + 1e-9
                used_frac = np.where(done, need / (r_ * d), frac[act])
                air[act, h] += used_frac * d
                rem[act, h] = np.where(done, 0.0, need - cap)
                dr = act[done]
                if len(dr) == 0 or not cfg.carry_over:
                    frac[act] = np.where(done, frac[act] - used_frac, 0.0)
                    if len(dr):
                        dh = h[done]
                        commit[dr, dh] = t + (1.0 - frac[dr]) * d
                        alive[dr, dh] = False
                        np.add.at(c, (dr, tsk[dh]), 1)
                    break
                dh = h[done]
                frac[act] = np.where(done, frac[act] - used_frac, 0.0)
                commit[dr, dh] = t + (1.0 - frac[dr]) * d
                alive[dr, dh] = False
                np.add.at(c, (dr, tsk[dh]), 1)
                keff[dr, dh] = np.inf
                head[dr] = np.argmin(keff[dr], axis=1)
                has[dr] = np.isfinite(keff[dr, head[dr]])
            # channel transition
            u = rng.random((R, Nsrc))
            st = (u[:, :, None] > self.cumP[np.arange(Nsrc)[None, :], st]).sum(axis=-1)
            st = np.minimum(st, self.rate_tab.shape[1] - 1)
        # views still alive at the horizon count as not committed; they stop at the horizon
        aband[alive] = t0 + cfg.H * d
        return self._evaluate(commit, aband, air, rng)

    def _evaluate(self, commit, aband, air, rng) -> RolloutResult:
        cfg = self.cfg
        R = cfg.R
        q = np.isfinite(commit).mean(axis=0) if commit.shape[1] else np.zeros(0)
        G, Eu, EA, EM, us = {}, {}, {}, {}, {}
        for ti, tk in enumerate(self.tasks):
            cols = np.array(tk.cols, dtype=np.int64)
            n_new = len(cols)
            if n_new == 0:
                continue
            new_tau = commit[:, cols]
            new_bits = np.array([self.views[j].bit for j in cols], dtype=np.int64)
            sizes = np.array([self.views[j].size for j in cols], dtype=float)
            taus = np.concatenate([np.tile(tk.known_tau, (R, 1)), new_tau], axis=1)
            bits = np.concatenate([np.tile(tk.known_bits, (R, 1)), np.tile(new_bits, (R, 1))], axis=1)
            n_known = len(tk.known_tau)
            t_res = np.minimum(new_tau, aband[:, cols]).max(axis=1)      # last resolution time of the bundle
            if cfg.pipeline_sim:
                o = prefix_outcome(taus, bits, tk.g, tk.h_tab, tk.u_tab, tk.D, tk.exec_mode)
                u = o["u"]
                T_ans = np.minimum(np.maximum(o["T_ans"], t_res), tk.D)
                st_end = o["stage_end"][:, n_known:]
                used = o["used"][:, n_known:]
            else:
                # no pipeline simulation: credit u(S ∪ C_B) when each committed view met its label deadline
                mask = np.bitwise_or.reduce(np.where(np.isfinite(new_tau), new_bits[None, :], 0), axis=1)
                mask = mask | int(np.bitwise_or.reduce(tk.known_bits)) if n_known else mask
                u = tk.u_tab[mask]
                T_ans = np.minimum(np.maximum(t_res, tk.T_now), tk.D)
                st_end = np.where(np.isfinite(new_tau), new_tau + tk.g[min(n_known, len(tk.g) - 1)], np.inf)
                used = np.isfinite(new_tau)
            if cfg.all_or_nothing:
                full = np.isfinite(new_tau).all(axis=1)
                u = np.where(full, u, tk.u_now)
            # memory increment relative to answering now (eq. dmem): future only
            rel = np.where(np.isfinite(new_tau), np.where(used, st_end, T_ans[:, None]), aband[:, cols] + cfg.delta_g)
            hold_new = (sizes[None, :] * np.maximum(rel - self.t0, 0.0)).sum(axis=1)
            delay = np.maximum(T_ans - tk.T_now, 0.0)
            hold_exist = (tk.kappa * tk.n_consumed_now + tk.m_ws + tk.raw_now) * delay
            hold_state = (tk.kappa * np.where(used, np.maximum(T_ans[:, None] - st_end, 0.0), 0.0)).sum(axis=1)
            dM = hold_new + hold_exist + hold_state
            A = air[:, cols].sum(axis=1)
            Eu[ti] = float(u.mean()); EA[ti] = float(A.mean()); EM[ti] = float(dM.mean())
            G[ti] = Eu[ti] - tk.u_now - cfg.lam * EA[ti] - cfg.mu * EM[ti]
            us[ti] = u
        return RolloutResult(q=q, commit=commit, airtime=air, G=G, Eu=Eu, EA=EA, EM=EM, u_samples=us)


def pad_channels(channels: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-source rate vectors and cumulative transition matrices into padded arrays."""
    Smax = max(ch.S for ch in channels)
    N = len(channels)
    rate_tab = np.zeros((N, Smax))
    cumP = np.ones((N, Smax, Smax)) * (1.0 + 1e-12)
    for i, ch in enumerate(channels):
        rate_tab[i, :ch.S] = ch.rates
        rate_tab[i, ch.S:] = ch.rates[-1]
        cumP[i, :ch.S, :ch.S] = ch.cumP
        cumP[i, :ch.S, ch.S:] = 1.0 + 1e-12
    return rate_tab, cumP


def theta_table(D: float, g: np.ndarray, h_of, n_total: int, mode: str = "staged") -> np.ndarray:
    """theta_tab[n, j] = label deadline of position j+1 when n views are planned in total.
    mode 'staged': D - h(n) - sum_{l=j+1}^{n} g_l (Theorem 2);
         'batch':  D - h(n) - sum_{l=1}^{n} g_l (all views must commit before any GPU work);
         'task':   D - h(n) - g_n (per-task deadline: only the last position's requirement)."""
    g = np.asarray(g, dtype=float)
    tab = np.full((n_total + 1, max(n_total, 1)), np.inf)
    for n in range(1, n_total + 1):
        gs = np.array([g[min(l, len(g) - 1)] for l in range(n)]) if len(g) else np.zeros(n)
        if mode == "staged":
            tail = np.cumsum(gs[::-1])[::-1]            # sum_{l>=j}
            tab[n, :n] = D - h_of(n) - tail
        elif mode == "batch":
            tab[n, :n] = D - h_of(n) - gs.sum()
        elif mode == "task":
            tab[n, :n] = D - h_of(n) - (gs[-1] if n else 0.0)
        else:
            raise ValueError(mode)
    tab[0, :] = -np.inf
    return tab
