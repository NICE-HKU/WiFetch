"""Finite-state Markov channels in slotted time, and the stand-alone commit-time
dynamic program (q^solo of Section 4.5).

`MarkovChannel` is a discrete-time chain over slots of length delta: state s has
full-airtime goodput rates[s] (bytes/s) and the one-slot transition matrix P.
`from_ctmc` builds it from a continuous-time chain (the model of `rates.py`) by
P = expm(Q delta), so that sampling the CTMC at slot boundaries is exactly this
chain.

`SoloTables` holds, per channel, F[n, x, q] = probability that a write of q byte
levels, served alone from state x, commits within n slots (DP over slots x
quantized bytes, Theorem 3(iii)/Prop. 4(iii) cost O(H Q |X|^2)). q^solo of a
view with remaining bytes l and staged deadline theta at time t is
F[floor((theta - t)/delta), X(t), ceil(l / beta)].
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np


def expm(A: np.ndarray, terms: int = 24) -> np.ndarray:
    """Matrix exponential by scaling and squaring with a Taylor series (small matrices)."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    norm = np.abs(A).sum(axis=1).max()
    s = max(0, int(math.ceil(math.log2(norm))) + 1) if norm > 0 else 0
    As = A / (2 ** s)
    E = np.eye(n)
    term = np.eye(n)
    for k in range(1, terms + 1):
        term = term @ As / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


class MarkovChannel:
    def __init__(self, rates: Sequence[float], P: np.ndarray, delta: float, name: str = ""):
        self.rates = np.asarray(rates, dtype=float)
        self.P = np.asarray(P, dtype=float)
        self.S = len(self.rates)
        assert self.P.shape == (self.S, self.S)
        assert np.all(self.rates > 0)
        self.P = self.P / self.P.sum(axis=1, keepdims=True)
        self.cumP = np.cumsum(self.P, axis=1)
        self.cumP[:, -1] = 1.0 + 1e-12
        self.delta = float(delta)
        self.name = name
        self._pi: Optional[np.ndarray] = None

    @classmethod
    def constant(cls, rho: float, delta: float) -> "MarkovChannel":
        return cls([rho], np.array([[1.0]]), delta)

    @classmethod
    def from_ctmc(cls, rates: Sequence[float], hold_means: Sequence[float], jump: np.ndarray,
                  delta: float, name: str = "") -> "MarkovChannel":
        """CTMC with mean holding time hold_means[s] and jump matrix `jump` (diagonal ignored),
        sampled at slot boundaries: P = expm(Q delta)."""
        S = len(rates)
        J = np.asarray(jump, dtype=float).copy()
        np.fill_diagonal(J, 0.0)
        J = J / J.sum(axis=1, keepdims=True)
        Q = np.zeros((S, S))
        for s in range(S):
            Q[s] = J[s] / hold_means[s]
            Q[s, s] = -1.0 / hold_means[s]
        return cls(rates, expm(Q * delta), delta, name)

    def stationary(self) -> np.ndarray:
        if self._pi is None:
            w, v = np.linalg.eig(self.P.T)
            i = int(np.argmin(np.abs(w - 1.0)))
            pi = np.real(v[:, i])
            pi = pi / pi.sum()
            self._pi = np.clip(pi, 0, None) / np.clip(pi, 0, None).sum()
        return self._pi

    def mean_rate(self) -> float:
        return float(self.stationary() @ self.rates)

    def sample_path(self, rng: np.random.Generator, n_slots: int, init: Optional[int] = None) -> np.ndarray:
        """States at slot starts 0..n_slots-1."""
        if init is None:
            init = int(rng.choice(self.S, p=self.stationary()))
        st = np.empty(n_slots, dtype=np.int64)
        st[0] = init
        u = rng.random(n_slots)
        for s in range(1, n_slots):
            st[s] = int(np.searchsorted(self.cumP[st[s - 1]], u[s], side="right"))
            if st[s] >= self.S:
                st[s] = self.S - 1
        return st

    def step(self, states: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Vectorised one-slot transition: states (any shape), u uniform of the same shape."""
        nxt = (u[..., None] > self.cumP[states]).sum(axis=-1)
        return np.minimum(nxt, self.S - 1)

    def frozen(self) -> "MarkovChannel":
        """Same rates, no transitions (the 'no channel prediction' ablation)."""
        return MarkovChannel(self.rates, np.eye(self.S), self.delta, self.name + "/frozen")

    def __repr__(self):
        return f"MarkovChannel(S={self.S}, mean={self.mean_rate():.3g}, delta={self.delta:g})"


class SoloTables:
    """F[n, x, q]: probability that q byte levels are delivered within n slots from state x
    when the write is served alone (full airtime)."""

    def __init__(self, ch: MarkovChannel, H: int, beta: float):
        self.ch = ch
        self.H = int(H)
        self.beta = float(beta)
        # levels served per slot in each state (at least 1 so that progress is always made)
        self.c = np.maximum(1, np.rint(ch.rates * ch.delta / beta).astype(np.int64))
        self.Qmax = 0
        self.F: Optional[np.ndarray] = None

    def ensure(self, qmax: int):
        if self.F is not None and qmax <= self.Qmax:
            return
        # grow to the requested size plus a margin (no doubling: with H = 1000 slots and 4000 byte levels a
        # doubled table is 190 MB per source and 12 sources x 12 workers exhausted 64 GB of RAM)
        Q = max(qmax + 64, 8)
        S = self.ch.S
        F = np.zeros((self.H + 1, S, Q + 1))
        F[:, :, 0] = 1.0
        for n in range(1, self.H + 1):
            prev = F[n - 1]                                   # (S, Q+1)
            # after one slot in state x, q -> max(q - c_x, 0), then the chain moves
            nxt = self.ch.P @ prev                           # (S, Q+1): E over next state of F[n-1, x', .]
            for x in range(S):
                idx = np.maximum(np.arange(Q + 1) - self.c[x], 0)
                F[n, x] = nxt[x, idx]
        self.F = F
        self.Qmax = Q

    def levels(self, remaining_bytes) -> np.ndarray:
        return np.maximum(np.ceil(np.asarray(remaining_bytes, dtype=float) / self.beta - 1e-9), 0).astype(np.int64)

    def q(self, n_slots, state, remaining_bytes):
        """Probability of commit within n_slots slots (vectorised over array inputs)."""
        q = self.levels(remaining_bytes)
        self.ensure(int(np.max(q)) if np.ndim(q) else int(q))
        n = np.clip(np.asarray(n_slots, dtype=np.int64), 0, self.H)
        n = np.where(np.asarray(n_slots) < 0, 0, n)
        return self.F[n, np.asarray(state, dtype=np.int64), q]

    def airtime_quantile(self, state: int, remaining_bytes: float, p: float) -> int:
        """Smallest n with F[n, x, q] >= p (slots), H+1 if never."""
        q = int(self.levels(remaining_bytes))
        self.ensure(q)
        col = self.F[:, state, q]
        idx = np.nonzero(col >= p - 1e-12)[0]
        return int(idx[0]) if len(idx) else self.H + 1

    def expected_slots(self, state: int, remaining_bytes: float) -> float:
        """E[min(commit slots, H+1)]."""
        q = int(self.levels(remaining_bytes))
        self.ensure(q)
        col = self.F[:, state, q]
        return float(np.sum(1.0 - col[: self.H])) + 1.0


def heterogeneous_ctmc(rng: np.random.Generator, n_sources: int, delta: float, rho_max: float,
                       ratio: float = 4.0, factors: Sequence[float] = (1.6, 1.0, 0.4),
                       hold: float = 0.05) -> List[MarkovChannel]:
    """Per-source 3-state good/mid/bad chains with nominal rates log-uniform in
    [rho_max/ratio, rho_max]; good <-> mid <-> bad, mean holding `hold`."""
    chans = []
    jump = np.array([[0, 1, 0], [0.5, 0, 0.5], [0, 1, 0]], dtype=float)
    for i in range(n_sources):
        rho = rho_max / ratio ** rng.random()
        chans.append(MarkovChannel.from_ctmc([rho * f for f in factors], [hold] * 3, jump, delta, name=f"src{i}"))
    return chans
