"""Task utilities u_k(S) and set-dependent answer steps h_k(S).

A utility is stored as a table over bitmasks of the task's candidate views
(m <= 8), so that any structure can be evaluated vectorially: required views
(all-or-nothing), optional views with diminishing returns, or a mixture
(required subset + optional views). u(empty) = 0 always (paper: u-hat(empty) = 0).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np


class Utility:
    def __init__(self, vids: Sequence[int], table: Sequence[float], required_mask: int = 0):
        self.vids: List[int] = list(vids)
        self.m = len(self.vids)
        assert self.m <= 8
        self.index: Dict[int, int] = {v: i for i, v in enumerate(self.vids)}
        self.table = np.asarray(table, dtype=float)
        assert self.table.shape == (1 << self.m,)
        self.table[0] = 0.0
        self.required_mask = int(required_mask)
        self.full_mask = (1 << self.m) - 1

    # ---- masks ----
    def bit(self, vid: int) -> int:
        return 1 << self.index[vid]

    def mask(self, S: Iterable[int]) -> int:
        mk = 0
        for v in S:
            mk |= self.bit(v)
        return mk

    def value(self, S: Iterable[int]) -> float:
        return float(self.table[self.mask(S)])

    def value_mask(self, mk) -> np.ndarray | float:
        return self.table[mk]

    @property
    def required(self) -> List[int]:
        return [v for v in self.vids if self.required_mask & self.bit(v)]

    @property
    def optional(self) -> List[int]:
        return [v for v in self.vids if not (self.required_mask & self.bit(v))]

    def is_required(self, vid: int) -> bool:
        return bool(self.required_mask & self.bit(vid))

    def max_value(self) -> float:
        return float(self.table.max())

    # ---- constructors ----
    @staticmethod
    def required_only(vids: Sequence[int], ubar: float = 1.0) -> "Utility":
        """u(S) = ubar * 1{S = V} (required views, Theorem 1(b) structure)."""
        m = len(vids)
        tab = np.zeros(1 << m)
        tab[(1 << m) - 1] = ubar
        return Utility(vids, tab, required_mask=(1 << m) - 1)

    @staticmethod
    def mixed(vids: Sequence[int], required: Sequence[int], u_req: float, u_max: float,
              decay: float = 0.5) -> "Utility":
        """Required subset (all-or-nothing) plus optional views with diminishing returns:
        u(S) = 0 if required not in S, else u_req + (u_max - u_req) (1 - decay^{#optional in S}).
        With an empty required set, u(empty) = 0 and the first optional view gives u_req + ...
        """
        m = len(vids)
        idx = {v: i for i, v in enumerate(vids)}
        req_mask = 0
        for v in required:
            req_mask |= 1 << idx[v]
        tab = np.zeros(1 << m)
        for mk in range(1 << m):
            if mk & req_mask != req_mask:
                continue
            n_opt = bin(mk & ~req_mask).count("1")
            tab[mk] = u_req + (u_max - u_req) * (1.0 - decay ** n_opt)
        tab[0] = 0.0
        return Utility(vids, tab, required_mask=req_mask)

    @staticmethod
    def from_function(vids: Sequence[int], fn: Callable[[frozenset], float],
                      required: Sequence[int] = ()) -> "Utility":
        m = len(vids)
        idx = {v: i for i, v in enumerate(vids)}
        req_mask = 0
        for v in required:
            req_mask |= 1 << idx[v]
        tab = np.zeros(1 << m)
        for mk in range(1, 1 << m):
            S = frozenset(v for v in vids if mk & (1 << idx[v]))
            tab[mk] = fn(S)
        return Utility(vids, tab, required_mask=req_mask)


@dataclass
class AnswerStep:
    """h_k(S) = h0 + h_per_view * |S| (mode E: prefill grows with the number of views;
    h_per_view = 0 gives the constant answer step of mode P)."""
    h0: float = 0.0
    h_per_view: float = 0.0

    def table(self, m: int) -> np.ndarray:
        """h over bitmasks of m views."""
        n = np.array([bin(mk).count("1") for mk in range(1 << m)], dtype=float)
        return self.h0 + self.h_per_view * n

    def value(self, n_views: int) -> float:
        return self.h0 + self.h_per_view * n_views

    @property
    def max(self) -> float:
        return self.h0 + self.h_per_view * 8
