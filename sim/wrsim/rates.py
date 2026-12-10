"""Per-source goodput processes rho_i(t): constant, finite-state Markov chain, or trace.

Every process is piecewise constant, which is what makes the event-driven
simulation exact: between two breakpoints all service rates are constant.
"""
from __future__ import annotations

import bisect
import math
from typing import List, Optional, Sequence

import numpy as np


class RateProcess:
    def rate(self, t: float) -> float:
        raise NotImplementedError

    def next_change(self, t: float) -> float:
        """First breakpoint strictly after t (math.inf if none)."""
        raise NotImplementedError

    def mean(self) -> float:
        """A nominal (long-run) rate, used only by experiment generators."""
        raise NotImplementedError


class ConstantRate(RateProcess):
    def __init__(self, rho: float):
        assert rho > 0
        self.rho = float(rho)

    def rate(self, t: float) -> float:
        return self.rho

    def next_change(self, t: float) -> float:
        return math.inf

    def mean(self) -> float:
        return self.rho

    def __repr__(self):
        return f"ConstantRate({self.rho:g})"


class PiecewiseRate(RateProcess):
    """rate(t) = rates[i] for times[i] <= t < times[i+1]; times[0] must be <= 0."""

    def __init__(self, times: Sequence[float], rates: Sequence[float], nominal: Optional[float] = None):
        assert len(times) == len(rates) and len(times) >= 1
        assert times[0] <= 0
        self.times = [float(x) for x in times]
        self.rates = [float(r) for r in rates]
        assert all(r > 0 for r in self.rates), "rates must be strictly positive"
        self._nominal = nominal

    def rate(self, t: float) -> float:
        i = bisect.bisect_right(self.times, t) - 1
        return self.rates[max(i, 0)]

    def next_change(self, t: float) -> float:
        i = bisect.bisect_right(self.times, t)
        return self.times[i] if i < len(self.times) else math.inf

    def mean(self) -> float:
        if self._nominal is not None:
            return self._nominal
        # time average over the generated horizon
        if len(self.times) == 1:
            return self.rates[0]
        d = np.diff(self.times)
        return float(np.sum(d * np.array(self.rates[:-1])) / np.sum(d))

    def __repr__(self):
        return f"PiecewiseRate(n={len(self.times)}, mean={self.mean():g})"


def markov_rate(rng: np.random.Generator, state_rates: Sequence[float], hold_means: Sequence[float],
                P: np.ndarray, horizon: float, init: Optional[int] = None,
                nominal: Optional[float] = None) -> PiecewiseRate:
    """Sample a continuous-time finite-state Markov chain path up to `horizon`.

    state_rates[s]: goodput in state s; hold_means[s]: mean (exponential) holding time
    in state s; P[s, s']: jump probabilities (diagonal ignored). The chain is sampled
    up to `horizon` and the last state is held forever after.
    """
    S = len(state_rates)
    P = np.asarray(P, dtype=float)
    if init is None:
        init = int(rng.integers(S))
    times, rates = [0.0], [float(state_rates[init])]
    s, t = init, 0.0
    while True:
        t += rng.exponential(hold_means[s])
        if t >= horizon:
            break
        p = P[s].copy()
        p[s] = 0.0
        p = p / p.sum()
        s = int(rng.choice(S, p=p))
        times.append(t)
        rates.append(float(state_rates[s]))
    return PiecewiseRate(times, rates, nominal=nominal)


def two_state_markov(rng: np.random.Generator, mean_rate: float, horizon: float,
                     good: float = 1.5, bad: float = 0.5, hold: float = 0.05,
                     depth: Optional[float] = None) -> PiecewiseRate:
    """Good/bad fading around `mean_rate` (states good*mean, bad*mean, equal mean holding
    time `hold`, so the time average equals `mean_rate`). If `depth` d is given, the
    states are chosen so that good/bad = d with the same time average:
    good = 2d/(1+d), bad = 2/(1+d) (d = 1 is a constant rate)."""
    if depth is not None:
        good, bad = 2.0 * depth / (1.0 + depth), 2.0 / (1.0 + depth)
    if abs(good - bad) < 1e-12:
        return PiecewiseRate([0.0], [good * mean_rate], nominal=mean_rate)
    return markov_rate(rng, [good * mean_rate, bad * mean_rate], [hold, hold],
                       np.array([[0.0, 1.0], [1.0, 0.0]]), horizon, nominal=mean_rate)


def trace_rate(times: Sequence[float], rates: Sequence[float]) -> PiecewiseRate:
    """Wrap a measured goodput trace (breakpoint times and rates)."""
    return PiecewiseRate(times, rates)
