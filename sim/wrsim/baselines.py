"""Baseline schedulers for E4/E5 on the slotted engine (Table 'Baselines').

Primary (mechanism-isolating):
  * TCA-batch  task- and channel-aware, batch GPU: bundles ordered by shortest
               remaining bundle airtime at current rates (SAF within the task),
               per-task deadline (all views must commit by D - h - sum g), batch
               execution.                                   -> isolates progressive execution
  * TCA-prog   same ordering, progressive GPU, per-task deadline (a view is
               dropped once it can no longer be processed in time, without the
               staged structure).                            -> isolates staged-deadline sequencing
  * SEDF-SAF   staged deadlines and SEDF-SAF sequencing, every selected view
               admitted, no prices, no termination (WiFetch with admission='all').
                                                             -> isolates pricing and stopping
Reference: STORM-style, SRPT-airtime, per-write EDF (per-write keys of policies.py,
task-deadline abandonment).

All baselines run the same executor (progressive pipeline with deadline fallback
and partial-completion credit, or batch for TCA-batch). In optional-view mode they
get the same view selection as WiFetch's stand-alone bundle at zero prices
(`view_select='solo'`), so that a gain never comes from sending less data.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .engine import ACTIVE, Engine, Scheduler, TaskRun
from .policies import EDFWrite, Policy, SRPTAirtime, StormStyle
from .rollout import theta_table
from .wifetch import WiFetch, WiFetchConfig


class SimpleScheduler(Scheduler):
    """Admit every (selected) view at arrival (retry while memory is short), abandon by a
    deadline rule, sequence by a key."""

    def __init__(self, name: str, order: str = "bundle_srpt", abandon: str = "task", policy: Optional[Policy] = None,
                 view_select: str = "all", exec_mode: str = "progressive", seed: int = 0):
        assert order in ("bundle_srpt", "policy", "smith")
        assert abandon in ("task", "batch", "deadline")
        self.name = name
        self.order = order
        self.abandon = abandon
        self.policy = policy
        self.view_select = view_select
        self.exec_mode = exec_mode
        self._selector: Optional[WiFetch] = None
        self.n_term = 0
        self.n_revoked = 0
        self.record_epochs = False               # R1 overhead: (t, active tasks, 0, wall-clock s) per epoch
        self.epoch_records: List[Tuple[float, int, int, float]] = []

    def on_start(self, eng: Engine):
        if self.view_select == "solo":
            self._selector = WiFetch(WiFetchConfig(exec_mode=self.exec_mode, admission="all", view_select="solo",
                                                   prices=False, memory_price=False, phase1=False))
            self._selector.on_start(eng)

    def _select(self, eng: Engine, tr: TaskRun):
        if self.view_select == "required" and not tr.S and not tr.R:
            # no readiness index at all: request the required views only
            tr.P = [v for v in tr.P if tr.ut.is_required(v)]
            if not tr.P:
                eng.terminate(tr, "phase2")
                self.n_term += 1
            return
        if self.view_select == "solo" and not tr.S and not tr.R:
            best = self._selector.solo_evaluate(eng, tr, 0.0, 0.0, b=tr.m)
            if best is None or best["G"] <= 0:
                eng.terminate(tr, "phase2")
                self.n_term += 1
                return
            sel = set(best["vids"])
            tr.P = [v for v in tr.P if v in sel]

    def _theta(self, tr: TaskRun, j: int, n: int) -> float:
        task = tr.task
        g = tr.g_positions(n)
        if self.abandon == "batch":
            return task.deadline - task.h_of(n) - float(g.sum())
        if self.abandon == "task":
            return task.deadline - task.h_of(n) - float(g[-1])
        return task.deadline - task.h_of(n)

    def epoch(self, eng: Engine):
        t0 = time.perf_counter() if self.record_epochs else 0.0
        t = eng.t
        n_active = sum(1 for tr in eng.runs.values() if tr.phase == ACTIVE) if self.record_epochs else 0
        for tr in eng.active_runs():
            if tr.P and not tr.S and not tr.R:
                self._select(eng, tr)
                if tr.phase != ACTIVE or not tr.P:
                    continue
            if tr.P:
                if not eng.reserve(tr, list(tr.P)):
                    pass
            if tr.R:
                n = tr.n_planned
                th = self._theta(tr, n, n)
                if th < t - 1e-9:
                    eng.revoke(tr, list(tr.R), "expired")
                    self.n_revoked += 1
            if not tr.R and not tr.P:
                eng.terminate(tr, "complete")
        if self.record_epochs:
            self.epoch_records.append((t, n_active, 0, time.perf_counter() - t0))

    def sequence(self, eng: Engine) -> List[int]:
        keys = []
        if self.order == "policy":
            st = eng.view_adapter
            for tr in eng.active_runs():
                for vid in tr.R:
                    keys.append((self.policy.key(vid, st), eng.tiebreak[vid], vid))
        else:
            for tr in eng.active_runs():
                if not tr.R:
                    continue
                airs = sorted((tr.remaining[v] / max(eng.rate_now(tr.view[v].source), 1e-9), eng.tiebreak[v], v)
                              for v in tr.R)
                total = sum(a for a, _, _ in airs)
                if self.order == "smith":
                    # R3b: value-aware bundle-SRPT (Smith's rule): largest û(S ∪ R) / remaining bundle airtime first,
                    # where the scheduler-visible û already carries the task's value multiplier; SAF within the task
                    mask = 0
                    for v in tr.S + tr.R:
                        mask |= tr.bit[v]
                    head = -float(tr.u_tab[mask]) / max(total, 1e-9)
                else:
                    head = total
                for rank, (_, _, v) in enumerate(airs):
                    keys.append(((head, tr.task.tid, rank), 0.0, v))
        keys.sort(key=lambda k: (k[0], k[1]))
        return [k[-1] for k in keys]

    def stats(self) -> dict:
        return dict(term_p2=self.n_term, revoked=self.n_revoked)


def make_baseline(name: str, view_select: str = "all", seed: int = 0, **wr_kw) -> Scheduler:
    """Factory for every method of the E4/E5 figures."""
    if name == "WiFetch":
        return WiFetch(WiFetchConfig(seed=seed, **wr_kw))
    if name == "SEDF-SAF":
        return WiFetch(WiFetchConfig(admission="all", view_select=view_select, prices=False, memory_price=False,
                                     phase1=False, seed=seed, name="SEDF-SAF", **wr_kw))
    if name == "TCA-batch":
        return SimpleScheduler(name, order="bundle_srpt", abandon="batch", view_select=view_select, exec_mode="batch")
    if name == "TCA-prog":
        return SimpleScheduler(name, order="bundle_srpt", abandon="task", view_select=view_select)
    if name == "TCA-prog (value-aware)":
        # R3b: Smith's rule — value · û(bundle) / remaining bundle airtime — with TCA-prog's per-task deadline,
        # progressive execution, stand-alone view selection and first-come reservation
        return SimpleScheduler(name, order="smith", abandon="task", view_select=view_select)
    if name == "SEDF-SAF (value-aware)":
        # R3b: SEDF-SAF without prices whose reservation and label order are value-aware and that drops the
        # lowest-value admitted task while the demand test fails (WiFetchConfig.value_aware_edf)
        return WiFetch(WiFetchConfig(admission="all", view_select=view_select, prices=False, memory_price=False,
                                     phase1=False, value_aware_edf=True, seed=seed, name=name, **wr_kw))
    if name == "TCA-prog (required only)":
        # same ordering (shortest remaining bundle airtime, SAF within the task), but no readiness index at all:
        # the requested set is the required views, never an optional one
        return SimpleScheduler(name, order="bundle_srpt", abandon="task", view_select="required")
    if name == "STORM-style":
        return SimpleScheduler(name, order="policy", abandon="deadline", policy=StormStyle(), view_select=view_select)
    if name == "SRPT-airtime":
        return SimpleScheduler(name, order="policy", abandon="deadline", policy=SRPTAirtime(), view_select=view_select)
    if name == "EDF-write":
        return SimpleScheduler(name, order="policy", abandon="deadline", policy=EDFWrite(), view_select=view_select)
    raise KeyError(name)


EXEC_MODE = {"TCA-batch": "batch"}
