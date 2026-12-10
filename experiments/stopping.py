"""Post-commit continuation policies for Figure 11."""

import argparse
import csv
import sys
from collections import Counter

from experiments.application import instance
from sim.wrsim.engine import Engine
from sim.wrsim.wifetch import WiFetch, WiFetchConfig


def comparison(tr):
    return tr.m == 2 and tr.task.meta["type"] == "Scene Comparison"


class StopAtCommit(Engine):
    def _commit(self, tr, vid, tau):
        super()._commit(tr, vid, tau)
        if comparison(tr) and len(tr.S) == 1:
            slot_start = self.t
            self.t = tau
            self.terminate(tr, "first_view")
            self.t = slot_start


class TrySecond(WiFetch):
    def _phase1(self, eng):
        order = self.A.copy()
        self.held = {
            tid: list(eng.runs[tid].R)
            for tid in order
            if comparison(eng.runs[tid]) and len(eng.runs[tid].S) == 1 and eng.runs[tid].R
        }
        self.A = [tid for tid in order if tid not in self.held]
        super()._phase1(eng)
        self.A = [tid for tid in order if tid in self.A or tid in self.held]
        self.held = {}

    def _rollout(self, eng, bundles, **kwargs):
        # Other tasks see the radio demand of the second transfers during joint review.
        return super()._rollout(eng, {**bundles, **self.held}, **kwargs)

    def _phase2(self, eng):
        waiting = []
        for tr in eng.active_runs():
            if not comparison(tr) or len(tr.S) != 1 or tr.R or not tr.P:
                continue
            if self._theta_tab(tr, 2)[2, 1] < eng.t - 1e-9:
                eng.terminate(tr, "second_expired")
                continue
            tid = tr.task.tid
            bundles = {i: list(eng.runs[i].R) for i in self.A}
            bundles[tid] = list(tr.P)
            if eng.can_reserve(tr, tr.P) and self.demand_ok(eng, bundles):
                eng.reserve(tr, bundles[tid])
                self.A.append(tid)
                tr.admitted = True
                self.n_admitted += 1
            else:
                waiting.append((tr, tr.P))
                tr.P = []
        super()._phase2(eng)
        for tr, pending in waiting:
            tr.P = pending


def measure(load, seed):
    cfg, inst = instance(8000, load, seed)
    for rule, engine, policy in (
        ("Adaptive", Engine, WiFetch),
        ("Stop after one", StopAtCommit, WiFetch),
        ("Try second", Engine, TrySecond),
    ):
        scheduler = policy(
            WiFetchConfig(
                H=cfg.rollout_H,
                seed=seed,
                lam0=inst.meta["lam0"],
                lam_floor_optional=inst.meta["lam_floor"],
                mu0=inst.meta["mu0"],
                overload_rule=cfg.overload_rule,
            )
        )
        eng = engine(inst, scheduler)
        result = eng.run()
        tasks = [eng.runs[t.tid] for t in inst.tasks]
        pairs = [t for t in tasks if comparison(t)]
        counts = Counter(t.n_used for t in pairs if t.on_time)
        yield dict(
            load=load,
            seed=seed,
            method=rule,
            wtu=result.dca,
            dca=sum(t.u_real * t.on_time / t.task.meta["value"] for t in tasks) / len(tasks),
            comparisons=len(pairs),
            scene_dca=sum(t.u_real * t.on_time for t in pairs) / len(pairs),
            one=counts[1] / len(pairs),
            two=counts[2] / len(pairs),
            air_ms=1000 * sum(sum(t.airtime.values()) for t in pairs) / len(pairs),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", type=float, choices=(0.6, 2.0), default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = list(measure(args.load, args.seed))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
