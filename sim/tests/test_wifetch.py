"""Unit tests for the scheduler stack (run: python -m sim.tests.test_wifetch, or pytest).

Includes the Proposition 4(ii) 'no regression at low load' check: constant rates,
lambda = mu = 0, required views, a jointly feasible task set -> every task admitted,
nothing revoked, every deadline met.
"""
from __future__ import annotations

import math

import numpy as np

from sim.wrsim.channel import MarkovChannel, SoloTables, expm
from sim.wrsim.engine import Engine, SlotInstance
from sim.wrsim.exact import (DPPricedScheduler, lagrangian_bound, make_small_instance, offline_optimum,
                             realised_value)
from sim.wrsim.model import Task, View
from sim.wrsim.pipeline import answer_times, prefix_outcome
from sim.wrsim.rollout import RolloutConfig, RolloutProblem, RTask, RView, pad_channels, theta_table
from sim.wrsim.utility import AnswerStep, Utility
from sim.wrsim.wifetch import WiFetch, WiFetchConfig
from sim.wrsim.baselines import make_baseline


def _const_instance(rng, K=6, m=3, delta=0.004, rho=5e6, slack=1.3):
    """Required-view tasks on constant channels, released one after another so that the
    SEDF-SAF schedule is feasible with margin (each task's deadline leaves `slack` x its own
    bundle airtime after the previous task's deadline)."""
    channels = {i: MarkovChannel.constant(rho * (1 + 0.5 * (i % 3)), delta) for i in range(K * m)}
    tasks, vid, t_prev = [], 0, 0.0
    g, h = 0.02, 0.01
    for k in range(K):
        srcs = list(range(k * m, (k + 1) * m))
        sizes = rng.uniform(100e3, 300e3, m)
        views = [View(vid + j, k, srcs[j], float(sizes[j])) for j in range(m)]
        air = sum(sizes[j] / channels[srcs[j]].rates[0] for j in range(m))
        a = t_prev * 0.5 + k * 0.01
        D = max(t_prev, a) + slack * air + m * g + h + 3 * delta
        tasks.append(Task(k, a, D, views, g=[g] * m, h=h))
        t_prev = D
        vid += m
    n_slots = int(math.ceil(t_prev / delta)) + 30
    paths = {i: np.zeros(n_slots, dtype=np.int64) for i in channels}
    return SlotInstance(tasks, channels, paths, delta, n_slots, mbar=math.inf, delta_g=2 * delta)


def test_prefix_outcome_matches_lemma():
    T = Task(9, 0, math.inf, [View(10, 9, 0, 1), View(11, 9, 1, 1), View(12, 9, 2, 1)], g=[3, 2, 4], h=1)
    taus = np.array([[0.0, 10.0, 11.0]])
    bits = np.array([[T.utility.bit(10), T.utility.bit(11), T.utility.bit(12)]])
    o = prefix_outcome(taus, bits, np.array([3, 2, 4.0]), T.answer_step.table(3), T.utility.table, 100.0)
    fp, fb, n = answer_times(T, [(0.0, 10), (10.0, 11), (11.0, 12)])
    assert o["nstar"][0] == 3 and abs(o["T_ans"][0] - fp) < 1e-9, (o, fp)
    ob = prefix_outcome(taus, bits, np.array([3, 2, 4.0]), T.answer_step.table(3), T.utility.table, 100.0, "batch")
    assert abs(ob["T_ans"][0] - fb) < 1e-9
    # deadline fallback: with D = 15 only the first two views can be used (f_2 = 12, +h = 13 <= 15; f_3 = 16)
    ut = Utility.mixed([10, 11, 12], [10], 0.5, 0.9)
    o2 = prefix_outcome(taus, bits, np.array([3, 2, 4.0]), T.answer_step.table(3), ut.table, 15.0)
    assert o2["nstar"][0] == 2 and abs(o2["u"][0] - ut.value([10, 11])) < 1e-12


def test_solo_tables_constant_channel():
    ch = MarkovChannel.constant(1000.0, 0.01)          # 10 bytes per slot
    st = SoloTables(ch, 50, 1.0)
    assert st.q(5, 0, 50.0) == 1.0 and st.q(4, 0, 50.0) == 0.0
    assert st.airtime_quantile(0, 50.0, 0.9) == 5
    P = np.array([[0.9, 0.1], [0.2, 0.8]])
    ch2 = MarkovChannel([1000.0, 200.0], P, 0.01)
    st2 = SoloTables(ch2, 50, 1.0)
    q = [st2.q(n, 0, 50.0) for n in range(0, 20)]
    assert all(b >= a for a, b in zip(q, q[1:])) and q[5] > 0.5 and q[19] > q[5]
    E = expm(np.array([[-1.0, 1.0], [2.0, -2.0]]) * 0.1)
    assert np.allclose(E.sum(axis=1), 1.0)


def test_rollout_deterministic_matches_engine():
    rng = np.random.default_rng(0)
    inst = _const_instance(rng, K=3)
    sch = make_baseline("SEDF-SAF")
    eng = Engine(inst, sch)
    m = eng.run()
    assert m.coverage == 1.0 and m.revoked == 0
    # rollout of the same instance from t = 0 with all views admitted: q = 1 everywhere
    t0 = 0.0
    views, tasks, srcs = [], [], {}
    for ti, k in enumerate(inst.tasks):
        ut = k.utility
        th = theta_table(k.deadline, np.array(k.g), k.h_of, k.m)
        tasks.append(RTask(tid=k.tid, D=k.deadline, g=np.array(k.g), h_tab=k.answer_step.table(k.m), u_tab=ut.table,
                           known_tau=np.zeros(0), known_bits=np.zeros(0, dtype=np.int64), theta_tab=th,
                           T_now=t0, u_now=0.0))
        for v in k.views:
            srcs.setdefault(v.source, len(srcs))
            views.append(RView(v.vid, ti, srcs[v.source], v.size, v.size, True, ut.bit(v.vid)))
    rate_tab, cumP = pad_channels([inst.channels[s] for s in srcs])
    prob = RolloutProblem(t0, views, tasks, rate_tab, cumP, np.zeros(len(srcs), dtype=np.int64),
                          RolloutConfig(R=4, H=inst.n_slots, delta=inst.delta))
    # tasks arrive later in the engine; the rollout releases them all at t0, which is only more demanding
    res = prob.run(rng)
    assert np.all(res.q == 1.0), res.q
    assert all(abs(res.Eu[ti] - inst.tasks[ti].utility.max_value()) < 1e-12 for ti in range(len(inst.tasks)))


def test_no_regression_at_low_load():
    """Proposition 4(ii)."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        inst = _const_instance(rng, K=6, m=3)
        cfg = WiFetchConfig(prices=False, memory_price=False, lam0=0.0, mu0=0.0, b=3, R=4, seed=seed)
        sch = WiFetch(cfg)
        eng = Engine(inst, sch)
        m = eng.run()
        runs = eng.runs
        assert m.coverage == 1.0, (seed, m)
        assert m.revoked == 0, (seed, m.revoked)
        assert all(tr.n_bundles == 1 and len(tr.S) == tr.m for tr in runs.values()), seed
        assert all(tr.terminated_by == "complete" for tr in runs.values()), [tr.terminated_by for tr in runs.values()]
        assert sch.n_term_p1 == 0 and sch.n_term_p2 == 0 and sch.n_rejected_joint == 0
        assert sch.lam == 0.0 and sch.mu == 0.0


def test_memory_capacity_gates_reservation():
    rng = np.random.default_rng(1)
    inst = _const_instance(rng, K=3, m=2)
    for k in inst.tasks:
        k.m_ws = 1.0e6
        k.kappa_st = 0.5e6
    # room for one task (workspace 1 MB + two views + their future model state 2 x 0.5 MB), not two
    inst.mbar = 3.2e6
    eng = Engine(inst, make_baseline("SEDF-SAF"))
    eng.sched.on_start(eng)
    eng.t = 0.0
    from sim.wrsim.engine import TaskRun
    tr0, tr1 = TaskRun(inst.tasks[0]), TaskRun(inst.tasks[1])
    eng.runs = {0: tr0, 1: tr1}
    assert eng.reserve(tr0, list(tr0.P))
    assert eng.memory_total() == 1.0e6 + sum(v.size for v in inst.tasks[0].views)
    assert not eng.reserve(tr1, list(tr1.P))
    eng.revoke(tr0, list(tr0.R))
    assert eng.memory_total() == 1.0e6 + sum(v.size for v in inst.tasks[0].views)   # draining still held
    eng.t = inst.delta_g + 1e-6
    eng._executor_step()
    assert abs(eng.memory_total() - 1.0e6) < 1e-6


def test_exact_bounds_small_instance():
    rng = np.random.default_rng(3)
    inst = make_small_instance(rng, K=2, m=2, H=12)
    Lstar, lam_star, _ = lagrangian_bound(inst)
    off = offline_optimum(inst)
    eng = Engine(inst, WiFetch(WiFetchConfig(R=16, H=20, seed=0)), carry_over=False)
    eng.run()
    J = realised_value(eng)
    eng2 = Engine(inst, DPPricedScheduler(lam_star), carry_over=False)
    eng2.run()
    J2 = realised_value(eng2)
    assert off <= sum(k.utility.max_value() for k in inst.tasks) + 1e-9
    assert J <= off + 1e-9 and J2 <= off + 1e-9, (J, J2, off)
    assert Lstar >= 0 and lam_star >= 0


def test_decision_latency():
    """R1: with mult = 0 the engine is the default one; with a constant T_dec every epoch is applied ceil(T/delta)
    slots after its trigger and the grant order is frozen meanwhile; the sampler reproduces the table's median / P95
    and interpolates on the log scale."""
    from sim.wrsim.engine import DecisionLatency
    rng = np.random.default_rng(0)
    inst = _const_instance(rng, K=4, m=2)
    m0 = Engine(inst, make_baseline("SEDF-SAF"), decision_latency=None).run()
    m1 = Engine(inst, make_baseline("SEDF-SAF"), decision_latency=dict(kind="const", value=0.05, mult=0.0)).run()
    assert (m0.dca, m0.waf, m0.total_airtime) == (m1.dca, m1.waf, m1.total_airtime)
    eng = Engine(inst, make_baseline("SEDF-SAF"), decision_latency=dict(kind="const", value=5.5 * inst.delta))
    m2 = eng.run()
    assert eng.dec_stats()["n"] >= 1 and eng.dec_pending_slots >= 6 * eng.dec_stats()["n"] - 6, eng.dec_stats()
    assert all(abs(x - 5.5 * inst.delta) < 1e-12 for x in eng.dec_lags)
    assert m2.coverage <= m0.coverage + 1e-12 and m2.dca <= m0.dca + 1e-12   # latency never helps a feasible schedule
    # a 2-second latency on 1.3 x-slack deadlines loses tasks (the first admission is late by 2 s)
    m3 = Engine(inst, make_baseline("SEDF-SAF"), decision_latency=dict(kind="const", value=2.0)).run()
    assert m3.coverage < m0.coverage
    dl = DecisionLatency(dict(kind="table", table=[(10, 0.05, 0.10), (40, 0.10, 0.40)], mult=1.0), seed=3)
    med, p95 = dl.params(10)
    assert abs(med - 0.05) < 1e-12 and abs(p95 - 0.10) < 1e-12
    med, p95 = dl.params(20)        # log-linear interpolation
    assert abs(med - math.exp(np.interp(20, [10, 40], np.log([0.05, 0.10])))) < 1e-12
    assert dl.params(100) == dl.params(40) and dl.params(1) == dl.params(10)   # clamped
    draws = np.array([dl.sample(40) for _ in range(20000)])
    assert abs(np.median(draws) - 0.10) < 0.005 and abs(np.percentile(draws, 95) - 0.40) < 0.03, (np.median(draws), np.percentile(draws, 95))
    assert DecisionLatency(dict(kind="const", value=0.1, mult=2.0)).sample(5) == 0.2


def test_e1_e3_still_run():
    import subprocess, sys
    r = subprocess.run([sys.executable, "-m", "sim.selftest"], capture_output=True, text=True)
    assert "ALL OK" in r.stdout, r.stdout + r.stderr


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("  ok  ", name)
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print("  FAIL", name, repr(e))
    print("ALL OK" if fails == 0 else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
