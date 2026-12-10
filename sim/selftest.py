"""Deterministic checks of request ordering and progressive completion times."""
from __future__ import annotations

import math

from sim.wrsim import (ConstantRate, Instance, Task, View, StormStyle, SRPTAirtime, SEDFSAF,
                       simulate, answer_times)

MS = 1e-3
MBPS = 1e6 / 8  # bytes per second per Mbit/s


def motivating_example():
    # Task A: a1 200KB from UAV1 @40Mbps (40ms), a2 100KB from UAV2 @2Mbps (400ms, optional)
    # Task B: b1 400KB (80ms), b2 300KB (60ms) both @40Mbps. D=300ms, g=50ms, h=30ms.
    a1 = View(0, 0, 1, 200e3, required=True)
    a2 = View(1, 0, 2, 100e3, required=False)
    b1 = View(2, 1, 3, 400e3)
    b2 = View(3, 1, 4, 300e3)
    A = Task(0, 0.0, 300 * MS, [a1, a2], g=[50 * MS, 50 * MS], h=30 * MS)
    B = Task(1, 0.0, 300 * MS, [b1, b2], g=[50 * MS, 50 * MS], h=30 * MS)
    rates = {1: ConstantRate(40 * MBPS), 2: ConstantRate(2 * MBPS),
             3: ConstantRate(40 * MBPS), 4: ConstantRate(40 * MBPS)}
    return Instance([A, B], rates, name="table2")


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    return cond


def main():
    ok = True
    inst = motivating_example()
    # Row 1: STORM-style, nothing commits by 300 ms (a2 holds the channel).
    r = simulate(inst, StormStyle(), exec_mode="batch", abandon="none", horizon=300 * MS)
    ok &= check(all(not t.commits for t in r.tasks.values()), "STORM-style: no commit before 300 ms")
    # Rows 2-3: SRPT-airtime: a1@40, b2@100, b1@180; B answers at 260 (prog) / 310 (batch).
    r = simulate(inst, SRPTAirtime(), exec_mode="progressive", abandon="none", horizon=300 * MS)
    ca = dict((vid, tau) for tau, vid in r.tasks[0].commits)
    cb = dict((vid, tau) for tau, vid in r.tasks[1].commits)
    ok &= check(abs(ca[0] - 40 * MS) < 1e-9 and abs(cb[3] - 100 * MS) < 1e-9 and abs(cb[2] - 180 * MS) < 1e-9,
                "SRPT-airtime commits a1@40, b2@100, b1@180 ms")
    ok &= check(abs(r.tasks[1].f_prog - 260 * MS) < 1e-9, "task B progressive answer at 260 ms")
    ok &= check(abs(r.tasks[1].f_batch - 310 * MS) < 1e-9, "task B batch answer at 310 ms")
    ok &= check(r.tasks[1].on_time_prog and not r.tasks[1].on_time_batch, "B on time progressive, late batch")
    # Row 5: SEDF-SAF: b2@60, a1@100, b1@180 (a2 is optional; it is not admitted here)
    inst2 = motivating_example()
    inst2.tasks[0].views = [inst2.tasks[0].views[0]]  # admission would reject a2; drop it
    r = simulate(inst2, SEDFSAF(), exec_mode="progressive", abandon="staged")
    cb = dict((vid, tau) for tau, vid in r.tasks[1].commits)
    ca = dict((vid, tau) for tau, vid in r.tasks[0].commits)
    ok &= check(abs(cb[3] - 60 * MS) < 1e-9 and abs(ca[0] - 100 * MS) < 1e-9 and abs(cb[2] - 180 * MS) < 1e-9,
                "SEDF-SAF commits b2@60, a1@100, b1@180 ms")
    ok &= check(abs(r.tasks[0].f_prog - 180 * MS) < 1e-9 and abs(r.tasks[1].f_prog - 260 * MS) < 1e-9,
                "SEDF-SAF answers A@180, B@260 ms")
    # Lemma 'Answer time' on an arbitrary commit vector
    T = Task(9, 0, math.inf, [View(10, 9, 0, 1), View(11, 9, 1, 1), View(12, 9, 2, 1)], g=[3, 2, 4], h=1)
    fp, fb, n = answer_times(T, [(0.0, 10), (10.0, 11), (11.0, 12)])
    ok &= check(n == 3 and fb == 11 + 9 + 1 and fp == 1 + max(0 + 9, 10 + 6, 11 + 4),
                "answer_times matches the lemma (prog 17, batch 21)")
    red = fb - fp
    ok &= check(0 <= red <= 3 + 2 + 1e-12, "F_batch - F_prog within [0, sum_{l<m} g_l]")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
