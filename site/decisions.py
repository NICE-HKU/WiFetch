"""Export controlled WiFetch schedules for the interactive mechanism diagram."""

from itertools import product

import numpy as np

from sim.wrsim.channel import MarkovChannel
from sim.wrsim.engine import Engine, SlotInstance
from sim.wrsim.model import Task, View
from sim.wrsim.real_workload import MB, RealConfig
from sim.wrsim.utility import Utility
from transport.live.schedulers import SHARED_GPU, make_scheduler


def workload(dependency, link, deadline_ms, memory_mb):
    """Three requests share an uplink and one GPU. Only A has a second input."""
    cfg = RealConfig(timing="8b", mbar=memory_mb * MB, delta=0.01, rollout_H=400)
    g, h, retained = cfg.timing_values()
    utility = (
        Utility.required_only([0, 1])
        if dependency == "pair"
        else Utility.mixed([0, 1], [0], u_req=0.86, u_max=1.0)
    )
    a = [View(0, 0, 0, 105000), View(1, 0, 1, 370000, required=dependency == "pair")]
    b = [View(2, 1, 2, 135000)]
    c = [View(3, 2, 0, 175000)]
    costs = {"kappa_st": retained, "m_ws": cfg.m_ws, "h": h}
    tasks = [
        Task(0, 0, deadline_ms / 1000, a, [g, g], utility=utility, **costs),
        Task(1, 0.04, 1.30, b, [g], **costs),
        Task(2, 0.10, 2.00, c, [g], **costs),
    ]

    # Calibrated device rates in Mbit/s. Source 2 can slow down during A's second write.
    channels = {
        0: MarkovChannel.constant(6.6512e6 / 8, cfg.delta),
        1: MarkovChannel(
            np.array([10.22, 4.392]) * 1e6 / 8, np.array([[0.995, 0.005], [0.005, 0.995]]), cfg.delta
        ),
        2: MarkovChannel.constant(6.5652e6 / 8, cfg.delta),
    }
    slots = 220
    paths = {source: np.zeros(slots, dtype=int) for source in channels}
    if link == "drop":
        paths[1][20:] = 1
    inst = SlotInstance(
        tasks, channels, paths, cfg.delta, slots, cfg.mbar, cfg.delta_g_slots * cfg.delta
    )
    return inst, cfg


def ms(seconds):
    return round(seconds * 1000, 2)


class DiagramEngine(Engine):
    """Record the simulator's decisions and service intervals without changing their order."""

    def __init__(self, inst, cfg):
        scheduler, mode = make_scheduler("WiFetch", inst, cfg, seed=0, record_epochs=False)
        super().__init__(inst, scheduler, exec_mode=mode, seed=0, quantum=10, **SHARED_GPU)
        self.bundles = []
        self.uplink = []
        self.gpu = []
        self.revoked = []
        self.blocked = {}

    def can_reserve(self, tr, vids):
        fits = super().can_reserve(tr, vids)
        if not fits:
            self.blocked.setdefault(tr.task.tid, ms(self.t))
        return fits

    def reserve(self, tr, vids):
        if not super().reserve(tr, vids):
            return False
        labels = self.sched._labels(self, tr)
        self.bundles.append(
            {
                "at": ms(self.t),
                "task": tr.task.tid,
                "views": vids,
                "due": [ms(labels[v][0]) for v in vids],
            }
        )
        return True

    def revoke(self, tr, vids, reason="revoke"):
        for vid in vids:
            if vid in tr.R:
                self.revoked.append({"at": ms(self.t), "view": vid, "reason": reason})
        super().revoke(tr, vids, reason)

    def _serve_slot(self, order):
        before = {v: self.runs[self.views[v].task].airtime[v] for v in order}
        used = super()._serve_slot(order)
        start = self.t
        for v in order:
            duration = self.runs[self.views[v].task].airtime[v] - before[v]
            if duration <= 0:
                continue
            end = start + duration
            if self.uplink and self.uplink[-1]["view"] == v and self.uplink[-1]["end"] == ms(start):
                self.uplink[-1]["end"] = ms(end)
            else:
                self.uplink.append({"view": v, "start": ms(start), "end": ms(end)})
            start = end
        return used

    def _gpu_start(self, job, start):
        super()._gpu_start(job, start)
        kind, tid, vid = job
        self.gpu.append(
            {"kind": kind, "task": tid, "view": vid, "start": ms(start), "end": ms(self.gpu_busy_until)}
        )

    def trace(self):
        self.run()
        tasks = []
        for tid, run in self.runs.items():
            tasks.append(
                {
                    "arrival": ms(run.task.arrival),
                    "deadline": ms(run.task.deadline),
                    "waiting": self.blocked.get(tid),
                    "commits": [[ms(t), v] for t, v in run.commits],
                    "stop": ms(run.term_time),
                    "reason": run.terminated_by,
                    "finish": ms(run.answer_time),
                    "used": run.used,
                    "timely": bool(run.on_time),
                }
            )
        memory = []
        for i, (t, size) in enumerate(self.mem_trace):
            promised = self.mem_cum[i + 1] - self.mem_cum[i]
            sample = [round(size / MB, 2), round(promised / MB, 2)]
            if not memory or memory[-1][1:] != sample:
                memory.append([ms(t), *sample])
        return {
            "tasks": tasks,
            "bundles": self.bundles,
            "uplink": self.uplink,
            "gpu": self.gpu,
            "revoked": self.revoked,
            "memory": memory,
        }


def schedules():
    cases = {}
    for params in product(("pair", "optional"), ("steady", "drop"), (900, 1200, 1800), (256, 8000)):
        cases["-".join(map(str, params))] = DiagramEngine(*workload(*params)).trace()
    return cases
