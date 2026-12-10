"""Simulate an operating point in the application load sweep (Figures 6–7)."""

import argparse
import csv
import sys
from dataclasses import asdict

import numpy as np
from sim.experiments.real_common import run_job
from sim.wrsim.real_workload import MB, RealConfig, make_real_instance


LOADS = (0.6, 1.2, 2.0, 2.5)
METHODS = {
    "WiFetch": "WiFetch",
    "Bundle-SRPT": "TCA-prog",
    "Airtime-SRPT": "SRPT-airtime",
    "Smith bundle-SRPT": "TCA-prog (value-aware)",
    "Value-aware SEDF-SAF": "SEDF-SAF (value-aware)",
}
CLASSES = {
    "Object Grounding": (1.0, 2.0),
    "Quality Assessment": (1.0, 2.0),
    "Scene Comparison": (2.0, 1.0),
    "Scene Description": (4.0, 1.0),
    "Usability Assessment": (4.0, 1.0),
}


def instance(memory, load, seed):
    config = RealConfig(
        timing="8b",
        kind="mixed",
        load=load,
        mbar=memory * MB,
        n_tasks=40,
        fanin_pool="realfanin",
        realfanin_structure="learned",
        semantic_classes=CLASSES,
    )
    # The 256 MB sweep uses traffic stream 120. The final field selects 8B timing.
    stream = [seed, round(load * 1000), 200, 2, 120 if memory == 256 else 8000, 0]
    return config, make_real_instance(np.random.default_rng(stream), config)


def simulate(memory, load, seed, methods):
    config, workload = instance(memory, load, seed)
    for label in methods:
        job = dict(
            cfg=asdict(config), seed=seed, method=METHODS[label], view_select="solo", keep_tasks=True
        )
        result = run_job(job, workload)
        tasks = result["tasks"]
        dca = sum(task["on_time"] * task["u"] / task["value"] for task in tasks) / len(tasks)
        yield dict(memory_mb=memory, load=load, method=label, seed=seed, dca=dca, wtu=result["dca"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=int, choices=(256, 8000), default=256)
    parser.add_argument("--load", type=float, choices=LOADS, default=1.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    output = csv.DictWriter(
        sys.stdout, ["memory_mb", "load", "method", "seed", "dca", "wtu"], lineterminator="\n"
    )
    output.writeheader()
    output.writerows(simulate(args.memory, args.load, args.seed, args.methods))
