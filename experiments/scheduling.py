"""Scheduling studies for Figures 8, 13 and 14 and Tables II and III."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.application import CLASSES, LOADS, METHODS, instance
from sim.experiments.real_common import run_job
from sim.wrsim.real_workload import MB, RealConfig, UhatReal, make_real_instance

ABLATIONS = {
    "Full": {},
    "Freeze the channel forecast": {"channel_prediction": False},
    "Add individual view values": {"dependency": False},
    "Limit bundles to one view": {"b": 1},
    "Disable continuation and termination": {"phase1": False},
    "Use batch delivery deadlines": {"deadline_mode": "batch"},
    "Use deadlines for the full view set": {"full_set_theta": True},
    "Run the GPU in batch mode": {"exec_mode": "batch"},
    "Remove the memory price": {"memory_price": False},
    "Use the mean predicted utility": {"ci_aware": False},
    "Truncate the forecast horizon": {"H": 300},
    "Price newly arriving airtime demand": {"price_arrivals": True},
    "Use index-only admission": {"joint_rollouts": False},
}
CORE = ("WiFetch", "Bundle-SRPT", "Airtime-SRPT")


def run(config, workload, seed, label, method, *, scheduler=None, engine=None, tasks=False):
    job = {
        "cfg": asdict(config),
        "seed": seed,
        "method": method,
        "view_select": "solo",
        "wr_kw": scheduler or {},
        "engine_kw": engine or {},
        "keep_tasks": True,
        "keep_admissions": bool(scheduler and scheduler.get("log_admissions")),
    }
    if scheduler and "exec_mode" in scheduler:
        job["exec_mode"] = scheduler["exec_mode"]
    result = run_job(job, workload)
    row = {"method": label, "seed": seed, "wtu": result["dca"], "gpu_late_frac": result["gpu_late_frac"]}
    row["dca"] = float(np.mean([r["u"] * r["on_time"] / r["value"] for r in result["tasks"]]))
    if tasks:
        row["tasks"] = result["tasks"]
    if "admissions" in result:
        row["admissions"] = [
            dict(a, weight=workload.tasks[a["tid"]].meta["value"]) for a in result["admissions"]
        ]
    return row


def resource(study, load, seed, memory, timing):
    config = RealConfig(kind="mixed", timing=timing, n_tasks=40, load=load, mbar=memory * MB)
    stream_mb = 8000
    methods = CORE
    if study == "all-real":
        config = replace(config, fanin_pool="realfanin", realfanin_structure="learned")
    elif study == "inference-speed":
        config = replace(config, p_real=1 / 3, kappa_st=22 * MB)
        stream_mb, methods = 120, CORE[:2]
    elif study == "held-out":
        config = replace(
            config,
            fanin_pool="realfanin",
            realfanin_protocol="strict",
            realfanin_structure="learned",
            p_real=2 / 3,
            semantic_classes=CLASSES,
        )
        stream_mb, methods = 120, METHODS
    stream = [seed, round(load * 1000), 200, 2, stream_mb, int(timing == "2b")]
    workload = make_real_instance(np.random.default_rng(stream), config)
    return [
        run(config, workload, seed, label, METHODS[label], tasks=study == "held-out") for label in methods
    ]


HELD_OUT_LOADS = (1.2, 2.0, 2.5)
# The unperturbed application run is the common origin of both sweeps.
CONDITIONS = {
    "reference": (0.0, 0),
    "sigma05": (0.05, 0),
    "sigma10": (0.10, 0),
    "sigma15": (0.15, 0),
    "sigma20": (0.20, 0),
    "age1": (0.0, 1),
    "age2": (0.0, 2),
    "age5": (0.0, 5),
}


@lru_cache
def real_cells(results_dir, min_group):
    with (Path(results_dir) / "uhat_real_table.csv").open(encoding="utf-8-sig") as f:
        return UhatReal(list(csv.DictReader(f)), min_group)


def camera_key(table, name, m, k, tin):
    # Use the same backoff cell as UhatReal.__call__.
    for key in (
        ("type_m_k_target", name, m, k, tin),
        ("type_k_target", name, -1, k, tin),
        ("type_target", name, -1, -1, tin),
    ):
        if key in table.tab and table.tab[key][0] >= table.min_group:
            return key
    return ("type", name, -1, -1, -1)


def perturb(cfg, inst, seed, sigma):
    """Perturb learned probabilities after LOOCV assembly, before applying task weights."""
    # One draw per fitted cell, shared by all methods and all noise levels.
    rng = np.random.default_rng([seed, 19, 256, 2000])
    cells = real_cells(cfg.results_dir, cfg.min_group)
    draw = {}
    for t in inst.tasks:
        w = float(t.meta["value"])
        est = t.utility_hat
        z = np.zeros(1 << t.m)
        for mask in range(1, len(z)):
            if t.meta.get("structure") == "learned":
                key = ("loo", t.meta["id"], mask)
            else:
                key = camera_key(
                    cells, t.meta["type"], t.m, mask.bit_count(), int(bool(mask & est.required_mask))
                )
            if key not in draw:
                draw[key] = float(rng.standard_normal())
            z[mask] = draw[key]
        for u in (est, t.utility_hat_lo, t.utility_hat_hi):
            u.table[:] = w * np.clip(u.table / w + sigma * z, 0.0, 1.0)


def sensitivity(seed):
    """Use the same application arrivals and channel traces throughout Fig. 8(b–d)."""
    results = []
    for setting, (sigma, age) in CONDITIONS.items():
        cfg, workload = instance(256, 2.0, seed)
        if sigma:
            perturb(cfg, workload, seed, sigma)
        lag = round(age * cfg.hold / cfg.delta)
        for label, method in METHODS.items():
            log = setting == "reference" and label == "WiFetch"
            row = run(
                cfg,
                workload,
                seed,
                label,
                method,
                scheduler={"log_admissions": True} if log else {},
                engine={"csi_lag_slots": lag},
            )
            results.append(
                dict(row, setting=setting, sigma=sigma, lag_slots=lag, lag_ms=round(lag * cfg.delta * 1000))
            )
    return results


def scheduling(study, load, seed, memory, timing):
    if study == "sensitivity":
        return sensitivity(seed)
    if study in ("all-real", "mixed", "inference-speed", "held-out"):
        return resource(study, load, seed, memory, timing)
    if study == "index":
        cfg, workload = instance(8000, load, seed)
        return [
            run(cfg, workload, seed, label, "WiFetch", scheduler=options, tasks=True)
            for label, options in (("Full", {}), ("Index-only", {"joint_rollouts": False}))
        ]
    cfg = RealConfig(kind="mixed", timing="8b", n_tasks=40, load=load)
    if study == "ablation":
        return [
            run(cfg, None, seed, label, "WiFetch", scheduler=options) for label, options in ABLATIONS.items()
        ]
    if study == "gpu":
        return [
            run(cfg, None, seed, label, "WiFetch", engine=options)
            for label, options in (
                ("independent", {"gpu_mode": "independent"}),
                ("shared, no reserve", {"gpu_mode": "shared", "gpu_reserve": False}),
                ("shared+reserve", {"gpu_mode": "shared", "gpu_reserve": True}),
            )
        ]
    raise ValueError(f"Unknown study: {study}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study",
        choices=(
            "all-real",
            "mixed",
            "inference-speed",
            "held-out",
            "index",
            "ablation",
            "gpu",
            "sensitivity",
        ),
    )
    parser.add_argument("--load", choices=LOADS, type=float)
    parser.add_argument("--memory", choices=(256, 8000), type=int)
    parser.add_argument("--timing", choices=("8b", "2b"), default="8b")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.load is None:
        args.load = 2.0 if args.study == "sensitivity" else 1.2
    budget = args.memory or (256 if args.study in ("inference-speed", "held-out", "sensitivity") else 8000)
    if args.study in ("held-out", "sensitivity") and (budget != 256 or args.timing != "8b"):
        parser.error("Figure 8 uses --memory 256 --timing 8b")
    if args.study == "held-out" and args.load not in HELD_OUT_LOADS:
        parser.error("Use load 1.2, 2.0 or 2.5 for held-out questions")
    if args.study == "sensitivity" and args.load != 2.0:
        parser.error("Use load 2.0 for sensitivity")
    records = scheduling(args.study, args.load, args.seed, budget, args.timing)
    content = json.dumps(records, ensure_ascii=False, default=lambda v: v.item())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)
