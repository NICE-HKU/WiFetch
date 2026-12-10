"""Scheduling studies for Figures 12, 13 and 19 and Tables II–IV."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from experiments.application import CLASSES, LOADS, METHODS, instance
from sim.experiments.real_common import run_job
from sim.wrsim.real_workload import MB, RealConfig, make_real_instance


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
    job = dict(
        cfg=asdict(config),
        seed=seed,
        method=method,
        view_select="solo",
        wr_kw=scheduler or {},
        engine_kw=engine or {},
        keep_tasks=True,
        keep_admissions=bool(scheduler and scheduler.get("log_admissions")),
    )
    if scheduler and "exec_mode" in scheduler:
        job["exec_mode"] = scheduler["exec_mode"]
    result = run_job(job, workload)
    row = dict(method=label, seed=seed, wtu=result["dca"], gpu_late_frac=result["gpu_late_frac"])
    row["dca"] = float(np.mean([r["u"] * r["on_time"] / r["value"] for r in result["tasks"]]))
    if tasks:
        row["tasks"] = result["tasks"]
    if "admissions" in result:
        row["admissions"] = result["admissions"]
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
        stream_mb, methods = 120, ("WiFetch", "Bundle-SRPT", "Smith bundle-SRPT", "Value-aware SEDF-SAF")
    stream = [seed, round(load * 1000), 200, 2, stream_mb, int(timing == "2b")]
    workload = make_real_instance(np.random.default_rng(stream), config)
    return [
        run(config, workload, seed, label, METHODS[label], tasks=study == "held-out") for label in methods
    ]


def scheduling(study, load, seed, memory, timing):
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
            run(cfg, None, seed, label, "WiFetch", scheduler=options)
            for label, options in ABLATIONS.items()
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
    if load == 2.0:
        cfg = replace(
            cfg,
            kind="synth",
            p_real=0.0,
            hold=2.0,
            rate_ratio=30.0,
            value_mult="twotier",
            deadline_classes=(1.0, 2.0, 4.0),
            mbar=500 * MB,
            kappa_st=115 * MB,
        )
    results = []
    for label, method in (("WiFetch", "WiFetch"), ("Bundle-SRPT", "TCA-prog"), ("SEDF-SAF", "SEDF-SAF")):
        for scale in (None, 0.5, 0.8, 1.0, 1.25):
            adjusted = cfg if scale is None else replace(cfg, uhat_scale=scale, uhat_noise=0.1)
            row = run(
                adjusted,
                None,
                seed,
                label,
                method,
                scheduler={"log_admissions": True} if label == "WiFetch" and scale is None else {},
            )
            results.append(dict(row, utility_scale=scale))
        for lag in (1, 2, 5):
            rows = run(
                cfg, None, seed, label, method, engine={"csi_lag_slots": round(lag * cfg.hold / cfg.delta)}
            )
            results.append(dict(rows, observation_age=lag))
    return results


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
    parser.add_argument("--load", choices=LOADS, type=float, default=1.2)
    parser.add_argument("--memory", choices=(256, 8000), type=int)
    parser.add_argument("--timing", choices=("8b", "2b"), default="8b")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    budget = args.memory or (256 if args.study in ("inference-speed", "held-out") else 8000)
    records = scheduling(args.study, args.load, args.seed, budget, args.timing)
    content = json.dumps(records, ensure_ascii=False, default=lambda v: v.item())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)
