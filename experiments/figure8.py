"""Run the five policies on the paired application workloads of Figure 8."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from experiments.scheduling import HELD_OUT_LOADS, resource, sensitivity


def admission_samples(seed, admissions):
    """Timely utility counts admissions. Commit rates count individual writes."""
    for index, event in enumerate(admissions):
        weight = event["weight"]
        expected = event["eu_point"] / weight
        actual = event["on_time"] * event["u_real"] / weight
        yield seed, index, "Timely utility", expected, actual
        for q, committed, reason in zip(event["q"], event["committed"], event["cancel"]):
            yield seed, index, "Commit (all)", q, int(committed)
            if reason not in ("phase1", "phase2") and not reason.startswith(("p1_", "p2_")):
                yield seed, index, "Commit (kept)", q, int(committed)


def run_seed(seed):
    tasks, sweep, samples = [], [], []
    for load in HELD_OUT_LOADS:
        for result in resource("held-out", load, seed, 256, "8b"):
            for task in result["tasks"]:
                if task["src"] == "realfanin":
                    group = "fanin:" + task["id"]
                else:
                    group = "realvg:" + task["id"].split("@", 1)[1]
                tasks.append(
                    (load, result["method"], seed, group, task["value"], task["on_time"] * task["u"])
                )
    for row in sensitivity(seed):
        if "admissions" in row:
            samples.extend(admission_samples(seed, row["admissions"]))
        sweep.append(tuple(row[k] for k in SWEEP_COLUMNS))
    return tasks, sweep, samples


TASK_COLUMNS = ["load", "method", "seed", "group", "weight", "reward"]
SWEEP_COLUMNS = ["setting", "method", "seed", "sigma", "lag_slots", "lag_ms", "wtu", "dca"]
SAMPLE_COLUMNS = ["seed", "admission", "series", "predicted", "observed"]


def store(frame, path):
    frame.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")


def mean_wtu(runs, keys):
    result = runs.groupby(keys, sort=False).wtu.agg(["count", "mean", "sem"]).reset_index()
    result["ci95"] = t.ppf(0.975, result["count"] - 1) * result.pop("sem")
    result["lo"] = result["mean"] - result.ci95
    result["hi"] = result["mean"] + result.ci95
    return result


def summarize(records, data):
    tasks = pd.read_csv(records / "heldout.csv.gz")
    tasks["dca"] = tasks.reward / tasks.weight
    held = (
        tasks.groupby(["load", "method", "seed"], sort=False)
        .agg(wtu=("reward", "mean"), dca=("dca", "mean"))
        .reset_index()
    )
    store(held, data / "heldout-runs.csv")
    store(mean_wtu(held, ["load", "method"]), data / "heldout-means.csv")

    samples = pd.read_csv(data / "admission-samples.csv")
    samples["bin"] = np.minimum((samples.predicted * 10).astype(int), 9)
    bins = (
        samples.groupby(["series", "bin"])
        .agg(n=("predicted", "size"), predicted=("predicted", "mean"), observed=("observed", "mean"))
        .reset_index()
    )
    store(bins, data / "admission-bins.csv")

    sweep = pd.read_csv(data / "sensitivity-runs.csv")
    store(mean_wtu(sweep, ["setting", "sigma", "lag_ms", "method"]), data / "sensitivity.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("runs/figure8"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks, sweep, samples = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for held_rows, sweep_rows, obs in pool.map(run_seed, range(80)):
            tasks.extend(held_rows)
            sweep.extend(sweep_rows)
            samples.extend(obs)
    store(pd.DataFrame(tasks, columns=TASK_COLUMNS), args.out / "heldout.csv.gz")
    store(pd.DataFrame(sweep, columns=SWEEP_COLUMNS), args.out / "sensitivity-runs.csv")
    store(pd.DataFrame(samples, columns=SAMPLE_COLUMNS), args.out / "admission-samples.csv")
    summarize(args.out, args.out)
    from experiments.plot import heldout_sensitivity

    heldout_sensitivity(args.out).savefig(args.out / "fig_heldout_sensitivity.pdf")
