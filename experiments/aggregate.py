"""Recompute Tables II–IV from paired seeds and held-out question groups."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "experiments/records"
DATA = ROOT / "docs/data"


def reservation():
    raw = pd.read_csv(RECORDS / "gpu-reservation.csv.gz")
    return (
        raw.groupby("setting", sort=False)
        .agg(n=("seed", "count"), dca=("dca", "mean"), gpu_late_frac=("gpu_late_frac", "mean"))
        .reset_index()
    )


ABLATIONS = (
    "Freeze the channel forecast",
    "Add individual view values",
    "Limit bundles to one view",
    "Disable continuation and termination",
    "Use batch delivery deadlines",
    "Use deadlines for the full view set",
    "Run the GPU in batch mode",
    "Remove the memory price",
    "Use the mean predicted utility",
    "Truncate the forecast horizon",
    "Price newly arriving airtime demand",
    "Use index-only admission",
)


def ablation():
    raw = pd.read_csv(RECORDS / "ablation.csv.gz")
    paired = raw.pivot(index=["load", "seed"], columns="component", values="dca")
    deltas = paired.subtract(paired["Full"], axis=0).groupby(level="load").mean().T.loc[list(ABLATIONS)]
    deltas.columns = [f"8B_load{load}_delta" for load in deltas.columns]
    return deltas.reset_index()


def heldout():
    raw = pd.read_csv(RECORDS / "heldout.csv.gz")
    rng = np.random.default_rng(20261110)
    means, intervals = [], []
    for (timing, load), cell in raw.groupby(["timing", "load"], sort=True):
        records = {method: subset.reset_index(drop=True) for method, subset in cell.groupby("method")}
        wifetch = records["WiFetch"]
        for method in ("WiFetch", "Bundle-SRPT"):
            seeds = records[method].groupby("seed").reward.mean()
            means.append(
                dict(
                    timing=timing,
                    load=load,
                    method=method.replace("Bundle", "bundle"),
                    n_seeds=len(seeds),
                    dca_weighted=seeds.mean(),
                )
            )
        # The paired study resamples groups separately for each baseline and metric.
        for baseline in ("Bundle-SRPT", "Smith bundle-SRPT", "Value-aware SEDF-SAF"):
            pair = records[baseline]
            for weighted in (True, False):
                differences = wifetch.reward - pair.reward
                if not weighted:
                    differences = differences / wifetch.weight
                per_seed = differences.groupby(wifetch.seed).mean()
                groups = differences.groupby(wifetch.group, sort=True).agg(["sum", "count"])
                n = len(groups)
                draws = rng.multinomial(n, np.full(n, 1 / n), size=2000)
                boot = (draws @ groups["sum"].to_numpy()) / (draws @ groups["count"].to_numpy())
                if weighted and baseline == "Bundle-SRPT":
                    ci = 1.96 * per_seed.sem()
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    intervals.append(
                        dict(
                            timing=timing,
                            load=load,
                            A="WiFetch",
                            B="bundle-SRPT",
                            seed_ci_lo=per_seed.mean() - ci,
                            seed_ci_hi=per_seed.mean() + ci,
                            group_ci_lo=lo,
                            group_ci_hi=hi,
                        )
                    )
    return pd.DataFrame(means), pd.DataFrame(intervals)


if __name__ == "__main__":
    fitted, intervals = heldout()
    for name, frame in (
        ("gpu-reservation", reservation()),
        ("ablation", ablation()),
        ("heldout-means", fitted),
        ("heldout-intervals", intervals),
    ):
        frame.to_csv(DATA / f"{name}.csv", index=False, lineterminator="\n")
