"""Recompute Figure 8 and Tables II and III from the recorded runs."""

from pathlib import Path

import pandas as pd

from experiments.figure8 import summarize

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


if __name__ == "__main__":
    summarize(RECORDS, DATA)
    for name, frame in (("gpu-reservation", reservation()), ("ablation", ablation())):
        frame.to_csv(DATA / f"{name}.csv", index=False, lineterminator="\n")
