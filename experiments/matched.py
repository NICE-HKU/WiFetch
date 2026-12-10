"""Predict a controlled trial using its measured GPU times and shared executor."""

import argparse
import csv
from pathlib import Path

from transport.live.sim_predict import run_sim


ROOT = Path(__file__).resolve().parents[1]
LIVE_LABEL = {"Bundle-SRPT": "bundle-SRPT", "Smith bundle-SRPT": "Smith-ordered bundle-SRPT"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=int, choices=(256, 8000), default=256)
    parser.add_argument("--load", type=float, choices=(0.6, 1.2, 2.0, 2.5), default=2.0)
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument(
        "--method",
        choices=("WiFetch", "Bundle-SRPT", "Airtime-SRPT", "Smith bundle-SRPT", "Value-aware SEDF-SAF"),
        default="WiFetch",
    )
    args = parser.parse_args()
    with (ROOT / "docs/data/controlled-timing.csv").open(encoding="utf-8") as f:
        trial = next(
            r
            for r in csv.DictReader(f)
            if (float(r["memory_mb"]), float(r["load"]), int(r["seed"]), r["method"])
            == (args.memory, args.load, args.seed, args.method)
        )
    cond = f"App{args.memory}_{round(args.load * 10):02d}"
    result = run_sim(
        cond,
        args.seed,
        LIVE_LABEL.get(args.method, args.method),
        150,
        g=float(trial["view_seconds"]),
        h=float(trial["answer_seconds"]),
        nu0_from_gh=True,
    )
    print(f"{result['n_tasks']} arrivals, WTU {result['wutil']:.6f}, DCA {result['dca']:.6f}")
