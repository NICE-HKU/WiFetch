"""Compute Table I with exhaustive offline scheduling and the single-task priced DP."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from sim.experiments.e4_synth import run_gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100, help="instances per setting")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "gap.csv")
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1:
        parser.error("--seeds and --workers must be positive")
    rows, _ = run_gap(args.seeds, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("setting", "method", "n", "value", "ci95", "ratio_to_offline",
                         "ci95_ratio", "ratio_to_Lstar", "ci95_ratio_L"))
        writer.writerows(rows)
    print(args.out)


if __name__ == "__main__":
    main()
