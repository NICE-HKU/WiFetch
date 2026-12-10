"""Reproduce the four manuscript tables at the published precision."""

import csv
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "docs/data"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def tables():
    exact = read("offline-optimum")
    indexed = {(r["setting"], r["method"]): r for r in exact}
    rows = []
    for setting in dict.fromkeys(r["setting"] for r in exact):
        full, priced = indexed[setting, "WiFetch"], indexed[setting, "DP-priced (λ*)"]
        rows.append(
            [setting]
            + [
                f"{float(v):.3f}"
                for v in (full["ratio_to_offline"], priced["ratio_to_offline"], full["ratio_to_Lstar"])
            ]
        )
    yield "I", ["Configuration", "WiFetch / optimum", "Priced / optimum", "WiFetch / bound"], rows
    reserve = {r["setting"]: r for r in read("gpu-reservation")}
    yield (
        "II",
        ["GPU execution", "DCA (%)", "Answered late (%)"],
        [
            [name, *(f"{100 * float(reserve[name][k]):.1f}" for k in ("dca", "gpu_late_frac"))]
            for name in ("independent", "shared, no reserve", "shared+reserve")
        ],
    )
    yield (
        "III",
        ["Scheduler component", "Load 1.2", "Load 2.0"],
        [
            [r["component"], *(f"{float(r['8B_load' + load + '_delta']):+.3f}" for load in ("1.2", "2.0"))]
            for r in read("ablation")
        ],
    )
    means = {(r["timing"], r["load"], r["method"]): float(r["dca_weighted"]) for r in read("heldout-means")}
    rows = []
    for r in sorted(read("heldout-intervals"), key=lambda v: (-int(v["timing"][:-1]), float(v["load"]))):
        timing, load = r["timing"], r["load"]
        intervals = [
            f"[{float(r[key + '_ci_lo']):.3f}, {float(r[key + '_ci_hi']):.3f}]" for key in ("seed", "group")
        ]
        rows.append(
            [
                timing.upper(),
                load,
                *(f"{means[timing, load, m]:.3f}" for m in ("WiFetch", "bundle-SRPT")),
                *intervals,
            ]
        )
    yield "IV", ["Timing", "Load", "WiFetch WTU", "Bundle WTU", "Seed interval", "Group interval"], rows


if __name__ == "__main__":
    for number, columns, records in tables():
        print("Table " + number)
        for row in [columns, *records]:
            print(" | ".join(row))
        print()
