"""Reproduce the three manuscript tables at manuscript precision."""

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


if __name__ == "__main__":
    for number, columns, records in tables():
        print("Table " + number)
        for row in [columns, *records]:
            print(" | ".join(row))
        print()
