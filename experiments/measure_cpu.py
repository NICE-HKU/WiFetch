"""Profile the same scheduler and burst workload as Figure 13 on the local CPU."""
import csv

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from sim.experiments import r1_overhead
from sim.wrsim.real_workload import RealConfig


def config_8b(**kwargs):
    return RealConfig(**(kwargs | {"timing": "8b"}))


def measure_grid(path, grid, measure, keys):
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {tuple(str(r[k]) for k in keys) for r in rows}
    for point in grid:
        if tuple(map(str, point)) in done:
            continue
        print(path.stem, point, flush=True)
        rows.append(measure(*point))
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


def main():
    out = ROOT / "runs" / "cpu"
    out.mkdir(parents=True, exist_ok=True)
    r1_overhead.RealConfig = config_8b

    measure_grid(out/"r1_overhead.csv", [(method, n) for method in r1_overhead.METHODS[:2] for n in r1_overhead.NS],
                 r1_overhead.measure, ["method", "N"])


if __name__ == "__main__":
    main()

