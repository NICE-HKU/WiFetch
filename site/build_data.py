"""Build the project page from the released application records and Wi-Fi events."""

import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decisions import schedules

from experiments.tables import tables

DATA = ROOT / "docs/data"
TRACE = ROOT / "ota/recordings/trace"
METHODS = (
    ("WiFetch", "wifetch"),
    ("Bundle-SRPT", "bundle-srpt"),
    ("Airtime-SRPT", "airtime-srpt"),
    ("Smith bundle-SRPT", "smith"),
    ("Value-aware SEDF-SAF", "value-aware"),
)
DEVICES = ("agx", "nano1", "nano2")
END = 155


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write(filename, rows):
    with (DATA / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, group, metric):
    samples = defaultdict(list)
    for row in rows:
        samples[tuple(row[k] for k in group)].append(float(row[metric]))
    result = []
    for key, values in sorted(samples.items()):
        n = len(values)
        result.append(
            dict(
                zip(group, key),
                metric=metric,
                n=n,
                mean=fmean(values),
                ci95=float(t.ppf(0.975, n - 1)) * stdev(values) / math.sqrt(n),
            )
        )
    return result


def application():
    runs = read(DATA / "application-runs.csv")
    keys = ("layer", "memory_mb", "load", "method")
    curves = [row for metric in ("wtu", "dca") for row in summarize(runs, keys, metric)]
    write("application.csv", curves)
    write(
        "class-completion.csv",
        summarize(read(DATA / "application-classes.csv"), ("method", "group"), "ontime"),
    )
    overall = []
    for layer in ("simulation", "live T1", "Wi-Fi"):
        means = {
            method: fmean(
                r["mean"]
                for r in curves
                if r["layer"] == layer and r["metric"] == "wtu" and r["method"] == method
            )
            for method, _ in METHODS
        }
        reference = max((method for method in means if method != "WiFetch"), key=means.get)
        overall.append(
            {
                "layer": layer,
                "wifetch": means["WiFetch"],
                "baseline": reference,
                "baseline_wtu": means[reference],
                "gain_percent": 100 * (means["WiFetch"] / means[reference] - 1),
            }
        )
    write("mean-utility.csv", overall)
    return curves, overall


def replay():
    budgets, activity_rows, timeline_rows = {}, [], []
    for memory in (256, 8000):
        series = {}
        for method, slug in METHODS:
            prefix = f"{memory}-{slug}"
            tasks = read(TRACE / f"{prefix}-tasks.csv.gz")
            grants = read(TRACE / f"{prefix}-transport_grants.csv.gz")
            windows = [{"grants": [0, 0, 0], "bytes": [0, 0, 0], "correct": 0} for _ in range(END)]
            for grant in grants:
                source = int(grant["source"])
                sent = float(grant["t_sent"])
                if 0 <= sent <= END:
                    windows[max(0, math.ceil(sent) - 1)]["grants"][source] += 1
                if grant["t_last_byte"]:
                    last = float(grant["t_last_byte"])
                    if 0 <= last <= END:
                        windows[max(0, math.ceil(last) - 1)]["bytes"][source] += int(
                            grant["unique_bytes"]
                        )
            utility = [[0, 0]]
            timely = sorted(
                (float(task["answer_time"]), float(task["u"]))
                for task in tasks
                if int(task["timely_correct"])
            )
            value = 0
            for when, weight in timely:
                windows[max(0, math.ceil(when) - 1)]["correct"] += 1
                value += weight
                utility.append([when, value / len(tasks)])
            utility.append([END, value / len(tasks)])
            series[method] = {"activity": windows, "utility": utility}
            payload = correct = index = 0
            for second, window in enumerate(windows, 1):
                payload += sum(window["bytes"])
                correct += window["correct"]
                while index + 1 < len(utility) and utility[index + 1][0] <= second:
                    index += 1
                header = {"memory_mb": memory, "method": method, "second": second}
                timeline_rows.append(
                    dict(header, unique_bytes=payload, wtu=utility[index][1], timely_correct=correct)
                )
                activity_rows.append(
                    dict(
                        header,
                        **{
                            f"{name}_{field}": window[field][i]
                            for i, name in enumerate(DEVICES)
                            for field in ("bytes", "grants")
                        },
                    )
                )
        budgets[memory] = series
    write("wifi-timeline.csv", timeline_rows)
    write("wifi-activity.csv", activity_rows)
    phy = defaultdict(list)
    for row in read(DATA / "wifi-phy.csv"):
        phy[row["device"]].append(
            [float(row["start_s"]), float(row["end_s"]), float(row["calibrated_mbps"])]
        )
    return {"end": END, "budgets": budgets, "phy": phy}


if __name__ == "__main__":
    curves, overall = application()
    for filename, variable, value in (
        ("decisions.js", "wiFetchSchedules", schedules()),
        ("replay.js", "wiFetchReplay", replay()),
        (
            "application.js",
            "wiFetchResults",
            {"curves": curves, "overall": overall, "tables": list(tables())},
        ),
    ):
        (DATA / filename).write_text(
            f"window.{variable} = " + json.dumps(value, separators=(",", ":")) + ";\n", encoding="utf-8"
        )
