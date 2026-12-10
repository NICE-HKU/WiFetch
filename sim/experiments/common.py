"""Shared helpers for the E1-E3 scripts: output paths, CSV, figure style."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Colour follows the policy (entity), never its rank in a plot.
COLORS: Dict[str, str] = {
    "FIFO": "#1baf7a",          # aqua
    "STORM-style": "#eb6834",   # orange
    "SRPT-airtime": "#2a78d6",  # blue
    "EDF-write": "#eda100",     # yellow
    "Bundle-SRPT": "#6250d6",   # violet
    "SEDF-SAF": "#008300",      # green
    "progressive": "#2a78d6",
    "batch": "#eb6834",
    "reference": "#898781",     # muted ink for bounds / references
    "WiFetch": "#d6281e",       # red
    "TCA-prog": "#6250d6",      # violet (bundle-SRPT family)
    "TCA-batch": "#9a6b2f",     # brown
}
MARKERS: Dict[str, str] = {
    "FIFO": "v", "STORM-style": "s", "SRPT-airtime": "o", "EDF-write": "D",
    "Bundle-SRPT": "^", "SEDF-SAF": "P", "progressive": "o", "batch": "s",
    "WiFetch": "*", "TCA-prog": "^", "TCA-batch": "<",
}
# Line styles as a second encoding, so policies that coincide stay visible.
LINESTYLES: Dict[str, str] = {
    "FIFO": "-", "STORM-style": "--", "SRPT-airtime": "-", "EDF-write": ":",
    "Bundle-SRPT": "-", "SEDF-SAF": "--", "progressive": "-", "batch": "--",
    "WiFetch": "-", "TCA-prog": "-", "TCA-batch": "-.",
}
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
    })


def ensure_results() -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS


def save_fig(fig, stem: str):
    out = ensure_results()
    fig.savefig(out / f"{stem}.png", bbox_inches="tight")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    return out / f"{stem}.png"


def write_csv(stem: str, header: Sequence[str], rows: Iterable[Sequence]):
    out = ensure_results()
    path = out / f"{stem}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if (isinstance(x, float) and math.isnan(x)) else x for x in r])
    return path


def plot_series(ax, x, mean, ci, name: str, label: str | None = None, **kw):
    """Line + CI band for one policy/series, coloured by entity."""
    c = COLORS.get(name, INK)
    m = MARKERS.get(name, "o")
    kw.setdefault("ls", LINESTYLES.get(name, "-"))
    ax.fill_between(x, [a - b for a, b in zip(mean, ci)], [a + b for a, b in zip(mean, ci)],
                    color=c, alpha=0.15, linewidth=0)
    ax.plot(x, mean, color=c, marker=m, markeredgecolor="white", markeredgewidth=0.8,
            label=label or name, **kw)


def bottom_legend(fig, ax, ncol: int, y: float = -0.02):
    """One shared legend under the panels (handles taken from `ax`)."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y),
               frameon=False, handlelength=2.6, columnspacing=1.4)
