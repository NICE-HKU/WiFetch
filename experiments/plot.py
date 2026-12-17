"""Draw the Chapter V data figures from the completed WiFetch experiments."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/data"
OUT = ROOT / "runs/figures"
METHODS = ["WiFetch", "Bundle-SRPT", "Airtime-SRPT", "Smith bundle-SRPT", "Value-aware SEDF-SAF"]
LOADS = [0.6, 1.2, 2.0, 2.5]
BUDGETS = {256: "256 MB", 8000: "8 GB"}
LABELS = dict(
    zip(
        METHODS,
        ["WiFetch", "Bundle-SRPT", "Airtime-SRPT", "Smith-ordered bundle-SRPT", "Value-aware SEDF-SAF"],
    )
)
COLORS = dict(zip(METHODS, ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]))
MARKERS = dict(zip(METHODS, ["o", "s", "^", "D", "v"]))
LINES = dict(zip(METHODS, ["-", "--", "-.", ":", (0, (4, 1.5, 1, 1.5))]))
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 7.8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.3,
        "axes.titleweight": "normal",
        "axes.linewidth": 0.65,
        "legend.fontsize": 7.3,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "pdf.fonttype": 42,
        "savefig.dpi": 450,
    }
)


def stats(frame, keys, metric):
    from scipy.stats import t

    result = frame.groupby(keys)[metric].agg(["mean", "sem", "count"]).reset_index()
    result["ci95"] = result["sem"] * t.ppf(0.975, result["count"] - 1)
    return result


def style(name):
    return {
        "color": COLORS[name],
        "marker": MARKERS[name],
        "ls": LINES[name],
        "mfc": COLORS[name] if name == METHODS[0] else "white",
        "ms": 4.1,
        "mew": 0.85,
        "lw": 1.35 if name == METHODS[0] else 1.05,
    }


def legend(fig, methods=METHODS, cols=5, **kwargs):
    handles = [Line2D([], [], **style(name), label=LABELS[name]) for name in methods]
    return fig.legend(
        handles=handles,
        ncol=cols,
        loc="lower center",
        handlelength=2,
        handletextpad=0.4,
        columnspacing=1,
        **kwargs,
    )


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, lw=0.45, color="#d9dfe1")


def panel_label(ax, text, bottom=22):
    """Center a panel label below its axes, reserving space for the common legend."""
    fig = ax.figure
    pos = ax.get_position()
    fig.text(
        (pos.x0 + pos.x1) / 2,
        bottom / (72 * fig.get_figheight()),
        text,
        ha="center",
        va="center",
        fontsize=8,
    )


def curves(ax, data, methods=METHODS, scale=1, marker_offset=0.045):
    # Offset coincident markers and their intervals symmetrically about each load.
    for offset, name in zip(np.linspace(-marker_offset, marker_offset, len(methods)), methods):
        q = data[data.method == name].set_index("load").loc[LOADS]
        ax.errorbar(
            np.asarray(LOADS) + offset,
            scale * q["mean"],
            yerr=scale * q.ci95,
            capsize=1.5,
            elinewidth=0.65,
            **style(name),
        )
    ax.set_xticks(LOADS, ["0.6", "1.2", "2.0", "2.5"])
    ax.set_xlim(0.44, 2.66)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    grid(ax)


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    plt.close(fig)


def application_performance(data):
    fig = plt.figure(figsize=(7.16, 1.92))
    groups = fig.add_gridspec(1, 2, left=0.070, right=0.989, bottom=0.41, top=0.955, wspace=0.26)
    for group, (metric, ylabel, scale) in enumerate([("wtu", "WTU", 1), ("dca", "DCA (%)", 100)]):
        axes = groups[group].subgridspec(1, 2, wspace=0.10).subplots(sharey=True)
        axes[0].set_ylabel(ylabel)
        for column, (mb, budget) in enumerate(BUDGETS.items()):
            ax = axes[column]
            rows = data.query("layer == 'simulation' and memory_mb == @mb and metric == @metric")
            curves(ax, rows, scale=scale, marker_offset=0.095)
            panel = "abcd"[2 * group + column]
            ax.set_xlabel("Wireless load")
            panel_label(ax, f"({panel}) {budget}")
    legend(fig)
    save(fig, "fig_e2e")


def application(data):
    application_performance(data)
    application_classes()


@matplotlib.rc_context({"hatch.linewidth": 0.66})
def application_classes():
    classes = pd.read_csv(DATA / "class-completion.csv")
    groups = ["safety (1 s, v2)", "real fan-in (2 s, v1)", "background (4 s, v1)"]
    names = ["Urgent", "Comparison", "Background"]
    patterns = [{"facecolor": "white", "hatch": "////"}, {}, {"facecolor": "white"}]
    fig = plt.figure(figsize=(3.5, 146 / 72))
    ax = fig.add_axes([0.134, 0.166, 0.858, 0.702])
    centers = [0.08, 1.03, 1.985, 3.05, 4.27]
    for center, method in zip(centers, METHODS):
        q = classes[classes.method == method].set_index("group").loc[groups]
        color = COLORS[method]
        for j, (row, pattern) in enumerate(zip(q.itertuples(), patterns)):
            x = center + (j - 1) * 0.221
            ax.bar(
                x,
                100 * row.mean,
                0.195,
                edgecolor=color,
                linewidth=0.77,
                zorder=2,
                **({"facecolor": color} | pattern),
            )
            if row.ci95 > 0:
                ax.errorbar(
                    x,
                    100 * row.mean,
                    yerr=100 * row.ci95,
                    fmt="none",
                    capsize=1.75,
                    elinewidth=0.72,
                    capthick=0.72,
                    color="black",
                    zorder=3,
                )
    ax.set_xticks(
        centers,
        [
            "WiFetch",
            "Bundle-\nSRPT",
            "Airtime-\nSRPT",
            "Smith-ordered\nbundle-SRPT",
            "Value-aware\nSEDF-SAF",
        ],
    )
    ax.set(yticks=np.arange(0, 101, 20), ylim=(0, 106), xlim=(-0.44, 4.86))
    ax.set_ylabel("On-time answer rate (%)", labelpad=2.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9dfe1", lw=0.42, zorder=0)
    ax.tick_params(axis="y", length=2.7, width=0.6, labelsize=7.4, pad=2.6)
    ax.tick_params(axis="x", length=0, pad=4)
    key = [Patch(edgecolor="black", linewidth=0.65, **({"facecolor": "black"} | p)) for p in patterns]
    fig.legend(
        key,
        names,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.555, 1.004),
        handlelength=1.52,
        handleheight=0.83,
        fontsize=7.6,
        columnspacing=1.3,
        handletextpad=0.48,
    )
    save(fig, "fig_classes")


def performance(ax, data, settings, positions, ticks, xlabel, ylim):
    x = np.asarray(positions, dtype=float)
    step = min(np.diff(x))
    for offset, method in zip(np.linspace(-0.16, 0.16, len(METHODS)), METHODS):
        rows = data[data.method == method].set_index("setting").loc[settings]
        ax.errorbar(
            x + offset * step, rows["mean"], yerr=rows.ci95, capsize=1.5, elinewidth=0.65, **style(method)
        )
    ax.set(
        xticks=x, xticklabels=ticks, xlabel=xlabel, ylim=ylim, xlim=(x[0] - 0.4 * step, x[-1] + 0.4 * step)
    )
    ax.yaxis.set_major_locator(MultipleLocator(0.1 if ylim[0] < 0.4 else 0.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if ylim[0] < 0.4 else "%.2f"))
    grid(ax)


def calibration(ax, bins):
    ax.plot([0, 1], [0, 1], ":", color=".45", lw=0.85)
    for label, marker, color, size, face in [
        ("Timely utility", "o", "#0072B2", 15, "#0072B2"),
        ("Commit (all)", "s", "#D55E00", 43, "none"),
        ("Commit (kept)", "^", "#009E73", 12, "#009E73"),
    ]:
        rows = bins[(bins.series == label) & (bins.n >= 20)]
        ax.scatter(
            rows.predicted,
            rows.observed,
            marker=marker,
            s=size,
            facecolors=face,
            edgecolors=color,
            lw=0.85,
            label=label,
            zorder=3,
        )
    ax.set(xlim=(-0.025, 1.06), ylim=(-0.025, 1.08), xlabel="Predicted at admission", ylabel="Observed")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.legend(
        loc="upper left",
        borderaxespad=0.24,
        borderpad=0,
        labelspacing=0.2,
        handlelength=1.1,
        handletextpad=0.25,
        frameon=True,
        facecolor="white",
        framealpha=1,
        edgecolor="none",
    )
    grid(ax)


def heldout_sensitivity(data):
    held = pd.read_csv(data / "heldout-means.csv").rename(columns={"load": "setting"})
    sens = pd.read_csv(data / "sensitivity.csv")
    bins = pd.read_csv(data / "admission-bins.csv")
    fig = plt.figure(figsize=(7.16, 1.92))
    groups = fig.add_gridspec(
        1, 3, left=0.071, right=0.986, bottom=0.41, top=0.955, width_ratios=[1, 1, 2.21], wspace=0.30
    )
    a, b = fig.add_subplot(groups[0]), fig.add_subplot(groups[1])
    c, d = groups[2].subgridspec(1, 2, wspace=0.13).subplots(sharey=True)
    loads = [1.2, 2.0, 2.5]
    performance(a, held, loads, loads, ["1.2", "2.0", "2.5"], "Wireless load", (0.35, 0.70))
    a.set_ylabel("WTU")
    calibration(b, bins)
    noise = ["reference", "sigma05", "sigma10", "sigma15", "sigma20"]
    age = ["reference", "age1", "age2", "age5"]
    performance(
        c,
        sens,
        noise,
        range(5),
        ["0", ".05", ".10", ".15", ".20"],
        r"Utility noise ($\sigma$)",
        (0.40, 0.575),
    )
    c.set_ylabel("WTU")
    performance(
        d, sens, age, [0, 48, 100, 248], ["0", "48", "100", "248"], "Observation age (ms)", (0.40, 0.575)
    )
    for ax, label in zip(
        (a, b, c, d),
        [
            "(a) Held-out questions",
            "(b) Admission estimates",
            "(c) Utility estimates",
            "(d) Channel observations",
        ],
    ):
        panel_label(ax, label)
    legend(fig)
    return fig


def view_accuracy():
    accuracy = pd.read_csv(DATA / "view-accuracy.csv")
    controls = pd.read_csv(DATA / "view-controls.csv").set_index("task_type")
    comparison = pd.read_csv(DATA / "comparison-views.csv")
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.89), sharey=True)
    fig.subplots_adjust(left=0.064, right=0.99, top=0.945, bottom=0.42, wspace=0.21)
    tasks = ["Quality Assessment", "Usability Assessment", "Scene Description", "Object Grounding"]
    sources = ["Real 2-drone", "Sim 3-drone", "Sim 5-drone", "Sim 6-drone"]
    for i, task in enumerate(tasks):
        ax = axes[i]
        for source, marker, color in zip(sources, "os^D", ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]):
            q = accuracy[(accuracy.task_type == task) & (accuracy.source == source)].sort_values("k")
            ax.errorbar(
                q.k,
                q.acc,
                yerr=[q.acc - q.ci_lo, q.ci_hi - q.acc],
                color=color,
                marker=marker,
                label=source,
                lw=1,
                ms=3,
                capsize=1.5,
                elinewidth=0.7,
            )
        ax.axhline(controls.loc[task, "always_a"], color=".5", ls=":", lw=0.8, label="Always option A")
        ax.set(xlim=(-0.25, 6.25), xticks=range(7), xlabel="Committed views $k$")
        panel_label(ax, f"({'abcd'[i]}) {task.capitalize()}")
    axes[0].set_ylabel("Accuracy")
    ax = axes[4]
    ax.bar(range(4), comparison.acc, color=["#C9C9C9", "#E69F00", "#009E73", "#0072B2"], width=0.65)
    ax.errorbar(
        range(4),
        comparison.acc,
        yerr=[comparison.acc - comparison.ci_lo, comparison.ci_hi - comparison.acc],
        fmt="none",
        ecolor=".15",
        lw=0.7,
        capsize=1.5,
    )
    ax.set(xticks=range(4), xticklabels=["None", "UAV1", "UAV2", "Both"], xlabel="Views given")
    ax.tick_params(axis="x", labelsize=7)
    panel_label(ax, "(e) Scene comparison")
    for ax in axes:
        ax.axhline(0.25, color=".4", ls="--", lw=0.65, label="Chance (25%)")
        ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 6))
        grid(ax)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=6,
        loc="lower center",
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.45,
        fontsize=7,
    )
    save(fig, "fig_e0")


def sequencing():
    rates = pd.read_csv(DATA / "link-rates.csv")
    groups = pd.read_csv(DATA / "task-membership.csv")
    stages = pd.read_csv(DATA / "progressive-latency.csv")
    feasible = pd.read_csv(DATA / "stage-deadlines.csv").set_index("rule")
    fig, axes = plt.subplots(1, 2, figsize=(3.49, 2.01))
    fig.subplots_adjust(left=0.118, right=0.975, top=0.952, bottom=0.475, wspace=0.49)

    ax = axes[0]
    for policy, color, label in [
        ("SRPT-airtime", COLORS[METHODS[2]], "Airtime"),
        ("STORM-style", COLORS[METHODS[3]], "Bytes"),
    ]:
        for axis, ls, mk, suffix in [("across", "-", "o", "sources"), ("time", "--", "s", "time")]:
            q = rates[(rates.policy == policy) & (rates.axis == axis)].sort_values("x")
            ax.errorbar(
                q.x,
                100 * q.completion_mean,
                yerr=100 * q.ci95,
                color=color,
                ls=ls,
                marker=mk,
                ms=2.8,
                lw=0.9,
                elinewidth=0.6,
                label=f"{label}, {suffix}",
            )
    ax.set(xscale="log", xlabel="Rate ratio", ylabel="Completed (%)")
    panel_label(ax, "(a) Rate variation", bottom=34)
    ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])

    ax = axes[1]
    for policy, color, label, marker in [
        ("Bundle-SRPT", COLORS[METHODS[1]], "Bundle-SRPT /\nSEDF-SAF", "s"),
        ("SRPT on airtime", COLORS[METHODS[2]], "Air / bytes", "^"),
        ("Per-write EDF", "#56B4E9", "EDF / FIFO", "D"),
    ]:
        q = groups[groups.policy == policy].sort_values("m")
        ax.errorbar(
            q.m,
            100 * q.completion,
            yerr=100 * q.ci,
            marker=marker,
            ms=3.3,
            color=color,
            lw=1,
            elinewidth=0.6,
            label=label,
        )
    m = np.sort(groups.m.unique())
    ax.plot(m, 100 * 2.0 ** (-m), ls=":", color="0.22", label=r"$2^{-m}$")
    ax.set(xticks=m, ylim=(-2, 56), xlabel="Required views")
    panel_label(ax, "(b) Task membership", bottom=34)
    for ax in axes:
        grid(ax)
        handles, labels = ax.get_legend_handles_labels()
        if ax is axes[1]:
            order = [
                labels.index(s)
                for s in ("Bundle-SRPT /\nSEDF-SAF", "EDF / FIFO", "Air / bytes", r"$2^{-m}$")
            ]
            handles = [handles[i] for i in order]
            labels = [labels[i] for i in order]
        ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.61),
            ncol=2,
            fontsize=6.6,
            handlelength=1.15,
            columnspacing=0.6,
            handletextpad=0.3,
            labelspacing=0.3,
            borderpad=0,
            borderaxespad=0,
        )
    save(fig, "fig_membership")

    fig, axes = plt.subplots(1, 2, figsize=(3.49, 1.65))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.95, bottom=0.34, wspace=0.61)
    ax = axes[0]
    for name, label, color, marker in [
        ("reduction_norm", r"$\Delta F\,/\,\sum_{\ell<m} g_\ell$", COLORS[METHODS[0]], "o"),
        ("bound_attained", "Tasks at bound", COLORS[METHODS[1]], "s"),
    ]:
        q = stages[stages.metric == name].sort_values("gamma")
        ax.errorbar(
            q.gamma,
            q["mean"],
            yerr=q.ci,
            marker=marker,
            ms=3.3,
            color=color,
            lw=1,
            elinewidth=0.6,
            label=label,
        )
    ax.set(xscale="log", ylim=(-0.04, 1.09), xlabel="GPU time / airtime", ylabel="Fraction")
    panel_label(ax, "(a) Early commits", bottom=6)
    ax.set_xticks([0.05, 0.2, 1, 5], [".05", ".2", "1", "5"])

    ax.legend(loc="lower left", fontsize=6.3, labelspacing=0.3, handlelength=1.4, borderpad=0.2)
    ax = axes[1]
    vals = 100 * feasible.loc[["SEDF-SAF", "Per-write EDF", "Bundle-SRPT", "SRPT on airtime"], "feasible"]
    bars = ax.bar(
        range(4), vals, color=[COLORS[METHODS[4]], "#56B4E9", COLORS[METHODS[1]], COLORS[METHODS[2]]]
    )
    ax.bar_label(bars, fmt="%.1f", fontsize=6.2, padding=1)
    ax.set(ylabel="All deadlines met (%)", ylim=(0, 118))
    panel_label(ax, "(b) Feasible sets", bottom=6)
    ax.set_xticks(range(4), ["SEDF-\nSAF", "EDF", "Bundle\nSRPT", "Airtime\nSRPT"], fontsize=6.0)
    for ax in axes:
        grid(ax)
    save(fig, "fig_stages")


def admission():
    raw = pd.read_csv(DATA / "selective-admission.csv")
    tight = stats(raw.query("family == 'B'"), ["method", "load"], "dca")
    mixed = stats(pd.read_csv(DATA / "mixed-workload.csv"), ["method", "load"], "dca")
    common = stats(pd.read_csv(DATA / "common-information.csv"), ["method", "load"], "dca")
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.98))
    fig.subplots_adjust(left=0.061, right=0.99, top=0.95, bottom=0.40, wspace=0.35)
    panels = [(common, "(a) All-real, 8 GB"), (mixed, "(b) Mixed, 8 GB"), (tight, "(c) Mixed, 256 MB")]
    for ax, (rows, title) in zip(axes, panels):
        curves(ax, rows, METHODS[:3], scale=100)
        ax.set(xlabel="Wireless load", ylim=(28, 64), yticks=[30, 40, 50, 60])
        panel_label(ax, title)
    axes[0].set_ylabel("DCA (%)")
    timing = stats(raw.query("family == 'A'"), ["method", "timing"], "dca")
    ax = axes[3]
    for off, method in zip([-0.035, 0.035], METHODS[:2]):
        q = timing[timing.method == method].set_index("timing").loc[["8b", "2b"]]
        ax.errorbar(
            np.arange(2) + off,
            100 * q["mean"],
            yerr=100 * q.ci95,
            capsize=2,
            elinewidth=0.75,
            **style(method),
        )
    panel_label(ax, "(d) Mixed, 256 MB")
    ax.set(
        xticks=[0, 1],
        xticklabels=["8B", "2B"],
        xlim=(-0.3, 1.3),
        ylim=(42, 55),
        xlabel="GPU timing profile",
    )
    grid(ax)
    legend(fig, METHODS[:3], cols=3)
    save(fig, "fig_regimes")


def stopping():
    runs = pd.read_csv(DATA / "stopping-runs.csv")
    data = pd.concat(
        [
            stats(runs, ["method", "load"], metric).assign(metric=metric)
            for metric in ("wtu", "scene_dca", "air_ms")
        ]
    )
    rules = ["Adaptive", "Stop after one", "Try second"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.91))
    fig.subplots_adjust(left=0.08, right=0.986, top=0.95, bottom=0.41, wspace=0.40)
    for ax, metric, title, ylabel, scale in zip(
        axes,
        ["wtu", "scene_dca", "air_ms"],
        ["(a) All tasks", "(b) Scene comparisons", "(c) Scene comparisons"],
        ["WTU", "DCA (%)", "Airtime per task (ms)"],
        [1, 100, 1],
    ):
        for i, name in enumerate(rules):
            q = data[(data.metric == metric) & (data.method == name)].sort_values("load")
            ax.errorbar(
                np.arange(2) + (i - 1) * 0.035,
                scale * q["mean"],
                yerr=scale * q.ci95,
                **style(METHODS[i]),
                capsize=2,
                elinewidth=0.7,
                label=name,
            )
        panel_label(ax, title)
        ax.set(
            ylabel=ylabel,
            xlabel="Wireless load",
            xlim=(-0.15, 1.15),
            xticks=[0, 1],
            xticklabels=["0.6", "2.0"],
        )
        ax.yaxis.set_major_locator(MaxNLocator(4))
        grid(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center")
    save(fig, "fig_stopping")


def decision():
    profiles = pd.read_csv(DATA / "scheduler-cost.csv")
    app = pd.read_csv(DATA / "index-admission.csv")
    app["load"] = app.point.str.split("|", regex=False).str[-1].astype(float)
    fig, (cpu, wtu) = plt.subplots(1, 2, figsize=(3.49, 1.78))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.435, wspace=0.66)
    for name, measured, label, i in [
        ("WiFetch", "Epoch median", "Full", 0),
        ("WiFetch (index-only)", "Index-only median", "Index-only", 1),
    ]:
        q = profiles[profiles.series == measured].sort_values("x")
        cpu.plot(q.x, q.estimate, label=label, **style(METHODS[i]))
        q = app[app.method == name].sort_values("load")
        wtu.errorbar(
            q.load + (i - 0.5) * 0.04,
            q.dca_weighted,
            yerr=q.ci_dca_weighted,
            capsize=1.6,
            elinewidth=0.65,
            **style(METHODS[i]),
        )
    cpu.set(xscale="log", yscale="log", xlabel="Active tasks", ylabel="Median epoch (ms)")
    panel_label(cpu, "(a) CPU time")
    cpu.set_xticks([10, 20, 40, 80], ["10", "20", "40", "80"])
    cpu.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    panel_label(wtu, "(b) Application utility")
    wtu.set(
        xlabel="Wireless load",
        ylabel="WTU",
        xlim=(1.05, 2.65),
        xticks=[1.2, 2, 2.5],
        xticklabels=["1.2", "2.0", "2.5"],
    )
    for ax in (cpu, wtu):
        grid(ax)
    fig.legend(*cpu.get_legend_handles_labels(), loc="lower center", ncol=2)
    save(fig, "fig_decision")


def transport():
    data = pd.read_csv(DATA / "grant-replay.csv").set_index("metric")
    fig, axes = plt.subplots(1, 2, figsize=(3.49, 1.53))
    fig.subplots_adjust(left=0.136, right=0.99, wspace=0.50, top=0.97, bottom=0.34)
    for ax, metric, title, unit in zip(
        axes,
        ["control lag p90 (ms)", "receive-path busy time (s/GB)"],
        ["(a) Grant response", "(b) Receiver CPU"],
        ["P90 delay (ms)", "CPU time (s/GB)"],
    ):
        values = data.loc[metric, ["t1", "quic", "quic_paced"]]
        bars = ax.bar(range(3), values, width=0.65, color=[COLORS[METHODS[i]] for i in (0, 3, 2)])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
        ax.set(ylim=(0, max(values) * 1.23), ylabel=unit)
        ax.set_xticks(range(3), ["WiFetch", "QUIC", "Paced\nQUIC"], fontsize=7)
        panel_label(ax, title, bottom=6)
        grid(ax)
    save(fig, "fig_transport")


def controlled(data):
    wtus = data[(data.layer.isin(["matched simulation", "live T1"])) & (data.metric == "wtu")]
    paired = wtus.pivot(index=["method", "memory_mb", "load"], columns="layer", values="mean").reset_index()
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(3.5, 2.02), width_ratios=[1.1, 1])
    fig.subplots_adjust(left=0.119, right=0.98, top=0.87, bottom=0.275, wspace=0.68)
    ax.plot([0.1, 0.7], [0.1, 0.7], ls="--", color=".42", lw=0.8, zorder=0)
    for (mb, label), marker, color in zip(BUDGETS.items(), ["o", "^"], ["#29688C", "#C86018"]):
        q = paired[paired.memory_mb == mb]
        ax.scatter(
            q["matched simulation"],
            q["live T1"],
            marker=marker,
            s=14,
            color=color,
            edgecolors="white",
            linewidth=0.3,
            label=label,
        )
    ax.set(
        xlim=(0.10, 0.70),
        ylim=(0.10, 0.70),
        xticks=[0.1, 0.3, 0.5, 0.7],
        yticks=[0.1, 0.3, 0.5, 0.7],
        xlabel="Simulated WTU",
        ylabel="Measured WTU",
    )
    ax.set_aspect("equal", adjustable="box")
    grid(ax, "both")
    panel_label(ax, "(a) All configurations", bottom=6)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        borderaxespad=0,
        columnspacing=1,
        handletextpad=0.3,
        handlelength=1,
    )
    for i, method in enumerate(METHODS[::-1]):
        q = (
            wtus[(wtus.memory_mb == 256) & (wtus.load == 2) & (wtus.method == method)]
            .set_index("layer")
            .loc[["matched simulation", "live T1"]]
        )
        detail.plot(q["mean"], [i + 0.15, i - 0.15], color=COLORS[method], lw=0.75)
        for j, (_, row) in enumerate(q.iterrows()):
            detail.errorbar(
                row["mean"],
                i + 0.15 - j * 0.30,
                xerr=row.ci95,
                marker="o",
                mfc="white" if j == 0 else COLORS[method],
                mec=COLORS[method],
                color=COLORS[method],
                ls="none",
                ms=3.6,
                mew=0.8,
                capsize=1.4,
                elinewidth=0.75,
            )
    labels = [LABELS[m].replace(" ", "\n", 1) for m in reversed(METHODS)]
    detail.set(
        yticks=range(5),
        yticklabels=labels,
        ylim=(-0.53, 4.53),
        xlabel="WTU",
        xlim=(0.14, 0.36),
        xticks=[0.15, 0.25, 0.35],
    )
    detail.tick_params(axis="y", length=0, pad=3)
    plt.setp(detail.get_yticklabels(), linespacing=0.98)
    detail.spines["left"].set_visible(False)
    grid(detail, "x")
    panel_label(detail, "(b) Load 2.0, 256 MB", bottom=6)
    symbols = [
        Line2D([], [], ls="none", marker="o", ms=3.6, color=".25", mfc=fill, label=label)
        for label, fill in [("Simulated", "white"), ("Measured", ".25")]
    ]
    detail.legend(
        handles=symbols,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.015),
        borderaxespad=0,
        handlelength=1,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    save(fig, "fig_live_sim")


def wireless(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.99), sharey=True)
    fig.subplots_adjust(left=0.079, right=0.985, top=0.95, bottom=0.40, wspace=0.13)
    for ax, panel, (mb, title) in zip(axes, "ab", BUDGETS.items()):
        curves(ax, data.query("layer == 'Wi-Fi' and metric == 'wtu' and memory_mb == @mb"))
        ax.set_xlabel("Offered wireless load")
        panel_label(ax, f"({panel}) {title}")
    axes[0].set_ylabel("Measured WTU")
    legend(fig)
    save(fig, "fig_ota")


def timeline():
    trace = ROOT / "ota/recordings/trace"
    slugs = dict(zip(METHODS, ["wifetch", "bundle-srpt", "airtime-srpt", "smith", "value-aware"]))
    all_runs = pd.read_csv(DATA / "application-runs.csv")
    runs = all_runs.query("layer == 'Wi-Fi' and seed == 1 and load == 1.2")
    fig = plt.figure(figsize=(7.16, 3.42))
    spec = fig.add_gridspec(2, 2, left=0.081, right=0.978, bottom=0.23, top=0.776, wspace=0.18, hspace=0.19)
    ticks = [0, 30, 60, 90, 120, 155]
    rates = pd.read_csv(DATA / "wifi-phy.csv")
    cmap = plt.get_cmap("cividis")
    norm = plt.Normalize(rates.calibrated_mbps.min(), rates.calibrated_mbps.max())
    radio = fig.add_axes([0.081, 0.873, 0.746, 0.115])
    for y, device in enumerate(["nano2", "nano1", "agx"]):
        group = rates[rates.device == device]
        radio.broken_barh(
            list(zip(group.start_s, group.end_s - group.start_s)),
            (y - 0.46, 0.92),
            facecolors=cmap(norm(group.calibrated_mbps)),
            linewidth=0,
        )
    radio.set(xlim=(0, 155), ylim=(-0.5, 2.5), yticks=[2, 1, 0], yticklabels=["AGX", "Nano 1", "Nano 2"])
    radio.set_xticks(ticks, [f"{t} s" for t in ticks])
    radio.tick_params(axis="y", length=0, pad=4)
    radio.tick_params(axis="x", length=2, pad=2)
    radio.spines[["left", "bottom"]].set_visible(False)
    scale = fig.colorbar(
        plt.cm.ScalarMappable(norm, cmap),
        cax=fig.add_axes([0.86, 0.909, 0.115, 0.021]),
        orientation="horizontal",
        ticks=[norm.vmin, norm.vmax],
        format="%.1f",
    )
    scale.outline.set_linewidth(0.4)
    scale.ax.tick_params(labelsize=7, pad=1.5, length=2)
    scale.ax.set_title("Rate (Mbit/s)", fontsize=7.6, pad=4)
    for col, (mb, title) in enumerate(BUDGETS.items()):
        payload, utility = [fig.add_subplot(spec[row, col]) for row in range(2)]
        for method in runs.loc[runs.memory_mb == mb, "method"]:
            prefix = f"{mb}-{slugs[method]}"
            tasks = pd.read_csv(trace / f"{prefix}-tasks.csv.gz")
            answers = tasks[tasks.u > 0].sort_values("answer_time")
            grants = pd.read_csv(trace / f"{prefix}-transport_grants.csv.gz")
            delivered = grants[grants.t_last_byte.between(0, 155)].sort_values("t_last_byte")
            priority = method in (METHODS[0], METHODS[4])
            line = {
                "color": COLORS[method],
                "ls": LINES[method],
                "lw": 1.4 if priority else 0.87,
                "zorder": 3 if priority else 2,
            }
            for ax, times, amounts in [
                (payload, delivered.t_last_byte, delivered.unique_bytes / 1e6),
                (utility, answers.answer_time, answers.u / len(tasks)),
            ]:
                t = np.r_[0, times, 155]
                y = np.r_[0, amounts.cumsum(), amounts.sum()]
                ax.step(t, y, where="post", **line)
                samples = np.array([30, 60, 90, 120]) + 3 * (METHODS.index(method) - 2)
                ax.plot(
                    samples,
                    y[np.searchsorted(t, samples, side="right") - 1],
                    **(style(method) | {"ls": "none", "ms": 3.2, "zorder": 4}),
                )
        for ax in (payload, utility):
            ax.set(xlim=(0, 155), xticks=ticks)
            grid(ax)
        payload.tick_params(labelbottom=False)
        payload.set(
            ylim=(0, 45 if col == 0 else 105), yticks=[0, 15, 30, 45] if col == 0 else [0, 35, 70, 105]
        )
        utility.set(ylim=(0, 0.24), yticks=[0, 0.08, 0.16, 0.24])
        if col == 0:
            payload.set_ylabel("Payload (MB)")
            utility.set_ylabel("WTU")
            payload.yaxis.set_label_coords(-0.116, 0.5)
            utility.yaxis.set_label_coords(-0.116, 0.5)
        utility.set_xlabel("Time (s)")
        panel_label(utility, f"({'ab'[col]}) {title}")
    legend(fig)
    save(fig, "fig_timeline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    OUT = parser.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    absolute = pd.read_csv(DATA / "application.csv")
    view_accuracy()
    application(absolute)
    save(heldout_sensitivity(DATA), "fig_heldout_sensitivity")
    sequencing()
    admission()
    stopping()
    decision()
    transport()
    controlled(absolute)
    wireless(absolute)
    timeline()
