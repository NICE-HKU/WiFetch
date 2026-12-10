"""Draw the Chapter V data figures from the completed WiFetch experiments."""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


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
    }
)


def stats(frame, keys, metric):
    from scipy.stats import t

    result = frame.groupby(keys)[metric].agg(["mean", "sem", "count"]).reset_index()
    result["ci95"] = result["sem"] * t.ppf(0.975, result["count"] - 1)
    return result


def style(name):
    return dict(
        color=COLORS[name],
        marker=MARKERS[name],
        ls=LINES[name],
        mfc=COLORS[name] if name == METHODS[0] else "white",
        ms=4.1,
        mew=0.85,
        lw=1.35 if name == METHODS[0] else 1.05,
    )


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
    groups = fig.add_gridspec(1, 2, left=0.070, right=0.989, bottom=0.33, top=0.86, wspace=0.26)
    for group, (metric, ylabel, scale) in enumerate([("wtu", "WTU", 1), ("dca", "DCA (%)", 100)]):
        axes = groups[group].subgridspec(1, 2, wspace=0.10).subplots(sharey=True)
        axes[0].set_ylabel(ylabel)
        for column, (mb, budget) in enumerate(BUDGETS.items()):
            ax = axes[column]
            rows = data.query("layer == 'simulation' and memory_mb == @mb and metric == @metric")
            curves(ax, rows, scale=scale, marker_offset=0.095)
            panel = "abcd"[2 * group + column]
            ax.set_title(f"({panel}) {budget}")
    fig.supxlabel("Offered wireless load", y=0.135, fontsize=plt.rcParams["axes.labelsize"])
    legend(fig)
    save(fig, "fig_e2e")


def application(data):
    application_performance(data)
    classes = pd.read_csv(DATA / "class-completion.csv")
    groups = ["safety (1 s, v2)", "real fan-in (2 s, v1)", "background (4 s, v1)"]
    fig, ax = plt.subplots(figsize=(3.48, 2.31))
    fig.subplots_adjust(left=0.225, right=0.97, top=0.97, bottom=0.39)
    for off, method in zip(np.linspace(0.28, -0.28, len(METHODS)), METHODS):
        q = classes[classes.method == method].set_index("group").loc[groups]
        ax.errorbar(
            100 * q["mean"],
            np.arange(3)[::-1] + off,
            xerr=100 * q.ci95,
            **(style(method) | {"ls": "none", "ms": 3.7}),
            capsize=1.4,
            elinewidth=0.65,
        )
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=["Urgent", "Comparison", "Background"],
        ylim=(-0.48, 2.48),
        xlim=(33, 103),
        xticks=[40, 60, 80, 100],
        xlabel="Tasks answered by their deadline (%)",
    )
    grid(ax, "x")
    legend(fig, cols=2, fontsize=6.7, labelspacing=0.22)
    save(fig, "fig_classes")


def sequencing():
    rates = pd.read_csv(DATA / "link-rates.csv")
    groups = pd.read_csv(DATA / "task-membership.csv")
    stages = pd.read_csv(DATA / "progressive-latency.csv")
    feasible = pd.read_csv(DATA / "stage-deadlines.csv").set_index("rule")
    fig, axes = plt.subplots(1, 2, figsize=(3.49, 1.99))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.88, bottom=0.41, wspace=0.49)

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
    ax.set(xscale="log", title="(a) Rate variation", xlabel="Rate ratio", ylabel="Completed (%)")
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
    ax.set(xticks=m, ylim=(-2, 56), title="(b) Task membership", xlabel="Required views")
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
            bbox_to_anchor=(0.5, -0.50),
            ncol=2,
            fontsize=5.95,
            handlelength=1.0,
            columnspacing=0.5,
            handletextpad=0.25,
            labelspacing=0.3,
            borderpad=0,
        )
    save(fig, "fig_membership")

    fig, axes = plt.subplots(1, 2, figsize=(3.49, 1.62))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.86, bottom=0.26, wspace=0.61)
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
    ax.set(
        xscale="log",
        ylim=(-0.04, 1.09),
        title="(a) Early commits",
        xlabel="GPU time / airtime",
        ylabel="Fraction",
    )
    ax.set_xticks([0.05, 0.2, 1, 5], [".05", ".2", "1", "5"])

    ax.legend(loc="lower left", fontsize=6.3, labelspacing=0.3, handlelength=1.4, borderpad=0.2)
    ax = axes[1]
    vals = 100 * feasible.loc[["SEDF-SAF", "Per-write EDF", "Bundle-SRPT", "SRPT on airtime"], "feasible"]
    bars = ax.bar(
        range(4), vals, color=[COLORS[METHODS[4]], "#56B4E9", COLORS[METHODS[1]], COLORS[METHODS[2]]]
    )
    ax.bar_label(bars, fmt="%.1f", fontsize=6.2, padding=1)
    ax.set(title="(b) Feasible sets", ylabel="All deadlines met (%)", ylim=(0, 118))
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
    fig.subplots_adjust(left=0.061, right=0.99, top=0.86, bottom=0.35, wspace=0.35)
    panels = [(common, "(a) All-real, 8 GB"), (mixed, "(b) Mixed, 8 GB"), (tight, "(c) Mixed, 256 MB")]
    for ax, (rows, title) in zip(axes, panels):
        curves(ax, rows, METHODS[:3], scale=100)
        ax.set(title=title, xlabel="Wireless load", ylim=(28, 64), yticks=[30, 40, 50, 60])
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
    ax.set(
        title="(d) Mixed, 256 MB",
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
    fig.subplots_adjust(left=0.08, right=0.986, top=0.86, bottom=0.34, wspace=0.40)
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
        ax.set(
            title=title,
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


def decision_and_sensitivity():
    profiles = pd.concat([pd.read_csv(DATA / "scheduler-cost.csv"), pd.read_csv(DATA / "sensitivity.csv")])
    app = pd.read_csv(DATA / "index-admission.csv")
    app["load"] = app.point.str.split("|", regex=False).str[-1].astype(float)
    fig, (cpu, wtu) = plt.subplots(1, 2, figsize=(3.49, 1.78))
    fig.subplots_adjust(left=0.15, right=0.985, top=0.87, bottom=0.35, wspace=0.66)
    for name, measured, label, i in [
        ("WiFetch", "Epoch median", "Full", 0),
        ("WiFetch (index-only)", "Index-only median", "Index-only", 1),
    ]:
        q = profiles[(profiles.panel == "d") & (profiles.series == measured)].sort_values("x")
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
    cpu.set(
        xscale="log", yscale="log", xlabel="Active tasks", ylabel="Median epoch (ms)", title="(a) CPU time"
    )
    cpu.set_xticks([10, 20, 40, 80], ["10", "20", "40", "80"])
    cpu.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    wtu.set(
        title="(b) Application utility",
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

    fig, (cal, utility, channel) = plt.subplots(1, 3, figsize=(7.16, 2.13))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.32, wspace=0.40)
    for (metric, scenario), q in profiles[(profiles.panel == "a") & (profiles.n >= 20)].groupby(
        ["series", "scenario"]
    ):
        i = ["Timely utility", "Commit (all)", "Commit (kept)"].index(metric)
        mixed = scenario.startswith("mixed")
        cal.scatter(
            q.x,
            q.estimate,
            marker=MARKERS[METHODS[i]],
            s=12,
            linewidths=0.7,
            edgecolors=COLORS[METHODS[i]],
            facecolors=COLORS[METHODS[i]] if mixed else "none",
            label=metric if mixed else None,
        )
    cal.plot([0, 1], [0, 1], ":", color=".4", lw=0.8)
    cal.set(xlabel="Predicted at admission", ylabel="Observed", title="(a) Admission estimates")
    cal.legend(fontsize=6.2, loc="upper left", handletextpad=0.25, labelspacing=0.2)
    for ax, panel, title, xlabel in [
        (utility, "b", "(b) Utility estimates", "Utility scale + noise"),
        (channel, "c", "(c) Channel observations", "Age / mean holding time"),
    ]:
        for (name, scenario), q in profiles[profiles.panel == panel].groupby(["series", "scenario"]):
            i = {"WiFetch": 0, "Bundle-SRPT": 1, "SEDF-SAF": 4}[name]
            mixed = scenario.startswith("mixed")
            q = q.sort_values("x")
            ax.errorbar(
                q.x,
                q.estimate,
                yerr=q.ci95,
                color=COLORS[METHODS[i]],
                lw=0.9,
                marker=MARKERS[METHODS[i]],
                ms=3,
                mfc=COLORS[METHODS[i]] if mixed else "white",
                ls="-" if mixed else "--",
                capsize=1,
                elinewidth=0.55,
            )
        ax.set(title=title, xlabel=xlabel, ylabel="WTU", ylim=(0.06, 0.64))
    utility.set_xticks(range(5), ["Exact", ".5", ".8", "1", "1.25"])
    channel.set_xticks([0, 1, 2, 5])
    for ax in (cal, utility, channel):
        grid(ax)
    keys = [
        Line2D([], [], color=COLORS[METHODS[i]], marker=MARKERS[METHODS[i]], label=name, ms=3)
        for i, name in [(0, "WiFetch"), (1, "Bundle-SRPT"), (4, "SEDF-SAF")]
    ]
    keys += [
        Line2D([], [], color=".35", marker="o", ms=3, mfc=fill, ls=ls, label=name)
        for fill, ls, name in [(".35", "-", "Mixed, load 1.2"), ("white", "--", "Combined, load 2.0")]
    ]
    fig.legend(handles=keys, ncol=5, loc="lower center", fontsize=7)
    save(fig, "fig_sensitivity")


def transport():
    path = DATA / "grant-replay.csv"
    data = pd.read_csv(path).set_index("metric")
    fig, axes = plt.subplots(1, 2, figsize=(3.49, 1.56), layout="constrained")
    for ax, metric, title, unit in zip(
        axes,
        ["control lag p90 (ms)", "receive-path busy time (s/GB)"],
        ["(a) Grant response", "(b) Receiver CPU"],
        ["P90 delay (ms)", "CPU time (s/GB)"],
    ):
        values = [float(data.loc[metric, key]) for key in ["t1", "quic", "quic_paced"]]
        bars = ax.bar(range(3), values, width=0.65, color=[COLORS[METHODS[i]] for i in (0, 3, 2)])
        ax.bar_label(bars, fmt="%.1f", fontsize=6.4, padding=2)
        ax.set(ylim=(0, max(values) * 1.23), title=title, ylabel=unit)
        ax.set_xticks(range(3), ["WiFetch", "QUIC", "Paced\nQUIC"], fontsize=6.6)
        grid(ax)
    save(fig, "fig_transport")


def controlled(data):
    wtus = data[(data.layer.isin(["matched simulation", "live T1"])) & (data.metric == "wtu")]
    paired = wtus.pivot(index=["method", "memory_mb", "load"], columns="layer", values="mean").reset_index()
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(7.16, 2.77), gridspec_kw={"width_ratios": [1, 1.05]})
    fig.subplots_adjust(left=0.08, right=0.985, top=0.89, bottom=0.32, wspace=0.69)
    ax.plot([0.1, 0.7], [0.1, 0.7], ls="--", color=".49", lw=0.85, zorder=0)
    for (method, mb), q in paired.groupby(["method", "memory_mb"]):
        ax.scatter(
            q["matched simulation"],
            q["live T1"],
            marker=MARKERS[method],
            s=24,
            facecolors=COLORS[method] if mb == 256 else "none",
            edgecolors=COLORS[method],
            linewidth=0.9,
        )
    ax.set(
        xlim=(0.10, 0.70),
        ylim=(0.10, 0.70),
        xticks=[0.1, 0.3, 0.5, 0.7],
        yticks=[0.1, 0.3, 0.5, 0.7],
        xlabel="Matched simulation WTU",
        ylabel="Measured WTU",
        title="(a) All loads and both budgets",
    )
    ax.set_aspect("equal", adjustable="box")
    grid(ax, "both")
    for i, method in enumerate(METHODS[::-1]):
        q = (
            wtus[(wtus.memory_mb == 256) & (wtus.load == 2) & (wtus.method == method)]
            .set_index("layer")
            .loc[["matched simulation", "live T1"]]
        )
        detail.plot(q["mean"], [i + 0.12, i - 0.12], color=COLORS[method], lw=0.9)
        for j, (_, row) in enumerate(q.iterrows()):
            detail.errorbar(
                row["mean"],
                i + 0.12 - j * 0.24,
                xerr=row.ci95,
                marker=MARKERS[method],
                mfc="white" if j == 0 else COLORS[method],
                mec=COLORS[method],
                color=COLORS[method],
                ls="none",
                ms=4.5,
                capsize=1.7,
                elinewidth=0.75,
            )
    detail.set(
        yticks=range(5),
        yticklabels=[LABELS[method] for method in reversed(METHODS)],
        ylim=(-0.48, 4.48),
        xlabel="WTU",
        title="(b) Load 2.0, 256 MB",
    )
    grid(detail, "x")
    for panel, labels in [(ax, ("256 MB", "8 GB")), (detail, ("Measured", "Simulated"))]:
        symbols = [
            Line2D([], [], ls="none", marker="o", ms=4, color=".30", mfc=fill, label=label)
            for label, fill in zip(labels, [".30", "white"])
        ]
        if panel is ax:
            symbols.append(Line2D([], [], ls="--", lw=0.9, color=".49", label="Equality"))
        panel.legend(
            handles=symbols,
            ncol=len(symbols),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            fontsize=6.6,
            handlelength=1.2,
            columnspacing=0.8,
        )
    legend(fig)
    save(fig, "fig_live_sim")


def wireless(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.14), sharey=True)
    fig.subplots_adjust(left=0.079, right=0.985, top=0.86, bottom=0.31, wspace=0.13)
    for ax, (mb, title) in zip(axes, BUDGETS.items()):
        curves(ax, data.query("layer == 'Wi-Fi' and metric == 'wtu' and memory_mb == @mb"))
        ax.set(title=title + " task memory", xlabel="Offered wireless load")
    axes[0].set_ylabel("Measured WTU")
    legend(fig)
    save(fig, "fig_ota")


def timeline():
    slug = ["wifetch", "bundle-srpt", "airtime-srpt", "smith", "value-aware"]
    fig = plt.figure(figsize=(7.16, 3.72))
    spec = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.36, 1, 1],
        left=0.11,
        right=0.975,
        bottom=0.17,
        top=0.84,
        wspace=0.16,
        hspace=0.28,
    )
    rates = pd.read_csv(DATA / "wifi-phy.csv")
    cmap = plt.get_cmap("cividis")
    norm = plt.Normalize(rates.calibrated_mbps.min(), rates.calibrated_mbps.max())
    scale = fig.colorbar(
        plt.cm.ScalarMappable(norm, cmap),
        cax=fig.add_axes([0.42, 0.946, 0.17, 0.018]),
        orientation="horizontal",
        ticks=[norm.vmin, norm.vmax],
        format="%.1f",
    )
    scale.ax.tick_params(labelsize=6.4, pad=1, length=2)
    fig.text(0.402, 0.955, "Calibrated uplink rate (Mbit/s)", ha="right", va="center", fontsize=7)
    # A single time scale spans the rate strip and the traces in each column.
    for col, (mb, title) in enumerate(BUDGETS.items()):
        radio, payload, utility = [fig.add_subplot(spec[row, col]) for row in range(3)]
        radio.set_title(title + " task memory")
        for i, (_, group) in enumerate(rates.groupby("device", sort=True)):
            radio.broken_barh(
                list(zip(group.start_s, group.end_s - group.start_s)),
                (2 - i - 0.47, 0.94),
                facecolors=cmap(norm(group.calibrated_mbps)),
                linewidth=0,
            )
        radio.set(
            ylim=(-0.5, 2.5), yticks=[2, 1, 0], yticklabels=["AGX", "Nano 1", "Nano 2"] if col == 0 else []
        )
        radio.tick_params(length=0, labelsize=6.1)
        for method, run_slug in zip(METHODS, slug):
            trace = ROOT / "ota/recordings/trace"
            tasks = pd.read_csv(trace / f"{mb}-{run_slug}-tasks.csv.gz")
            answers = tasks[tasks.u > 0].sort_values("answer_time")
            grants = pd.read_csv(trace / f"{mb}-{run_slug}-transport_grants.csv.gz")
            delivered = grants[grants.t_last_byte.between(0, 155)].sort_values("t_last_byte")
            line = dict(color=COLORS[method], ls=LINES[method], lw=1.5 if method == METHODS[0] else 1.05)
            for ax, times, amounts in [
                (payload, delivered.t_last_byte, delivered.unique_bytes / 1e6),
                (utility, answers.answer_time, answers.u / len(tasks)),
            ]:
                t = np.r_[0, times, 155]
                y = np.r_[0, amounts.cumsum(), amounts.sum()]
                ax.step(t, y, where="post", **line)
                samples = np.array([30, 60, 90, 120]) + METHODS.index(method)
                ax.plot(
                    samples,
                    y[np.searchsorted(t, samples, side="right") - 1],
                    **(style(method) | {"ls": "none", "ms": 3}),
                )
        for ax in (radio, payload, utility):
            ax.set_xlim(0, 155)
            ax.set_xticks([0, 30, 60, 90, 120, 155])
        radio.tick_params(bottom=False, labelbottom=False)
        payload.tick_params(labelbottom=False)
        for ax, limit, label in [(payload, 105, "Payload (MB)"), (utility, 0.24, "WTU")]:
            ax.set_ylim(0, limit)
            grid(ax)
            if col == 0:
                ax.set_ylabel(label)
            else:
                ax.tick_params(labelleft=False)
        utility.set_xlabel("Time (s)")
    legend(fig)
    save(fig, "fig_timeline")


def view_accuracy():
    OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
    d = pd.read_csv(DATA / "view-accuracy.csv")
    b = pd.read_csv(DATA / "view-controls.csv")
    f = pd.read_csv(DATA / "comparison-views.csv")
    fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.85))
    fig.subplots_adjust(bottom=0.32, top=0.86, right=0.99)
    fig.subplots_adjust(wspace=0.27, left=0.055)
    types = ["Quality Assessment", "Usability Assessment", "Scene Description", "Object Grounding"]
    sources = ["Real 2-drone", "Sim 3-drone", "Sim 5-drone", "Sim 6-drone"]
    for i, typ in enumerate(types):
        ax = axs[i]
        ax.set_title(f"({chr(97 + i)}) {typ.lower()}")
        for j, source in enumerate(sources):
            q = d[(d.task_type == typ) & (d.source == source)].sort_values("k")
            ax.errorbar(
                q.k,
                q.acc,
                yerr=[q.acc - q.ci_lo, q.ci_hi - q.acc],
                color=OI[j],
                marker=["o", "s", "^", "D"][j],
                label=source,
            )
        ax.axhline(0.25, color=".4", ls="--", lw=0.65, label="Chance (25%)")
        ax.axhline(
            b[b.task_type == typ].always_a.iloc[0], color=".5", ls=":", lw=0.8, label="Always option A"
        )
        ax.set(ylim=(0, 1), xlim=(-0.25, 6.25), xticks=range(7), xlabel="Committed views $k$")
        if i == 0:
            ax.set_ylabel("Accuracy")
        else:
            ax.set_yticklabels([])
    ax = axs[4]
    ax.set_title("(e) Scene comparison")
    ax.bar(range(4), f.acc, color=["#C9C9C9", OI[1], OI[2], OI[0]], width=0.65)
    ax.errorbar(range(4), f.acc, yerr=[f.acc - f.ci_lo, f.ci_hi - f.acc], fmt="none", ecolor=".15", lw=0.65)
    ax.axhline(0.25, color=".4", ls="--", lw=0.65)
    ax.set(xticks=range(4), xticklabels=["None", "UAV1", "UAV2", "Both"], ylim=(0, 1), xlabel="Views given")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="lower center", fontsize=6.2)
    save(fig, "fig_e0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    OUT = parser.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    absolute = pd.read_csv(DATA / "application.csv")
    view_accuracy()
    application(absolute)
    sequencing()
    admission()
    stopping()
    decision_and_sensitivity()
    transport()
    controlled(absolute)
    wireless(absolute)
    timeline()
