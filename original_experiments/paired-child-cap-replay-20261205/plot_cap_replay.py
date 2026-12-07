"""Build figures from the completed, aggregate-only child-cap replay tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CAPS = (25, 50, 100)
CAP_STYLE = {25: ("#385776", "o"), 50: ("#108080", "s"), 100: ("#B55B1A", "^")}
DEADLINES = (5, 10, 15, 30)
FAMILIES = {"power": "State power", "flex": "Monotone marginal"}
MODEL_STYLE = {
    "no_slopes": ("Base", "#47627A", "o", "-"),
    "slopes": ("+ Slope levels", "#138584", "s", "-"),
    "slope_changes": ("+ Slope levels and changes", "#955487", "^", "-"),
    "fastest_feasible": ("Fastest feasible", "#192D3D", "d", (0, (3, 2))),
    "twap": ("Paced buying", "#A9581F", "x", (0, (1, 2))),
    "current_book_persistence": ("Current-book persistence", "#5B6371", "+", (0, (5, 3, 1, 3))),
}
THEME = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "pdf.fonttype": 42,
    "text.color": "#21374C",
    "axes.labelcolor": "#21374C",
    "xtick.color": "#4B6174",
    "ytick.color": "#4B6174",
}


def prepare_axes(axis):
    for edge in ("top", "right"):
        axis.spines[edge].set_visible(False)
    for edge in ("bottom", "left"):
        axis.spines[edge].set_color("#D7E1E9")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E0E8EF", linewidth=.7)
    axis.tick_params(length=0, pad=4, labelsize=8)
    axis.yaxis.set_major_locator(MaxNLocator(4))


def primary(path):
    frame = pd.read_csv(path)
    return frame[(frame.track == "discrete_snapshot")
                 & (frame.operational_mode == "segment_resume_same_run_epoch")].copy()


def lines_by_caps(frame, target):
    data = frame[frame.deadline_seconds.eq(1800)].set_index(["cap", "policy"])
    if len(data) != 27:
        return False
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="col")
    figure.subplots_adjust(left=.165, right=.986, bottom=.238, top=.865, wspace=.44, hspace=.32)
    metrics = ("completed", "all_deadline_mean_bp", "all_deadline_cvar95_bp")
    mark_counts = data.all_deadline_marked_starts.unique()
    if len(mark_counts) != 1 or mark_counts[0] == 0:
        return False
    titles = ("Completed buys", "Mean marked shortfall", "95% CVaR")
    units = ("Starts completed", "Basis points", "Basis points")
    controls = ("fastest_feasible", "twap", "current_book_persistence")
    arms = ("no_slopes", "slopes", "slope_changes")
    legend = {}
    for i, (family, name) in enumerate(FAMILIES.items()):
        for j, (metric, title) in enumerate(zip(metrics, titles)):
            axis = axes[i, j]
            prepare_axes(axis)
            axis.set_xticks(CAPS)
            if i == 0:
                axis.set_title(title, loc="left", weight="bold", fontsize=9.8, pad=8)
            axis.set_ylabel(units[j], fontsize=7.6, labelpad=3)
            if j == 0:
                axis.text(-.48, .50, name, rotation=90, ha="center", va="center",
                          transform=axis.transAxes, weight="bold", fontsize=8.4)
            for variant in (*controls, *arms):
                policy = variant if variant in controls else f"{family}_{variant}"
                y = [data.loc[(cap, policy), metric] for cap in CAPS]
                label, color, marker, linestyle = MODEL_STYLE[variant]
                legend[variant], = axis.plot(CAPS, y, label=label, color=color, marker=marker,
                                             linestyle=linestyle, linewidth=1.5, markersize=4)

    figure.text(.165, .965, f"30-minute deadline   |   Completion across 53 starts   |   Cost across {mark_counts[0]} common marked starts",
                fontsize=8.1, color="#465C6E")
    figure.supxlabel("Absolute child cap (units)", fontsize=8.6, y=.156)
    figure.legend(handles=[legend[k] for k in (*arms, *controls)], loc="lower center",
                  bbox_to_anchor=(.55,.019), ncols=3, frameon=False, columnspacing=1.35,
                  fontsize=7.6, handlelength=2.35)
    figure.savefig(target, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)
    return True


def contrasts_over_deadlines(frame, target):
    if set(frame.deadline_seconds) != {deadline * 60 for deadline in DEADLINES}:
        return False
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 4.7), sharex=True, sharey="col")
    figure.subplots_adjust(left=.172, right=.979, bottom=.225, top=.875, wspace=.31, hspace=.31)
    metrics = ("mean_marked_delta_bp", "cvar95_delta_bp")
    titles = ("Change in mean marked cost", "Change in 95% CVaR")
    effects = {"levels_minus_base": ("-", "Levels − base"),
               "changes_minus_levels": ((0, (5, 2)), "Changes − levels")}
    for i, (family, name) in enumerate(FAMILIES.items()):
        for j, (metric, title) in enumerate(zip(metrics, titles)):
            axis = axes[i, j]
            prepare_axes(axis)
            axis.set_xticks(DEADLINES)
            axis.set_ylabel("Difference (bp)")
            axis.axhline(0, color="#7F91A1", linewidth=.85)
            if i == 0:
                axis.set_title(title, loc="left", weight="bold", fontsize=10, pad=8)
            if j == 0:
                axis.text(-.37, .50, name, rotation=90, ha="center", va="center",
                          transform=axis.transAxes, weight="bold", fontsize=8.5)
            for cap, (color, marker) in CAP_STYLE.items():
                for effect, (dash, _) in effects.items():
                    selected = frame[(frame.family == family) & (frame.cap == cap)
                                     & (frame.contrast == effect)].sort_values("deadline_seconds")
                    axis.plot(selected.deadline_seconds / 60, selected[metric], color=color,
                              linestyle=dash, marker=marker, markersize=4, linewidth=1.4)

    counts = frame.groupby("deadline_seconds").common_marked_starts.first()
    count_text = "/".join(str(int(counts[deadline * 60])) for deadline in DEADLINES)
    figure.text(.172, .967, f"Common marked starts at 5/10/15/30 minutes  |  {count_text}",
                fontsize=8.1, color="#465C6E")
    figure.supxlabel("Purchase deadline (minutes)", fontsize=8.6, y=.142)
    caps = [Line2D([], [], color=color, marker=marker, label=f"{cap} units")
            for cap, (color, marker) in CAP_STYLE.items()]
    arms = [Line2D([], [], color="#4B6174", linestyle=dash, label=label)
            for dash, label in effects.values()]
    figure.legend(handles=[*caps, *arms], loc="lower center", bbox_to_anchor=(.53,.02),
                  ncols=5, frameon=False, columnspacing=1.1, fontsize=7.7, handlelength=1.9)
    figure.savefig(target, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "summary")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(THEME):
        lines_by_caps(primary(options.summary / "summary_by_policy.csv"),
                      options.output / "primary_cap_policy_30m.pdf")
        contrasts_over_deadlines(primary(options.summary / "paired_policy_contrasts.csv"),
                                 options.output / "primary_cap_slope_contrasts.pdf")


if __name__ == "__main__":
    main()
