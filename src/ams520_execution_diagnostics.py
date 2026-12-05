"""Reproduce the fit-to-execution cost diagnostics from public aggregate tables."""

from argparse import ArgumentParser
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from ams520_summary import load_tables
from ams520_visuals import GRID, INK, MUTED, ORANGE, STYLE, TEAL

ROOT = Path(__file__).resolve().parents[1]
PAIRED_ARMS = {
    "power_slopes": "Power + levels",
    "power_slope_changes": "Power + levels and changes",
    "flex_slopes": "Monotone + levels",
    "flex_slope_changes": "Monotone + levels and changes",
}
REPLAY_ARMS = {
    "fastest_feasible": "Fastest feasible",
    "flex_slope_changes": "Monotone + levels and changes",
    "twap": "Time paced",
}
PAIRED_COMPONENTS = (
    "equal_date_delta_timing_bps",
    "equal_date_delta_spread_bps",
    "equal_date_delta_walking_bps",
)
MARKED_COMPONENTS = (
    "common_mean_timing_bp",
    "common_mean_spread_bp",
    "common_mean_walking_bp",
    "common_mean_own_residual_mark_bp",
)
CUTOFF_SECONDS = 1800
MODE = "segment_resume_same_run_epoch"


def _select_policies(frame, selector, column, labels):
    selected = frame.loc[selector & frame[column].isin(labels)].copy()
    ordered = selected.set_index(column, verify_integrity=True).loc[list(labels)].reset_index()
    ordered["label"] = ordered[column].map(labels)
    return ordered


def _check_components(frame, components, total, abs_tol):
    values = frame.loc[:, components].to_numpy()
    if not np.isfinite(values).all() or not np.allclose(
        values.sum(axis=1), frame[total], rtol=0, atol=abs_tol
    ):
        raise ValueError(f"Published mean cost does not reconcile: {total}")


def execution_diagnostics(tables):
    """Return separate 30-minute panels for 14 completed, 39 marked and 53 started buys."""
    pairs = tables["unit_paired"]
    _check_components(pairs, PAIRED_COMPONENTS, "equal_date_delta_bps", 1.1e-9)
    paired = _select_policies(
        pairs,
        pairs.deadline_seconds.eq(CUTOFF_SECONDS)
        & pairs.reference_policy.isin(["power_no_slopes", "flex_no_slopes"]),
        "model",
        PAIRED_ARMS,
    )

    risk = tables["unit_risk"]
    _check_components(risk, MARKED_COMPONENTS, "own_mean_bp", 1e-9)
    marked = _select_policies(
        risk, risk.deadline_seconds.eq(CUTOFF_SECONDS) & risk.operational_mode.eq(MODE),
        "policy", REPLAY_ARMS,
    )

    completion = tables["unit_completion"]
    exposure = _select_policies(
        completion,
        completion.deadline_seconds.eq(CUTOFF_SECONDS) & completion.operational_mode.eq(MODE),
        "policy", REPLAY_ARMS,
    )
    squared_exposure = exposure["equal_date_mean_remaining_squared_seconds"]
    exposure["exposure_multiple"] = squared_exposure / squared_exposure.iloc[0]

    if not (
        paired.matched_cases.eq(14).all() and paired.matched_dates.eq(3).all()
        and marked.common_case_count.eq(39).all() and marked.common_date_count.eq(6).all()
        and exposure.start_count.eq(53).all() and exposure.start_date_count.eq(8).all()
    ):
        raise ValueError("Execution diagnostic support differs from the published replay")
    return {"paired": paired, "marked": marked, "exposure": exposure}


def _signed_stack(ax, rows, components, colors, total):
    y = np.arange(len(rows))
    positive = np.zeros(len(rows))
    negative = np.zeros(len(rows))
    for component, color in zip(components, colors, strict=True):
        values = rows[component].to_numpy()
        ax.barh(y, values, height=.48, left=np.where(values >= 0, positive, negative), color=color)
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    ax.scatter(rows[total], y, color=INK, s=26, zorder=3, edgecolor="white", linewidth=.65)
    ax.set_yticks(y, rows.label, fontsize=9.6)
    ax.invert_yaxis()
    ax.axvline(0, color="#91a7b4", lw=1)
    ax.grid(axis="x", color=GRID)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)


def plot_execution_diagnostics(diagnostics):
    """Plot signed mean contributions. The CVaR labels are separate risk estimates."""
    pairs, marked = diagnostics["paired"], diagnostics["marked"]
    timing, spread, walking, residual = TEAL, ORANGE, "#8e9ba8", "#6b81ab"
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(2, 1, figsize=(9.2, 5.75))
        _signed_stack(left, pairs, PAIRED_COMPONENTS, (timing, spread, walking),
                      "equal_date_delta_bps")
        left.set_title("A. Adding slopes changes timing more than spread", loc="left",
                       fontsize=12, fontweight="bold", color=INK, pad=12)
        left.set_ylim(3.44, -.95)
        left.set(xlim=(-.15, .13), xticks=[-.12, -.08, -.04, 0, .04, .08, .12],
                 xlabel="Mean cost difference versus the same family's base (bp)")
        for i, change in enumerate(pairs.equal_date_delta_bps):
            left.annotate(f"{change:+.3f}", (change, i),
                          xytext=(5 if change >= 0 else -5, .5),
                          textcoords="offset points", va="center",
                          ha="left" if change >= 0 else "right", color=MUTED, fontsize=8.6)
        left.text(.97, .97, "14 completed starts · 3 dates", ha="right",
                  va="top", transform=left.transAxes, fontsize=9, color=MUTED)
        left.text(.97, .07, "Paired walking difference: 0 bp", ha="right",
                  transform=left.transAxes, fontsize=8.7, color=MUTED)

        _signed_stack(right, marked, MARKED_COMPONENTS, (timing, spread, walking, residual),
                      "own_mean_bp")
        right.set_title("B. A lower mean can coincide with a larger tail loss", loc="left",
                        fontsize=12, fontweight="bold", color=INK, pad=12)
        right.set_ylim(2.63, -.75)
        right.set(xlim=(-7.1, 1.05), xticks=[-7, -6, -5, -4, -3, -2, -1, 0, 1],
                  xlabel="Date-balanced mean marked cost (bp)")
        right.text(.03, .97, "39 marked starts · 6 dates", va="top",
                   transform=right.transAxes, fontsize=9, color=MUTED)
        for i, (mean, cvar) in enumerate(zip(marked.own_mean_bp, marked.own_cvar95_bp)):
            right.text(1.02, i, f"{mean:+.2f}", transform=right.get_yaxis_transform(),
                       ha="left", va="center", fontsize=9.1, color=INK)
            right.text(1.17, i, f"{cvar:.2f}", transform=right.get_yaxis_transform(),
                       ha="left", va="center", fontsize=9.1, color=INK)
        right.text(1.02, 1.05, "Mean", transform=right.transAxes, ha="left",
                   fontweight="bold", fontsize=9, color=MUTED)
        right.text(1.17, 1.05, "CVaR95", transform=right.transAxes, ha="left",
                   fontweight="bold", fontsize=9, color=MUTED)

        handles = [Patch(color=color, label=label) for color, label in
                   [(timing, "Timing"), (spread, "Spread"), (walking, "Walking"),
                    (residual, "Residual mark")]]
        handles.append(Line2D([], [], color=INK, marker="o", linestyle="none", label="Mean total"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .015),
                   ncols=5, frameon=False, fontsize=9.1)
        fig.subplots_adjust(left=.29, right=.845, top=.92, bottom=.17, hspace=.63)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "submission_data")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "papers/latex/figures/execution_cost_diagnostics.pdf")
    args = parser.parse_args()
    tables, _ = load_tables(args.data)
    fig = plot_execution_diagnostics(execution_diagnostics(tables))
    fig.savefig(args.output, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()

