"""Plot the teaching example and four report exhibits from public study tables."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from ams520_summary import (
    COLORS, DEADLINES, POLICIES, load_tables, matched_dollars, static_results,
)

INK = "#172f45"
MUTED = "#486076"
GRID = "#dfe9ef"
TEAL = "#087a76"
ORANGE = "#b04d20"
REPO = Path(__file__).resolve().parents[1]

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9aafbd",
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "pdf.fonttype": 42,
}


def sweep_figure():
    """Use the report's illustrative 150-unit ask ladder and curve parameters."""
    ask_quantities = np.array([50, 50, 50])
    ask_prices_bp = np.array([1, 2, 3])
    endpoints = np.r_[0, ask_quantities.cumsum()]
    size = np.arange(1, endpoints[-1] + 1)
    fills = np.clip(size[:, None] - endpoints[:-1], 0, ask_quantities)
    exact = (fills @ ask_prices_bp) / size
    power = ask_prices_bp[0] + size / endpoints[-1]

    with plt.rc_context(STYLE):
        fig, (ladder, curve) = plt.subplots(1, 2, figsize=(9.5, 3.7), layout="constrained")
        for ax in (ladder, curve):
            ax.set(xlim=(0, 150), xticks=endpoints, xlabel="Buy size (units)")
            ax.grid(axis="y", color=GRID)
            ax.axvline(100, color="#9aafbd", lw=1, linestyle=":")
        ladder.stairs(ask_prices_bp, endpoints, color=TEAL, lw=2.2, baseline=None)
        ladder.set(title="A. Price of the next unit", ylabel="Ask above midpoint (bp)",
                   yticks=ask_prices_bp, ylim=(0.8, 3.25))
        for start, end, price in zip(endpoints[:-1], endpoints[1:], ask_prices_bp):
            ladder.text((start + end) / 2, price + 0.11, "50 units", ha="center", color=MUTED)
        curve.plot(size, exact, color=TEAL, lw=2.25, label="Exact sweep = monotone")
        curve.plot(size, power, color=ORANGE, lw=1.85, linestyle="--", label="State power")
        curve.scatter([100, 100], [exact[99], power[99]], color=[TEAL, ORANGE], zorder=4)
        curve.annotate(f"{exact[99]:.2f} bp", (100, exact[99]), xytext=(5, -16),
                       textcoords="offset points", color=TEAL, weight="bold")
        curve.annotate(f"{power[99]:.2f} bp", (100, power[99]), xytext=(-7, 10),
                       textcoords="offset points", color=ORANGE, weight="bold", ha="right")
        curve.set(title="B. Average cost of the whole buy", ylabel="Average above midpoint (bp)",
                  yticks=[1, 1.25, 1.5, 1.75, 2], ylim=(0.92, 2.12))
        curve.legend(loc="upper left", frameon=False, fontsize=9)
        fig.suptitle("Illustrative 150-unit ask ladder", weight="bold")
    return fig


def daily_rmse_figure(static):
    """Show each static comparison on the same observed books, by test date."""
    pooled = static_results(static)
    families = (("Power", "State power"), ("Flexible", "Monotone marginal"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), sharex=True, sharey=True)
        for ax, (family, label) in zip(axes, families):
            rows = static.loc[static.family.eq(family) & static.date.ne("equal_date_pooled")]
            rows = rows.sort_values("date")
            y = np.arange(len(rows))
            base, slopes = rows.without_slopes_rmse_bp, rows.with_slopes_rmse_bp
            ax.hlines(y, slopes, base, color="#a8bac7", lw=2)
            ax.scatter(base, y, marker="o", s=36, facecolor="white", edgecolor=INK, zorder=3)
            ax.scatter(slopes, y, marker="D", s=31, color=TEAL, zorder=4)
            ax.set(title=f"{label}  /  pooled RMSE ↓ {pooled.loc[family, 'reduction_pct']:.2f}%",
                   yticks=y, xlim=(0.035, 0.10), xticks=[0.04, 0.06, 0.08, 0.10])
            ax.set_yticklabels([f"{'Oct' if date[5:7] == '10' else 'Nov'} {int(date[-2:])}" for date in rows.date])
            ax.grid(axis="x", color=GRID)
        axes[0].invert_yaxis()
        fig.supxlabel("Held-out same-book RMSE (bp)  /  lower is better", y=.13)
        keys = [
            Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=INK,
                   linestyle="none", label="Base features"),
            Line2D([], [], marker="D", color=TEAL, linestyle="none", label="Adds slope levels"),
        ]
        fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, -.005),
                   ncols=2, frameon=False, fontsize=9)
        fig.subplots_adjust(left=.08, right=.98, top=.88, bottom=.27, wspace=.14)
    return fig


def _marker_options(policy):
    return {
        "fastest_feasible": ("*", 123), "twap": ("x", 44),
        "power_no_slopes": ("o", 40), "power_slopes": ("^", 40),
        "power_slope_changes": ("s", 40), "flex_no_slopes": ("o", 40),
        "flex_slopes": ("^", 40), "flex_slope_changes": ("s", 40),
    }[policy]


def pacing_tradeoff_figure(dollar):
    """Plot both objectives for all eight policies on exactly the same 35 starts."""
    matched = matched_dollars(dollar)
    rows = matched[matched.target_usd.eq(750_000)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True)
        for ax, deadline in zip(axes.flat, DEADLINES):
            subset = rows[rows.deadline_min.eq(deadline)].set_index("policy")
            assert len(subset) == 8
            for policy in subset.index:
                r = subset.loc[policy]
                marker, size = _marker_options(policy)
                ax.scatter(r.completed_on_same_marked_starts, r.cvar95_bp, marker=marker,
                           color=COLORS[policy], s=size, zorder=4 if policy == "fastest_feasible" else 3)
            ax.set(title=f"{deadline} minutes", xlim=(6, 36), ylim=(6.35, 12.3),
                   xticks=[10, 20, 30, 35], yticks=[7, 8, 9, 10, 11, 12])
            ax.grid(color=GRID)
            if deadline == 15:
                for policy, offset in (("fastest_feasible", (-9, 17)), ("flex_slopes", (-72, 13))):
                    r = subset.loc[policy]
                    ax.scatter(r.completed_on_same_marked_starts, r.cvar95_bp, marker="o",
                               facecolors="none", edgecolors=COLORS[policy], s=179, lw=.9, zorder=5)
                    ax.annotate(f"{r.cvar95_bp:.3f} bp, {int(r.completed_on_same_marked_starts)}/35",
                                (r.completed_on_same_marked_starts, r.cvar95_bp), xytext=offset,
                                textcoords="offset points", fontsize=8, color=COLORS[policy],
                                ha="right" if policy == "fastest_feasible" else "left",
                                arrowprops={"arrowstyle": "-", "color": COLORS[policy], "lw": .8})
        fig.suptitle("$750K purchase  /  35 matched starts across five dates", weight="bold")
        fig.supxlabel("Completed purchases out of 35  /  higher is better", y=.125)
        fig.supylabel("95% CVaR (bp)  /  lower is better", x=.025)
        keys = []
        for policy in POLICIES:
            if policy == "current_book_persistence":
                continue
            marker, _ = _marker_options(policy)
            keys.append(Line2D([], [], marker=marker, color=COLORS[policy], markersize=8,
                               linestyle="none", label=POLICIES[policy]))
        fig.legend(handles=keys, loc="lower center", ncols=4, frameon=False,
                   fontsize=8.5, columnspacing=1.55)
        fig.subplots_adjust(left=.1, right=.98, bottom=.23, top=.87, wspace=.12, hspace=.32)
    return fig


def pressure_threshold_figure(crossings):
    """Compare the published fixed-fill CVaR crossover assumptions."""
    scope = crossings.query(
        "dollars == 1000000 and deadline_minutes == 30 and mark == 'own_deadline'"
        " and reference == 'fastest_feasible'"
    )
    assert scope.common_starts.eq(39).all() and scope.dates.eq(6).all()
    depths, half_lives = ("top3", "top10"), (5, 30, 120)
    panels = [("power_slope_changes", "Power with slopes and changes"), ("twap", "Time-paced buying")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
        norm = LogNorm(vmin=.05, vmax=2.6)
        for ax, (policy, label) in zip(axes, panels):
            sub = scope.loc[scope.policy.eq(policy)]
            values = sub.pivot(index="depth", columns="half_life_s",
                               values="cvar_first_cheaper_coefficient").loc[list(depths), list(half_lives)]
            image = ax.imshow(values, cmap="YlGnBu", norm=norm, aspect="auto")
            for row, col in np.ndindex(values.shape):
                value = values.iloc[row, col]
                ax.text(col, row, f"{value:.3f}", color="white" if norm(value) > .52 else INK,
                        ha="center", va="center", weight="bold", fontsize=13)
            ax.set(title=label, xticks=range(3), xticklabels=["5 s", "30 s", "120 s"],
                   yticks=range(2), yticklabels=["Top 3 asks", "Top 10 asks"] if ax == axes[0] else [])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.suptitle("$1M at 30 minutes  /  CVaR tie with fastest feasible", weight="bold")
        fig.supxlabel("Assumed pressure half-life", y=.18)
        fig.text(.5, .055, "Threshold in bp per 1% of the selected displayed ask depth",
                 ha="center", color=MUTED)
        fig.subplots_adjust(left=.135, right=.90, bottom=.29, top=.77, wspace=.13)
        scale = fig.colorbar(image, cax=fig.add_axes([.92, .29, .018, .48]),
                             ticks=[.05, .1, .25, .5, 1, 2])
        scale.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2g"))
        scale.ax.tick_params(axis="y", labelsize=8)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO / "submission_data")
    parser.add_argument("--output-dir", type=Path, default=REPO / "papers/latex/figures")
    args = parser.parse_args()
    tables, _ = load_tables(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, builder, inputs in (
        ("visual_sweep", sweep_figure, ()),
        ("visual_rmse_by_date", daily_rmse_figure, (tables["static"],)),
        ("visual_pacing_tradeoff", pacing_tradeoff_figure, (tables["dollar"],)),
        ("visual_pressure_thresholds", pressure_threshold_figure, (tables["pressure_crossings"],)),
    ):
        figure = builder(*inputs)
        figure.savefig(args.output_dir / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(figure)


if __name__ == "__main__":
    main()
