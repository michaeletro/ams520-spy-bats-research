"""Check and visualize the archived execution sensitivity summaries."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from ams520_summary import COLORS, load_tables
from ams520_visuals import GRID, INK, MUTED, STYLE

ROOT = Path(__file__).resolve().parents[1]
POLICY_LABELS = {
    "fastest_feasible": "Fastest feasible",
    "flex_slope_changes": "Monotone + levels and changes",
    "twap": "Time paced",
}
COMPONENTS = ("timing", "spread", "walking", "adverse", "fees", "unfinished_mark")
CVAR = "date_weighted_marked_cvar95_bp"


def sensitivity_checks(tables):
    """Cross-check counts, decomposition and rankings without case-level inputs."""
    short = tables["inventory_replay"]
    fees = tables["fee_stress"]
    tail = tables["tail_attribution"].set_index("policy", verify_integrity=True)
    risk = tables["unit_risk"].query(
        "deadline_seconds == 1800 and operational_mode == 'segment_resume_same_run_epoch'"
    ).set_index("policy", verify_integrity=True)
    designs = ["track", "inventory_penalty", "fee_per_child_research_cash"]
    short_groups = list(short.groupby(designs))
    fee_groups = list(fees.groupby("fee_per_child_research_cash"))
    mean_columns = [f"marked_mean_{part}_bps" for part in COMPONENTS]
    tail_columns = [f"tail_{part}_bps" for part in COMPONENTS]
    learned = [policy for policy in tail.index if policy.startswith(("power_", "flex_"))]
    fee_baseline = fees.loc[fees.fee_per_child_research_cash.eq(0)].set_index("policy")
    valid = {
        "The 60-second grid uses the same 682 starts and 590 marks per track":
            len(short_groups) == 12 and short.replay_starts.eq(682).all()
            and short.marked_starts.eq(590).all() and short.source_dates.eq(8).all()
            and all(group.policy.nunique() == len(group) == 9 for _, group in short_groups),
        "Fastest leads completion and marked CVaR in the 60-second grid":
            all(group.loc[group.completed.idxmax(), "policy"] == "fastest_feasible"
                and group.loc[group[CVAR].idxmin(), "policy"] == "fastest_feasible"
                for _, group in short_groups),
        "The 30-minute fee overlay preserves starts, completion and cash eligibility":
            len(fee_groups) == 5 and fees.replay_starts.eq(53).all()
            and fees.marked_starts.eq(39).all() and fees.marked_source_dates.eq(6).all()
            and fees.overbudget_starts.eq(0).all() and fees.overbudget_marked_starts.eq(0).all()
            and all(group.policy.nunique() == len(group) == 9 for _, group in fee_groups)
            and fees.groupby("policy").original_completed.nunique().eq(1).all()
            and fees.groupby("policy").average_positive_fills.nunique().eq(1).all(),
        "The zero-fee baseline reconciles and fastest has lowest CVaR at all five fees":
            np.allclose(fee_baseline[CVAR], risk.loc[fee_baseline.index, "own_cvar95_bp"],
                        rtol=0, atol=1e-9)
            and all(group.loc[group[CVAR].idxmin(), "policy"] == "fastest_feasible"
                    for _, group in fee_groups),
        "The same total-loss tail weights recover the published CVaR and tail counts":
            tail.marked_starts.eq(39).all() and tail.marked_source_dates.eq(6).all()
            and np.allclose(tail[mean_columns].sum(axis=1), tail.date_weighted_marked_mean_bp,
                            rtol=0, atol=1e-9)
            and np.allclose(tail[tail_columns].sum(axis=1), tail[CVAR], rtol=0, atol=1e-9)
            and np.allclose(tail[CVAR], risk.loc[tail.index, "own_cvar95_bp"], rtol=0, atol=1e-9)
            and np.array_equal(tail.tail_observed_cases, risk.loc[tail.index, "own_tail_cases"])
            and np.array_equal(tail.tail_observed_dates, risk.loc[tail.index, "own_tail_dates"]),
        "All 9,530 positive fills across the six learned paths on the 39 marks occur at touch":
            len(learned) == 6 and tail.loc[learned, "marked_positive_fills"].sum() == 9530
            and tail.loc[learned, "marked_walking_fills"].eq(0).all()
            and tail.loc[learned, "marked_multilevel_fills"].eq(0).all(),
    }
    return {name: bool(passed) for name, passed in valid.items()}


def plot_sensitivity_results(tables):
    """Show policy replays and fixed-fill repricing in separately labeled panels."""
    short = tables["inventory_replay"].query(
        "track == 'discrete_snapshot' and fee_per_child_research_cash == 0"
    )
    fees = tables["fee_stress"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.6), layout="constrained")
        completion, short_tail, fees_tail = axes
        for policy, label in POLICY_LABELS.items():
            rows = short.loc[short.policy.eq(policy)].sort_values("inventory_penalty")
            settings = np.arange(len(rows))
            kwargs = {"color": COLORS[policy], "marker": "o", "lw": 1.7, "ms": 4,
                      "label": label}
            completion.plot(settings, rows.completed, **kwargs)
            short_tail.plot(settings, rows[CVAR], **kwargs)
            costs = fees.loc[fees.policy.eq(policy)].sort_values("fee_per_child_research_cash")
            fees_tail.plot(costs.fee_per_child_research_cash, costs[CVAR], **kwargs)
        for ax in (completion, short_tail):
            ax.set(xticks=[0, 1, 2], xticklabels=["0", "0.1", "1"],
                   xlabel="Inventory penalty (bp per slot)")
        completion.set(title="A. Earlier replay · 60 s", ylabel="Completed out of 682",
                       ylim=(115, 560))
        short_tail.set(title="B. Earlier replay · 60 s", ylabel="95% CVaR (bp) · 590 marks",
                       ylim=(5.17, 5.65))
        fees_tail.set(title="C. Fixed fills · 30 min", xlabel="Assumed fee per filled child ($)",
                      ylabel="95% CVaR (bp) · 39 marks", xticks=[0, .35, 1], ylim=(0, 98))
        completion.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        for ax in axes:
            ax.grid(axis="y", color=GRID)
        fees_tail.legend(loc="upper left", frameon=False, fontsize=7, labelcolor=MUTED)
        fig.suptitle("Decision sensitivities for 200-unit purchases", weight="bold", color=INK)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "submission_data")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "papers/latex/figures/execution_sensitivities.pdf")
    args = parser.parse_args()
    tables, _ = load_tables(args.data_dir)
    failed = [name for name, passed in sensitivity_checks(tables).items() if not passed]
    if failed:
        raise ValueError(f"Sensitivity checks failed: {failed}")
    figure = plot_sensitivity_results(tables)
    figure.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
