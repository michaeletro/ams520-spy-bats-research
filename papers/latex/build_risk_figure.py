"""Plot tail-cost comparisons and export the prespecified paired inference summary."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent

def build(contrasts_path):
    costs = pd.read_csv(HERE / "data/joint_risk_common_mark.csv")
    fig, ax = plt.subplots(figsize=(8, 3.40))
    series = [
        ("fastest_feasible", "Fastest feasible", "#31568a", "-"),
        ("current_book_persistence", "Current-book persistence", "#63727f", "-."),
        ("twap", "Paced buying", "#7d572c", ":"),
        ("power_no_slopes", "Power, base", "#785595", "--"),
        ("flex_slope_changes", "Monotone, levels + changes", "#087a76", "-"),
    ]
    for policy, name, color, style in series:
        rows = costs[costs.policy.eq(policy)]
        ax.plot(rows.deadline_seconds / 60, rows.fixed30_cvar95_bp, linestyle=style, marker="o",
                label=name, linewidth=2, color=color)
    ax.set(xlabel="Purchase deadline (minutes)", ylabel="95% CVaR (bp)",
           xticks=[5, 10, 15, 30], ylim=(0, 12.5))
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(pad=1)
    fig.savefig(HERE / "figures/cvar_by_deadline.pdf")
    plt.close(fig)

    full = pd.read_csv(contrasts_path)
    selected = full.query(
        "cohort_kind == 'joint_all4' and cohort_family == 'joint' and "
        "operational_mode == 'segment_resume_same_run_epoch' and track == 'discrete_snapshot' "
        "and target_quantity == 200 and risk_bps == 0 and fee_per_child == 0 and "
        "metric == 'executed_shortfall_bps'"
    )
    selected = selected[~selected.reference_policy.eq("fastest_feasible")]
    assert len(selected) == 24 and selected.holm_family_size.eq(24).all()
    assert selected.matched_cases.eq(14).all() and selected.matched_dates.eq(3).all()
    assert selected.holm_adjusted_p.eq(1.).all()
    columns = ["deadline_seconds","model","reference_policy","matched_cases","matched_dates",
               "equal_date_delta_bps","equal_date_delta_timing_bps","equal_date_delta_spread_bps",
               "equal_date_delta_walking_bps","conditional_p_value","holm_adjusted_p","ci_status"]
    selected[columns].to_csv(HERE / "data/paired_completed_tests.csv", index=False, float_format="%.9f")
    print(selected[selected.deadline_seconds.eq(1800)][columns].to_string(index=False))
    (HERE / "data/paired_test_source.json").write_text(json.dumps(
        {contrasts_path.name: hashlib.sha256(contrasts_path.read_bytes()).hexdigest()},
        indent=2)+"\n")

if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    build(Path(sys.argv[1]))
