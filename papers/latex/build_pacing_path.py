"""Aggregate saved simulated fills into common-start acquisition paths."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
POLICIES = {
    "fastest_feasible": ("Fastest feasible", "#31568a", "-"),
    "twap": ("Paced buying", "#7d572c", ":"),
    "current_book_persistence": ("Current-book persistence", "#63727f", "-."),
    "power_no_slopes": ("Power, base", "#785595", "--"),
    "flex_slope_changes": ("Monotone, levels + changes", "#087a76", "-"),
}

def build(source):
    paths = {name: source / (name + ".csv.gz") for name in ["outcomes", "fills"]}
    outcomes = pd.read_csv(paths["outcomes"], usecols=[
        "program_id", "policy", "start_ns", "deadline_ns", "executed_quantity", "target_quantity"
    ])
    fills = pd.read_csv(paths["fills"], usecols=[
        "program_id", "policy", "fill_ns", "filled_quantity"
    ])
    assert len(outcomes) == 53 * 9 and outcomes.target_quantity.eq(200).all()
    assert not outcomes.duplicated(["program_id", "policy"]).any()
    assert outcomes.groupby("policy").program_id.nunique().eq(53).all()
    native_seconds = np.arange(1801)
    grid = []
    for policy in POLICIES:
        summary = outcomes[outcomes.policy.eq(policy)]
        selected = fills[fills.policy.eq(policy)].merge(summary, on=["policy", "program_id"], validate="many_to_one")
        lag = selected.fill_ns - selected.start_ns
        assert lag.between(1_000_000_000, 1800 * 1_000_000_000).all()
        assert lag.mod(1_000_000_000).eq(0).all()
        totals = selected.groupby("program_id").filled_quantity.sum().reindex(summary.program_id, fill_value=0)
        np.testing.assert_allclose(totals, summary.executed_quantity, atol=1e-8)
        increments = np.bincount(lag // 1_000_000_000, weights=selected.filled_quantity, minlength=len(native_seconds))
        average = np.cumsum(increments) / 53
        grid.append(pd.DataFrame({"elapsed_seconds": native_seconds, "policy": policy, "mean_units_acquired": average}))
    result = pd.concat(grid, ignore_index=True)
    result.to_csv(HERE / "data/pacing_paths.csv", index=False, float_format="%.9f")
    (HERE / "data/pacing_path_sources.json").write_text(json.dumps(
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}, indent=2) + "\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": "#162a40", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.2, 3.55))
    for policy, (label, color, line) in POLICIES.items():
        data = result[result.policy.eq(policy)]
        ax.step(data.elapsed_seconds / 60, data.mean_units_acquired, where="post", label=label, color=color, linestyle=line, linewidth=2)
    ax.set(xlim=(0, 30), ylim=(0, 208), xlabel="Minutes since the purchase started", ylabel="Mean reported units acquired")
    ax.set_xticks(np.arange(0, 31, 5))
    ax.set_yticks(np.arange(0, 201, 50))
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(pad=.75)
    fig.savefig(HERE / "figures/pacing_path.pdf")
    print(result[result.elapsed_seconds.isin([300, 900, 1800])].pivot(index="policy", columns="elapsed_seconds", values="mean_units_acquired").round(2).to_string())

if __name__ == "__main__":
    build(Path(sys.argv[1]))
