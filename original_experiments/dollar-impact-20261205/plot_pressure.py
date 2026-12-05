"""Plot how benchmark rankings respond to modeled quote pressure."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FAST = "fastest_feasible"
POLICIES = {
    "twap": ("Time-paced buying", "#286475"),
    "power_slope_changes": ("Power with slopes and changes", "#b24f2c"),
}


def read(name):
    with (RESULTS / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    marked = read("sensitivity_grid.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4), sharex=True)
    for col, deadline in enumerate((10, 30)):
        for i, (outcome, metric, label) in enumerate((
            ("matched_completed", "mean_delta_bp", "Mean executed cost difference (bp)"),
            ("own_deadline", "cvar_delta_bp", "95% CVaR difference (bp)"),
        )):
            ax = axes[i, col]
            for policy, (name, color) in POLICIES.items():
                rows = [r for r in marked if r["dollars"] == "1000000" and r["depth"] == "top3"
                        and r["half_life_s"] == "30" and int(r["deadline_minutes"]) == deadline
                        and r["policy"] == policy and r["outcome"] == outcome and r[metric]
                        and float(r["coefficient_bp"]) <= 0.15]
                x = [float(r["coefficient_bp"]) for r in rows]
                y = [float(r[metric]) for r in rows]
                ax.plot(x, y, marker="o", ms=3.5, lw=2.1, color=color, label=name)
            ax.axhline(0, color="#263644", lw=1.2, alpha=.72, ls="--")
            ax.grid(axis="y", color="#d7dfe4", lw=.7)
            if col == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(f"{deadline}-minute deadline", loc="left", fontsize=13, weight="bold")
            else:
                ax.set_xlabel("Pressure added per 1% of top-3 ask depth (bp)")
    fig.suptitle("$1M SPY purchase under modeled price pressure",
                 x=.10, y=.97, ha="left", fontsize=19, weight="bold", color="#142b3b")
    fig.text(.10, .905, "Each line is policy cost minus fastest feasible. Below zero favors the slower schedule. Pressure half-life is 30 seconds.",
             fontsize=9.3, color="#415260")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.52, .065), ncol=2, frameon=False)
    fig.text(.10, .035, "Top panels use pairwise completed purchases. Bottom panels use 39 common marked starts.",
             color="#415260", fontsize=9)
    fig.subplots_adjust(left=.10, right=.98, bottom=.20, top=.83, wspace=.19, hspace=.28)
    fig.savefig(RESULTS / "dollar_price_pressure.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    main()

