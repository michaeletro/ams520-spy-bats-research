"""Visual summary of empirical quote responses and the 30-minute pacing rerun."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INK, MUTED, TEAL, OCHRE = "#142e3e", "#526875", "#137d84", "#b05d29"


def main():
    strict = pd.read_csv(ROOT / "strict/response_summary.csv")
    endpoint = pd.read_csv(ROOT / "endpoint/response_summary.csv")
    raw = pd.read_csv(ROOT / "replay/empirical_replay_pairs.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": "#a5b0b8"})
    fig, ax = plt.subplots(1, 2, figsize=(11.3, 4.9), gridspec_kw={"width_ratios": (1.0, 1.05)})
    for row, label, color, fmt in ((endpoint, "Discrete endpoints · 7 dates", OCHRE, "o--"),
                                    (strict, "Continuous paths · 5 dates", TEAL, "o-")):
        mean = row.equal_date_ask_beta_bp_per_1pct
        ax[0].errorbar(row.horizon_seconds, mean,
                       yerr=(mean-row.approximate_ci_low, row.approximate_ci_high-mean),
                       capsize=3, color=color, fmt=fmt, linewidth=1.4, label=label)
    ax[0].axhline(0, color=MUTED, linewidth=1)
    ax[0].set_xscale("log")
    ax[0].set_xticks([1, 2, 5, 10, 15, 30, 60, 120], labels=[1, 2, 5, 10, 15, 30, 60, 120])
    ax[0].set_xlabel("Seconds after displayed ask size fell")
    ax[0].set_ylabel("Midpoint response per 1% of top-3 ask depth (bp)")
    ax[0].set_title("The quote response did not show stable decay", loc="left", weight="bold", fontsize=11)
    ax[0].legend(frameon=False, loc="upper left", fontsize=9)

    for i, (policy, cohort) in enumerate((("power_slope_changes","matched_completed"),("twap","own_deadline"))):
        for j, (scenario, color) in enumerate((("strict_positive_lag_response", TEAL),
                                              ("endpoint_positive_lag_response", OCHRE))):
            r = raw[(raw.scenario == scenario) & (raw.policy == policy) & (raw.cohort == cohort)
                    & (raw.dollars == 1000000) & (raw.deadline_minutes == 30)].iloc[0]
            y = 1 - i + (0.105 if j == 0 else -0.105)
            x0 = r.identical_cohort_baseline_mean_delta_bp if i == 0 else r.same_cohort_baseline_cvar95_delta_bp
            x1 = r.scale_1_mean_delta_bp if i == 0 else r.scale_1_cvar95_delta_bp
            ax[1].plot([x0, x1], [y,y], color=color, linewidth=2.7)
            ax[1].plot(x0,y, marker="o", mfc="white", mec=color, ms=8.4)
            ax[1].plot(x1,y, marker="o", mfc=color, mec=color, ms=4.1)
            ax[1].text(max(x0,x1) + .085, y, f"{x0:.3f} → {x1:.3f}", color=color, va="center", fontsize=9.4)
    ax[1].axvline(0, color=MUTED, linewidth=1)
    ax[1].set(ylim=(-.39, 1.45), xlim=(-.13, 3.85), yticks=[],
              xlabel="Extra cost versus fastest feasible (bp)")
    ax[1].text(.025, 1.28, "Power with slope changes · mean on common completions", fontsize=9.3, weight="bold")
    ax[1].text(.025, .28, "Time-paced buying · 95% CVaR on common marked starts", fontsize=9.3, weight="bold")
    ax[1].spines["left"].set_visible(False)
    ax[1].set_title("$1M at 30 minutes · baseline → proxy stress", loc="left", weight="bold", fontsize=11)
    fig.suptitle("What the SPY/BATS archive says about buying pressure", x=.076, y=.967, ha="left",
                 fontsize=19, weight="bold")
    fig.text(.076, .881, "Displayed ask withdrawals are a quote-liquidity proxy. Colors identify the two estimation samples throughout.",
             fontsize=10, color=MUTED)
    fig.text(.076, .051, "Left: exploratory 95% intervals across dates. Right: baseline and stressed comparisons use the same starts within each color.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=.075, right=.979, bottom=.19, top=.78, wspace=.2)
    fig.savefig(ROOT / "empirical_pressure.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
