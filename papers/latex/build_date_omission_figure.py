"""Plot date-omission sensitivity from the archived matched-replay summary."""
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "followup_750k_date_drop.csv"
OUTPUT = ROOT / "figures" / "matched_750k_leave_one_date_out.pdf"

ORDER = (
    ("none", "All dates"),
    ("2026-10-09", "Omit Oct 9"),
    ("2026-10-16", "Omit Oct 16"),
    ("2026-10-20", "Omit Oct 20"),
    ("2026-10-23", "Omit Oct 23"),
    ("2026-10-27", "Omit Oct 27"),
)
with DATA.open(newline="", encoding="utf-8") as handle:
    rows = {row["excluded_date"]: row for row in csv.DictReader(handle)}
assert set(rows) == {date for date, _ in ORDER}

ink = "#17354C"
accent = "#007E83"
negative = "#AF602A"
muted = "#486076"
grid = "#DEE8EA"
fig, ax = plt.subplots(figsize=(8.2, 4.05))
fig.subplots_adjust(left=.235, bottom=.235, right=.97, top=.85)
for i, (date, label) in enumerate(ORDER):
    row = rows[date]
    diff = float(row["fastest_cvar_bp"]) - float(row["monotone_slopes_cvar_bp"])
    assert math.isclose(diff, -float(row["delta_slopes_minus_fastest_bp"]), abs_tol=1e-12)
    assert int(row["dates"]) == (5 if date == 'none' else 4)
    color = ink if i == 0 else accent if diff > 0 else negative
    if i == 0:
        ax.axhspan(i-.42, i+.42, color="#E7F3F1", zorder=0)
    ax.plot([0, diff], [i, i], color=color, linewidth=2.2 if i == 0 else 1.6, zorder=2)
    ax.scatter(diff, i, color=color, s=62 if i == 0 else 44, zorder=3)
    ax.annotate(f"{diff:+.3f}", (diff, i), xytext=(8 if diff > 0 else -8, 0),
                textcoords="offset points", va="center", ha="left" if diff > 0 else "right",
                color=color, fontsize=11, weight="bold")
ax.set_yticks(range(len(ORDER)), [
    f"{label}  ({rows[date]['starts']})" for date, label in ORDER
], fontsize=11, color=ink)
ax.set_ylim(len(ORDER)-.5, -.5)
ax.set_xlim(-1.3, 1.18)
ax.set_xticks([-1.0, -.5, 0, .5, 1.0], ["−1.0", "−0.5", "0", "+0.5", "+1.0"])
ax.tick_params(axis="both", length=0, pad=7, labelcolor=muted)
ax.get_yticklabels()[0].set_weight("bold")
ax.axvline(0, color=muted, linewidth=1.05, zorder=1)
ax.grid(axis="x", color=grid, linewidth=.75, zorder=0)
ax.set_xlabel("95% CVaR difference in arrival bp (fastest minus monotone + slopes)",
              fontsize=10.5, color=ink, labelpad=13)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.text(-.67, 1.04, "Fastest has lower CVaR", color=negative, fontsize=10.5,
        weight="bold", ha="center", transform=ax.get_xaxis_transform())
ax.text(.64, 1.04, "Monotone + slopes has lower CVaR", color=accent, fontsize=10.5,
        weight="bold", ha="center", transform=ax.get_xaxis_transform())
fig.savefig(OUTPUT, metadata={"Title": "The $750K, 15-minute CVaR comparison by date omission"})
plt.close(fig)