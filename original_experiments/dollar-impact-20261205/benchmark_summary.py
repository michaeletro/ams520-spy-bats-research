"""Produce compact deterministic numbers for the benchmark and the prior learned comparison."""
import csv
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
WATCH = ("twap", "power_slope_changes")


def rows(name):
    with (R / name).open(newline="") as f:
        return list(csv.DictReader(f))


def pick(record):
    return record["depth"] == "top3" and record["half_life_s"] == "30" and record["policy"] in WATCH


def lookup(records, *keys):
    return {tuple(r[k] for k in keys): r for r in records}


def run():
    matched = lookup(filter(pick, rows("matched_completed_crossovers.csv")), "dollars", "deadline_minutes", "policy")
    marked = lookup((r for r in rows("marked_crossovers.csv") if pick(r) and r["mark"] == "own_deadline"),
                    "dollars", "deadline_minutes", "policy")
    out = []
    for size, mins, policy in sorted(set(matched)):
        a, b = matched[size, mins, policy], marked[size, mins, policy]
        out.append({
            "dollars": size, "deadline_minutes": mins, "policy": policy,
            "completed": a["compared_policy_completed"], "fastest_completed": a["fastest_completed"],
            "matched_pairs": a["paired_completions"], "paired_dates": a["paired_dates"],
            "mean_delta_at_zero_bp": a["baseline_cost_delta_bp"],
            "mean_delta_loading": a["pressure_delta_bp_per_coefficient"],
            "coefficient_mean_tie": a["cheaper_interval_start_under_cash"],
            "cheaper_until_coefficient": a["cheaper_interval_end_under_cash"],
            "mean_status": a["crossing_status"], "max_mean_coefficient_under_cash": a["max_coefficient_under_cash"],
            "cvar_delta_at_zero_bp": b["baseline_cvar_delta_bp"],
            "cvar_cheaper_intervals": b["cvar_cheaper_intervals"],
            "max_cvar_coefficient_under_cash": b["max_coefficient_under_cash"],
            "cvar_evaluated_through_coefficient": b["evaluated_through_coefficient"],
        })
    with (R / "benchmark_summary_30s_top3.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        if r["dollars"] == "1000000" or r["policy"] == "twap":
            print(" ".join(f"{name}={value}" for name, value in r.items()))


if __name__ == "__main__":
    run()
