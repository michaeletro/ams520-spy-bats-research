"""Summarize the two policy outcomes on paired starts with verified marks."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "research/liquidity_aware_hedging"))
from orderbook.purchasing_inference import date_balanced_weights, empirical_cvar

CONTROL = "fastest_feasible"
CHALLENGER = "steep_monotone_then_fastest"
ARMS = (CONTROL, CHALLENGER)
MATCH = ("day", "start_ns", "start_us", "start_grid_id", "deadline_ns", "deadline_us", "terminal_mark_available",
         "terminal_mark_grid_id", "terminal_mark_us", "research_cash_budget", "target_quantity_exact")


def read_pairs(path):
    cohorts = defaultdict(list)
    starts = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            pair = json.loads(line)
            by_arm = {row["policy"]: row for row in pair["outcomes"]}
            assert len(by_arm) == len(pair["outcomes"]) == 2 and set(by_arm) == set(ARMS)
            a, b = (by_arm[policy] for policy in ARMS)
            assert all(a[field] == b[field] for field in MATCH)
            triggered = pair["meta"]["triggered"]
            assert a["program_id"] == b["program_id"] and a["program_id"] not in starts
            starts.add(a["program_id"])
            assert a["target_quantity"] == b["target_quantity"] == 200
            assert a["deadline_seconds"] == b["deadline_seconds"] == 600
            for row in (a,b):
                assert row["expected_price_change_bps"] == 0
                assert row["research_cash_spent"] <= row["research_cash_budget"]
                assert row["completed"] == (row["remaining_quantity"] == 0)
                if row["terminal_mark_available"]:
                    assert math.isfinite(row["marked_shortfall_bps"])
            if not triggered:
                assert a["completed"] == b["completed"]
                assert a["executed_shortfall_bps"] == b["executed_shortfall_bps"]
                if a["terminal_mark_available"]:
                    assert a["marked_shortfall_bps"] == b["marked_shortfall_bps"]
                assert b["before_switch_active_model_decisions"] == 0
            cohorts["all"].append(by_arm)
            cohorts[a["day"]].append(by_arm)
            if pair["meta"]["steep_at_arrival"]:
                cohorts["steep"].append(by_arm)
            if triggered:
                cohorts["triggered"].append(by_arm)
                cohorts[a["day"] + " triggered"].append(by_arm)
    return cohorts


def metrics(group):
    n = len(group)
    days = len({pair[CONTROL]["day"] for pair in group})
    marked = [pair for pair in group if pair[CONTROL]["terminal_mark_available"]]
    joint = [pair for pair in group if all(pair[p]["completed"] for p in ARMS)]
    labels = [pair[CONTROL]["day"] for pair in marked]
    weights = date_balanced_weights(labels) if marked else None
    record = {"starts": n, "arrival_dates": days, "verified_marks": len(marked),
              "marked_dates": len(set(labels)), "both_completed_starts": len(joint)}
    for prefix, policy in zip(("fastest","challenger"), ARMS):
        rows = [pair[policy] for pair in group]
        record[prefix + "_completed"] = sum(row["completed"] for row in rows)
        record[prefix + "_positive_fills"] = sum(row["positive_fills"] for row in rows)
        record[prefix + "_walking_fills"] = sum(row["walking_fills"] for row in rows)
        for field in ("mean_marked_shortfall_bp", "cvar95_bp", "tail_starts", "tail_dates",
                      "mean_timing_bp", "mean_spread_bp", "mean_walking_bp", "mean_unfinished_mark_bp"):
            record[f"{prefix}_{field}"] = None
        if marked:
            x = [pair[policy]["marked_shortfall_bps"] for pair in marked]
            summary = empirical_cvar(x, .95, weights, labels)
            record[f"{prefix}_mean_marked_shortfall_bp"] = summary["empirical_mean"]
            record[f"{prefix}_cvar95_bp"] = summary["cvar"]
            record[f"{prefix}_tail_starts"] = summary["tail_observed_cases"]
            record[f"{prefix}_tail_dates"] = summary["tail_observed_dates"]
            for field in ("timing", "spread", "walking", "unfinished_mark"):
                record[f"{prefix}_mean_{field}_bp"] = float(np.dot(
                    weights, [pair[policy][f"{field}_bps"] for pair in marked]
                ))
    for field in ("completed", "mean_marked_shortfall_bp", "cvar95_bp"):
        a, b = record["fastest_" + field], record["challenger_" + field]
        record["paired_delta_" + field] = b-a if b is not None else None
    record["paired_delta_mean_executed_joint_completion_bp"] = None
    if joint:
        joint_weights = date_balanced_weights([pair[CONTROL]["day"] for pair in joint])
        difference = [pair[CHALLENGER]["executed_shortfall_bps"] - pair[CONTROL]["executed_shortfall_bps"]
                      for pair in joint]
        record["paired_delta_mean_executed_joint_completion_bp"] = float(np.dot(joint_weights, difference))
    record["starts_with_active_model"] = sum(pair[CHALLENGER]["before_switch_active_model_decisions"] > 0 for pair in group)
    record["starts_with_fastest_after_switch"] = sum(pair[CHALLENGER]["after_switch_fastest_decisions"] > 0 for pair in group)
    record["different_completion_flags"] = sum(pair[CONTROL]["completed"] != pair[CHALLENGER]["completed"] for pair in group)
    for field in ("before_switch_active_model_decisions", "before_switch_fallback_decisions",
                  "after_switch_fastest_decisions"):
        record[field] = sum(pair[CHALLENGER][field] for pair in group)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    cohorts = read_pairs(args.pairs)
    records = [dict(sample=label, **metrics(cohorts[label]))
               for label in ("all","triggered","steep",*sorted(set(cohorts)-{"all","triggered","steep"}))]
    with (ROOT / "paired_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(records, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

