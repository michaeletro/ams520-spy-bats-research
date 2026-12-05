"""Independently compute selected quote-kernel costs and check all cohort gates."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from math import fsum, isclose
from pathlib import Path
import random

from replay_empirical import ROOT, PRESSURE, BASE, TIERS, digest, read_csv

COST_KEYS = (
    "original_executed_bp", "original_marked_bp", "added_pressure_bp",
    "scenario_executed_bp", "scenario_marked_bp",
    "max_affordable_kernel_multiplier",
)


def approx(a, b):
    return isclose(a, b, abs_tol=1e-8, rel_tol=1e-9)


def boolval(s):
    return s == "True"


def scalar_interpolated(knots, t):
    if t in knots:
        return knots[t]
    for lower, upper in zip(sorted(knots), sorted(knots)[1:]):
        if lower < t < upper:
            return knots[lower] + (t-lower)/(upper-lower)*(knots[upper]-knots[lower])
    return 0.


def direct_price_premium(tape, kernel):
    fills = tape["fills"]
    return fsum(
        cash / tape["arrival_notional"] * fsum(
            100 * prior_qty / prior_depth * scalar_interpolated(kernel, when - prior_when)
            for prior_when, prior_qty, prior_depth, _, _ in fills[:i]
        )
        for i, (when, _, _, cash, _) in enumerate(fills)
    )


def equal_date_mean(rows):
    by_day = defaultdict(list)
    for day, value in rows:
        by_day[day].append(value)
    return fsum(fsum(v) / len(v) for v in by_day.values()) / len(by_day)


def exact_cvar(rows):
    by_day = Counter(day for day, _ in rows)
    tail_left = Fraction(1, 20)
    weighted_sum = 0.
    for day, loss in sorted(rows, key=lambda row: row[1], reverse=True):
        mass = min(tail_left, Fraction(1, len(by_day) * by_day[day]))
        weighted_sum += float(mass) * loss
        tail_left -= mass
        if not tail_left:
            return 20 * weighted_sum
    raise ValueError("Weighted tail probability failed to sum")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("kernel", type=Path)
    args.add_argument("--replay", type=Path, default=ROOT / "replay")
    args = args.parse_args()
    files = dict(tiers={}, rows={})
    for tier in TIERS:
        with gzip.open(PRESSURE / f"fill-tapes-{tier}.jsonl.gz", "rt") as f:
            for row in map(json.loads, f):
                key = row["dollars"], row["deadline_seconds"]//60, row["program_id"], row["policy"]
                files["tiers"][key] = row
    per_day = defaultdict(dict)
    for r in read_csv(args.kernel):
        if r["pressure_bp_per_1pct_top3"] != "":
            per_day[r["scenario"], r["test_day"]][int(r["lag_seconds"])] = float(r["pressure_bp_per_1pct_top3"])
    reported = read_csv(args.replay / "empirical_replay_cases.csv")
    cases = {}
    for r in reported:
        ident = int(r["dollars"]), int(r["deadline_minutes"]), r["program_id"], r["policy"]
        prefix = r["scenario"], r["day"]
        raw = files["tiers"][ident]
        available = prefix in per_day
        assert r["day"] == raw["day"]
        assert boolval(r["pressure_fit_available"]) == available
        assert boolval(r["original_full_completion"]) == raw["completed"]
        assert approx(float(r["original_executed_bp"]), raw["executed_bp"])
        assert (r["original_marked_bp"] == "") == (raw["marked_loss_bp"] is None)
        if raw["marked_loss_bp"] is not None:
            assert approx(float(r["original_marked_bp"]), raw["marked_loss_bp"])
        entry = {"raw": raw, "eligible": available}
        if not available:
            assert not any(r[k] for k in COST_KEYS[2:])
            assert r["remains_affordable_at_scale_1"] == ""
        else:
            added = float(r["added_pressure_bp"])
            allowed = raw["spend"] + added*raw["arrival_notional"]/10000 <= raw["capital_limit"]
            assert boolval(r["remains_affordable_at_scale_1"]) == allowed
            assert bool(r["scenario_executed_bp"]) == allowed
            assert bool(r["scenario_marked_bp"]) == (allowed and raw["marked_loss_bp"] is not None)
            if r["scenario_executed_bp"]:
                assert approx(float(r["scenario_executed_bp"]), raw["executed_bp"] + added)
            if r["scenario_marked_bp"]:
                assert approx(float(r["scenario_marked_bp"]), raw["marked_loss_bp"] + added)
            entry.update(added=added, allowed=allowed)
        cases[(r["scenario"], *ident)] = entry
    tested = 0
    for tier in TIERS:
        for name in sorted({k[0] for k in per_day}):
            candidates = [(key, value) for key, value in cases.items()
                          if key[:2] == (name, tier) and value["eligible"] and len(value["raw"]["fills"]) > 1]
            for key, entry in random.Random(tier).sample(candidates, min(len(candidates), 20)):
                raw = entry["raw"]
                reference = direct_price_premium(raw, per_day[name, raw["day"]])
                assert approx(entry["added"], reference), key
                tested += 1
    marks = json.loads((BASE / "dollar_terminal_marks.json").read_text())
    common = {pid for pid, vals in marks.items() if all(v is not None for v in vals.values())}
    count = 0
    for r in read_csv(args.replay / "empirical_replay_pairs.csv"):
        name, tier, horizon = r["scenario"], int(r["dollars"]), int(r["deadline_minutes"])
        ids = list(marks) if r["cohort"] == "matched_completed" else sorted(common)
        values = []
        for pid in ids:
            a = cases[name, tier, horizon, pid, r["policy"]]
            b = cases[name, tier, horizon, pid, r["reference"]]
            if not a["eligible"] or not b["eligible"]:
                continue
            if r["cohort"] == "matched_completed" and not (a["raw"]["completed"] and b["raw"]["completed"]):
                continue
            value = lambda e: e["raw"]["executed_bp"]
            if r["cohort"] != "matched_completed":
                mark_t = "1800" if r["cohort"] == "common_30_minute" else str(horizon * 60)
                mid = marks[pid][mark_t]
                value = lambda e: (e["raw"]["executed_bp"]
                                    + (1 - e["raw"]["completion_fraction"]) * 10_000
                                    * (mid / e["raw"]["arrival_midpoint"] - 1))
            values.append((a["raw"]["day"], value(a), value(b), a["added"], b["added"], a["allowed"] and b["allowed"]))
        assert len(values) == int(r["covered_pair_count"])
        assert sum(v[-1] for v in values) == int(r["affordable_pairs_at_scale_1"])
        if not values:
            continue
        assert approx(float(r["identical_cohort_baseline_mean_delta_bp"]),
                      equal_date_mean([(day, a-b) for day,a,b,_,_,_ in values]))
        if all(v[-1] for v in values):
            assert approx(float(r["scale_1_mean_delta_bp"]),
                          equal_date_mean([(day, a+x-b-y) for day,a,b,x,y,_ in values]))
            if r["cohort"] != "matched_completed":
                cvar_a = exact_cvar([(day, a+x) for day,a,_,x,_,_ in values])
                cvar_b = exact_cvar([(day, b+y) for day,_,b,_,y,_ in values])
                assert approx(float(r["scale_1_cvar95_delta_bp"]), cvar_a-cvar_b)
        count += 1
    checks = dict(status="passed", paths=len(cases), direct_pairwise_sum_checks=tested,
                  assembled_paired_risk_or_completion_rows=count, kernel_sha256=digest(args.kernel),
                  case_csv_sha256=digest(args.replay / "empirical_replay_cases.csv"),
                  paired_csv_sha256=digest(args.replay / "empirical_replay_pairs.csv"))
    (args.replay / "empirical_replay_independent_validation.json").write_text(json.dumps(checks, indent=2)+"\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
