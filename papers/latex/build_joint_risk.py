"""Aggregate frozen Q200 pacing and risk replay tables without rerunning policies."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


Q = 200
DEADLINES = (300, 600, 900, 1800)
GUARDED = "segment_resume_same_run_epoch"
MODES = ("strict_stop", GUARDED)
TRACK = "discrete_snapshot"
COHORT = "cross_all_four_deadlines_common_terminal_mark"
POLICIES = (
    "fastest_feasible", "twap", "current_book_persistence",
    "power_no_slopes", "power_slopes", "power_slope_changes",
    "flex_no_slopes", "flex_slopes", "flex_slope_changes",
)
LEARNED = frozenset(POLICIES[3:])
READ_FILES = ("all_started_cases.csv.gz", "cross_deadline_coverage.csv.gz", "cvar.csv.gz")


def verify_inputs(source):
    original = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if original["quantity"] != Q or original["status"] != "completed_minute_fastest_reference_inference":
        raise ValueError("Expected the saved Q200 minute-deadline inference archive")
    for name in READ_FILES:
        p = source / name
        expected = original["artifacts"][name]
        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected["sha256"] or p.stat().st_size != expected["bytes"]:
            raise ValueError(f"Hash or size mismatch for {name}")
    return {name: original["artifacts"][name] for name in READ_FILES}


def read(source, name):
    with gzip.open(source / name, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def in_scope(row):
    return (row["operational_mode"] in MODES
            and row["track"] == TRACK
            and float(row["target_quantity"]) == Q
            and float(row["risk_bps"]) == float(row["fee_per_child"]) == 0)


def boolean(raw):
    if raw not in {"True", "False"}:
        raise ValueError(f"Unrecognized evidence flag {raw!r}")
    return raw == "True"


def record(rows):
    keyed = {}
    for row in rows:
        key = row["case_id"]
        if key in keyed:
            raise ValueError("Repeated case ID in one policy and deadline")
        keyed[key] = row
    return keyed


def date_weights(rows):
    counts = Counter(row["day"] for row in rows)
    return [1 / (len(counts) * counts[row["day"]]) for row in rows]


def equal_date(values, weights):
    return math.fsum(a * w for a, w in zip(values, weights))


def weighted_tail(values, dates, weights, probability=0.95):
    # Exact treatment of tied cutoff mass from the preserved inference routine.
    ordered = sorted(zip(values, weights))
    cumulative = 0.0
    cutoff = ordered[-1][0]
    for value, weight in ordered:
        cumulative += weight
        if cumulative + 1e-14 >= probability:
            cutoff = value
            break
    mass = 1.0 - probability
    remaining = mass - math.fsum(w for x, w in zip(values, weights) if x > cutoff)
    at_cutoff = math.fsum(w for x, w in zip(values, weights) if x == cutoff)
    if remaining < -1e-10 or remaining > at_cutoff + 1e-10 or at_cutoff == 0:
        raise ValueError("Invalid upper-tail mass")
    cutoff_fraction = max(0.0, remaining) / at_cutoff
    allocation = [
        w if x > cutoff else w * cutoff_fraction if x == cutoff else 0.0
        for x, w in zip(values, weights)
    ]
    if not math.isclose(math.fsum(allocation), mass, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("Upper-tail mass did not reconcile")
    return {
        "mean_bp": equal_date(values, weights), "var95_bp": cutoff,
        "cvar95_bp": math.fsum(x * w for x, w in zip(values, allocation)) / mass,
        "tail_cases": sum(w > 0 for w in allocation),
        "tail_dates": len({day for day, w in zip(dates, allocation) if w > 0}),
    }


def check_close(a, b, label):
    if not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Saved {label} does not reconcile: {a} against {b}")


def risk_summary(rows, deadlines_30):
    weights = date_weights(rows)
    dates = [row["day"] for row in rows]
    execution = [float(row["executed_shortfall_bps"]) for row in rows]
    terminal = [
        1e4 * float(row["remaining_quantity"]) * (
            deadlines_30[row["case_id"]] / float(row["arrival_midpoint"]) - 1
        ) / Q
        for row in rows
    ]
    fixed_values = [x + m for x, m in zip(execution, terminal)]
    own_values = [float(row["marked_shortfall_bps"]) for row in rows]
    return {
        "common_case_count": len(rows),
        "common_date_count": len(set(dates)),
        "common_mean_executed_bp": equal_date(execution, weights),
        "common_mean_timing_bp": equal_date([float(r["timing_bps"]) for r in rows], weights),
        "common_mean_spread_bp": equal_date([float(r["spread_bps"]) for r in rows], weights),
        "common_mean_walking_bp": equal_date([float(r["walking_bps"]) for r in rows], weights),
        "common_mean_own_residual_mark_bp": equal_date([float(r["unfinished_mark_bps"]) for r in rows], weights),
        "common_mean_fixed30_residual_mark_bp": equal_date(terminal, weights),
        **{"own_" + k: v for k, v in weighted_tail(own_values, dates, weights).items()},
        **{"fixed30_" + k: v for k, v in weighted_tail(fixed_values, dates, weights).items()},
    }


def pacing_summary(rows, deadline, policy):
    weights = date_weights(rows)
    completion = [boolean(row["completed"]) for row in rows]
    fill = [float(row["completion_fraction"]) for row in rows]
    wait = [float(row["target_wait_area_seconds"]) for row in rows]
    exposure = [float(row["remaining_squared_seconds"]) for row in rows]
    held = [float(row["held_exposure_seconds"]) for row in rows]
    if any(not math.isclose(x + y, deadline, rel_tol=1e-10, abs_tol=1e-9) for x, y in zip(wait, held)):
        raise ValueError("Normalized remaining and held areas must total the planned deadline")
    decisions = [int(row["total_decisions"]) for row in rows]
    active = [int(row["model_active_decisions"]) for row in rows]
    fallback = [int(row["fallback_decisions"]) for row in rows]
    eligible = [int(row["model_eligible_decisions"]) for row in rows]
    learned = policy in LEARNED
    policy_dp = policy not in {"fastest_feasible", "twap"}
    raw_wait = fmean(wait)
    date_wait = equal_date(wait, weights)
    return {
        "start_count": len(rows), "start_date_count": len({r["day"] for r in rows}),
        "completed_count": sum(completion), "raw_completion_rate": fmean(completion),
        "equal_date_completion_rate": equal_date(completion, weights),
        "raw_mean_executed_fraction": fmean(fill), "equal_date_mean_executed_fraction": equal_date(fill, weights),
        "raw_mean_residual_qty": Q * (1 - fmean(fill)),
        "equal_date_mean_residual_qty": Q * (1 - equal_date(fill, weights)),
        "raw_mean_wait_area_seconds": raw_wait, "equal_date_mean_wait_area_seconds": date_wait,
        "raw_mean_remaining_squared_seconds": fmean(exposure),
        "equal_date_mean_remaining_squared_seconds": equal_date(exposure, weights),
        "raw_mean_held_area_seconds": fmean(held), "equal_date_mean_held_area_seconds": equal_date(held, weights),
        "raw_achieved_qty_per_deadline_minute": Q * fmean(fill) * 60 / deadline,
        "equal_date_achieved_qty_per_deadline_minute": Q * equal_date(fill, weights) * 60 / deadline,
        "raw_wait_equiv_linear_qty_per_minute": Q * 60 / (2 * raw_wait) if raw_wait > 0 else "",
        "equal_date_wait_equiv_linear_qty_per_minute": Q * 60 / (2 * date_wait) if date_wait > 0 else "",
        "raw_mean_executed_bp": fmean(float(row["executed_shortfall_bps"]) for row in rows),
        "raw_mean_timing_bp": fmean(float(row["timing_bps"]) for row in rows),
        "raw_mean_spread_bp": fmean(float(row["spread_bps"]) for row in rows),
        "raw_mean_walking_bp": fmean(float(row["walking_bps"]) for row in rows),
        "count_all_decisions": sum(decisions),
        "count_dp_eligible_decisions": sum(eligible) if learned else "",
        "count_model_active_decisions": sum(active) if learned else "",
        "model_active_share_all_decisions": sum(active) / sum(decisions) if learned and sum(decisions) else "",
        "started_with_any_model_active": sum(v > 0 for v in active) if learned else "",
        "started_with_any_model_active_share": fmean(v > 0 for v in active) if learned else "",
        "count_fallback_decisions": sum(fallback) if policy_dp else "",
        "fallback_share_all_decisions": sum(fallback) / sum(decisions) if policy_dp and sum(decisions) else "",
        "started_with_any_fallback": sum(v > 0 for v in fallback) if policy_dp else "",
    }


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Verified Q200 inference archive")
    parser.add_argument("--output", default=Path(__file__).resolve().parent / "data", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        raise ValueError("Outputs must remain separate from the frozen inference archive")
    sources = verify_inputs(args.source)
    rows = [r for r in read(args.source, READ_FILES[0]) if in_scope(r)]
    groups = defaultdict(list)
    guarded = defaultdict(list)
    for row in rows:
        mode = row["operational_mode"]
        horizon = int(row["deadline_seconds"])
        groups[mode, horizon, row["policy"]].append(row)
        if mode == GUARDED:
            guarded[row["case_id"]].append(row)
    expected = {(mode, h, pol) for mode in MODES for h in DEADLINES for pol in POLICIES}
    if set(groups) != expected or any(len(record(rows)) != 53 or len({r["day"] for r in rows}) != 8 for rows in groups.values()):
        raise ValueError("The 53-start / 8-date mirror was not found for every arm")
    if any(set(record(group)) != set(guarded) for group in groups.values()):
        raise ValueError("All policies, modes and deadlines must share all-start case identities")

    full_keys = {(str(h), p) for h in DEADLINES for p in POLICIES}
    implied = {key for key, values in guarded.items()
               if len(values) == len(full_keys) and {(r["deadline_seconds"], r["policy"]) for r in values} == full_keys
               and all(boolean(r["qualified_terminal_quote_available"]) for r in values)}
    marked = {r["case_id"] for r in read(args.source, READ_FILES[1])
              if in_scope(r) and r["operational_mode"] == GUARDED and r["cohort"] == COHORT
              and boolean(r["included_in_common_cohort"])}
    if len(marked) != 39 or marked != implied:
        raise ValueError("Exact common-mark cohort did not reconcile")
    fixed_prices = {}
    for case_id in marked:
        final = [r for r in guarded[case_id] if r["deadline_seconds"] == "1800"]
        fields = ("terminal_mark_grid_id", "terminal_mark_session_id", "terminal_mark_us",
                  "terminal_mark_ns", "terminal_midpoint", "arrival_midpoint")
        if any(len({r[n] for r in final}) != 1 or not final[0][n] for n in fields):
            raise ValueError("Policies disagree on the common final valuation mark")
        fixed_prices[case_id] = float(final[0]["terminal_midpoint"])
    original = {
        (int(r["deadline_seconds"]), r["policy"]): r for r in read(args.source, READ_FILES[2])
        if in_scope(r) and r["operational_mode"] == GUARDED and r["cohort"] == COHORT
        and r["weighting"] == "equal_date" and r["metric"] == "marked_shortfall_bps"
        and float(r["alpha"]) == 0.95
    }
    case_tables, risk_tables = [], []
    for deadline in DEADLINES:
        for policy in POLICIES:
            common_rows = [r for r in groups[GUARDED, deadline, policy] if r["case_id"] in marked]
            if len({r["day"] for r in common_rows}) != 6:
                raise ValueError("Unexpected common-mark date count")
            head = {"target_quantity": Q, "track": TRACK, "deadline_seconds": deadline,
                    "target_implied_qty_per_minute": Q * 60 / deadline, "policy": policy}
            risk = risk_summary(common_rows, fixed_prices)
            old = original[deadline, policy]
            for saved, now in {"empirical_mean": "mean_bp", "var": "var95_bp", "cvar": "cvar95_bp",
                               "tail_observed_cases": "tail_cases", "tail_observed_dates": "tail_dates"}.items():
                check_close(old[saved], risk["own_" + now], f"{saved}, {deadline}, {policy}")
                if deadline == 1800:
                    check_close(risk["own_" + now], risk["fixed30_" + now], f"fixed-30 at 30, {policy}")
            risk_tables.append({**head, "operational_mode": GUARDED, **risk})
            for mode in MODES:
                stats = pacing_summary(groups[mode, deadline, policy], deadline, policy)
                case_tables.append({**head, "operational_mode": mode, **stats})
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "joint_risk_common_mark.csv", risk_tables)
    write(args.output / "joint_pacing_all_starts.csv", case_tables)
    report = {
        "source_artifacts": sources,
        "data_scope": "Q200, four deadlines, zero price drift/fees/penalty, discrete snapshot input; no trades or models rerun",
        "source_reference": "minute-deadline-purchasing-20261115/inference/Q200",
        "common_mark_inputs": "39 starts, 6 dates with all 36 guarded policy/deadline terminal quotes",
        "all_started_inputs": "53 starts on 8 dates for each guarded/strict comparison",
        "fixed_valuation": "preserve original cutoff/fills, add 10000 R_T (m_1800 / m_0 - 1) / Q",
        "expense_units": "arrival-normalized basis points, positive is more expensive",
        "tail": "weighted empirical upper 5 percent expected shortfall; equal date, equal case within date, fractional cutoff ties",
        "deadline_implied_pace": "60 Q / T units per minute, target schedule not achieved fills",
        "achieved_pace": "60 E[executed quantity] / T units per minute over the full original cutoff, including incomplete cases",
        "wait_equivalent_pace": "60 Q / (2 E[normalized wait area seconds]), same mean wait as a fully completed linear schedule; not the actual fill rate",
        "activity_share": "total count over all started-case decisions; model-active only learned policies; fallback count when persistence or learned optimizers fall back to pacing",
        "reconciliation": "36 original deadline-mark mean, VaR, CVaR and tail supports match frozen equal-date inputs",
    }
    (args.output / "joint_risk_provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(risk_tables)} joint risk and {len(case_tables)} all-started aggregate rows")


if __name__ == "__main__":
    main()
