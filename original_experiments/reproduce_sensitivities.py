"""Reproduce two execution sensitivities from separately authorized sealed archives."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from math import fsum, isclose
from pathlib import Path


MODE = "segment_resume_same_run_epoch"
TRACK = "discrete_snapshot"
MINUTE_COHORT = "cross_all_four_deadlines_common_terminal_mark"
SECOND_COHORT = "common_observed_deadline_mark"
MINUTE_FEES = tuple(map(Decimal, ("0", "0.01", "0.05", "0.35", "1")))
SECOND_SCENARIOS = {(float(risk), float(fee)) for risk in (0, .1, 1) for fee in (0, .01)}
FILLS_NAME = "D1800/segment_resume_same_run_epoch/discrete_snapshot/risk0_fee0/fills.csv.gz"
COMPONENTS = ("timing_bps", "spread_bps", "walking_bps", "adverse_bps", "fees_bps", "unfinished_mark_bps")


def checked_table(folder, name):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    member = manifest["artifacts"][name]
    path = folder / name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (digest, path.stat().st_size) != (member["sha256"], member["bytes"]):
        raise ValueError(f"Archived member failed verification: {name}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def date_weighted_values(values):
    date_counts = Counter(day for day, _ in values)
    return [(value, 1 / (len(date_counts) * date_counts[day])) for day, value in values]


def date_weighted_mean(values):
    return fsum(value * weight for value, weight in date_weighted_values(values))


def equally_weighted_by_date(values, alpha=.95):
    """Split cutoff weight as needed to average exactly the upper tail mass."""
    weighted = sorted(date_weighted_values(values), reverse=True)
    remaining = 1 - alpha
    tail = []
    for loss, weight in weighted:
        used = min(weight, remaining)
        tail.append(loss * used)
        remaining -= used
        if remaining <= 1e-14:
            break
    if remaining > 1e-14:
        raise ValueError("Incomplete 95% tail")
    return fsum(loss * weight for loss, weight in weighted), fsum(tail) / (1 - alpha)


def policy_tail_components(rows, alpha=.95):
    """Use the same fractional loss-selected weight on every component."""
    date_counts = Counter(r["day"] for r in rows)
    groups = defaultdict(list)
    for row in rows:
        value = float(row["marked_shortfall_bps"])
        require_equal(fsum(float(row[key]) for key in COMPONENTS), value)
        groups[value].append((row, 1 / (len(date_counts) * date_counts[row["day"]])))
    remaining = 1 - alpha
    selected = []
    for loss in sorted(groups, reverse=True):
        group = groups[loss]
        available = fsum(weight for _, weight in group)
        take = min(1, remaining / available)
        selected.extend((r, weight * take) for r, weight in group)
        remaining -= available * take
        if remaining <= 1e-14:
            break
    if remaining > 1e-14:
        raise ValueError("Incomplete component attribution tail")
    return (
        {key: fsum(float(row[key]) * weight for row, weight in selected) / (1 - alpha)
         for key in COMPONENTS},
        len(selected),
        len({row["day"] for row, _ in selected}),
    )


def require_equal(value, expected):
    if not isclose(float(value), float(expected), rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Mismatch: {value} versus {expected}")


def complete(row):
    return Decimal(row["remaining_quantity_exact"]) == 0


def saved_risk_index(rows, cohort):
    return {
        (row["track"], row["policy"], float(row["risk_bps"]), float(row["fee_per_child"])): row
        for row in rows
        if row["cohort"] == cohort and row["weighting"] == "equal_date" and float(row["alpha"]) == .95
    }


def short_replay(root):
    base = root / "inference_v2/Q200"
    risk = saved_risk_index(
        (r for r in checked_table(base, "cvar.csv.gz") if int(r["deadline_seconds"]) == 60),
        SECOND_COHORT,
    )
    grid = defaultdict(list)
    for row in checked_table(base, "all_started_cases.csv.gz"):
        if int(row["deadline_seconds"]) != 60:
            continue
        scenario = (float(row["risk_bps"]), float(row["fee_per_child"]))
        grid[(row["track"], *scenario, row["policy"])].append(row)
    assert {key[1:3] for key in grid} == SECOND_SCENARIOS
    assert len(grid) == 108
    same_starts = {}
    same_marks = {}
    mark_identity = {}
    results = []
    for (track, penalty, fee, policy), rows in sorted(grid.items()):
        ids = {row["case_id"] for row in rows}
        marks = [row for row in rows if row["qualified_terminal_quote_available"] == "True"]
        ids_marked = {row["case_id"] for row in marks}
        identities = {
            row["case_id"]: (row["day"], row["terminal_mark_grid_id"], row["terminal_mark_ns"],
                             row["terminal_midpoint"], row["arrival_midpoint"]) for row in marks
        }
        assert len(rows) == len(ids) == 682 and len(ids_marked) == 590
        assert ids == same_starts.setdefault(track, ids)
        assert ids_marked == same_marks.setdefault(track, ids_marked)
        assert identities == mark_identity.setdefault(track, identities)
        metric = equally_weighted_by_date([(r["day"], float(r["marked_shortfall_bps"])) for r in marks])
        expected = risk[(track, policy, penalty, fee)]
        require_equal(metric[0], expected["empirical_mean"])
        require_equal(metric[1], expected["cvar"])
        assert len({r["day"] for r in marks}) == int(expected["source_dates"]) == 8
        results.append(dict(
            deadline_seconds=60, target_units=200, track=track, policy=policy, inventory_penalty=penalty,
            fee_per_child_research_cash=fee, replay_starts=len(ids), completed=sum(map(complete, rows)),
            marked_starts=len(marks), source_dates=8,
            date_weighted_squared_remaining_seconds=date_weighted_mean([
                (r["day"], float(r["remaining_squared_seconds"])) for r in rows
            ]),
            date_weighted_marked_mean_bp=metric[0], date_weighted_marked_cvar95_bp=metric[1],
        ))
    return results


def minute_fee_stress(root):
    base = root / "inference/Q200"
    simulation = root / "simulations/Q200"
    coverage = {
        r["case_id"]: r["program_id"] for r in checked_table(base, "cross_deadline_coverage.csv.gz")
        if r["operational_mode"] == MODE and r["track"] == TRACK and r["cohort"] == MINUTE_COHORT
        and r["included_in_common_cohort"] == "True"
    }
    marks = set(coverage)
    marked_programs = set(coverage.values())
    assert len(marks) == len(marked_programs) == 39
    all_rows = [
        r for r in checked_table(base, "all_started_cases.csv.gz")
        if r["operational_mode"] == MODE and r["track"] == TRACK and int(r["deadline_seconds"]) == 1800
    ]
    counts = Counter()
    cash_paid = defaultdict(list)
    positive_units = defaultdict(list)
    walking = Counter()
    multilevel = Counter()
    seen_fills = set()
    for row in checked_table(simulation, FILLS_NAME):
        key = (row["program_id"], row["policy"])
        fill_key = (*key, row["decision_grid_id"], row["fill_grid_id"])
        assert fill_key not in seen_fills and Decimal(row["filled_quantity_exact"]) > 0
        seen_fills.add(fill_key)
        counts[key] += 1
        cash_paid[key].append(float(row["research_notional"]) + float(row["research_fee"]))
        positive_units[key].append(float(row["filled_quantity_exact"]))
        walking[key] += Decimal(row["walking_notional"]) > 0
        multilevel[key] += len(json.loads(row["levels_used_json"])) > 1
    policy_runs = defaultdict(list)
    for row in all_rows:
        key = (row["program_id"], row["policy"])
        require_equal(row["research_cash_spent"], fsum(cash_paid[key]))
        require_equal(row["executed_quantity"], fsum(positive_units[key]))
        require_equal(float(row["research_cash_budget"]) - float(row["research_cash_spent"]), row["final_cash"])
        assert Decimal(row["research_fees"]) == Decimal(row["fee_per_child"]) == 0
        policy_runs[row["policy"]].append((row, counts[key]))

    baseline = saved_risk_index(
        (r for r in checked_table(base, "cvar.csv.gz")
         if r["operational_mode"] == MODE and int(r["deadline_seconds"]) == 1800),
        MINUTE_COHORT,
    )
    results = []
    diagnostics = []
    for policy, cases in sorted(policy_runs.items()):
        assert len(cases) == 53
        marked_cases = [(r, n) for r, n in cases if r["case_id"] in marks]
        assert {r["case_id"] for r, _ in marked_cases} == marks
        assert {r["program_id"] for r, _ in marked_cases} == marked_programs
        assert len({r["day"] for r, _ in marked_cases}) == 6
        marked_rows = [r for r, _ in marked_cases]
        tails, tail_cases, tail_dates = policy_tail_components(marked_rows)
        expected = baseline[(TRACK, policy, 0., 0.)]
        require_equal(fsum(tails.values()), expected["cvar"])
        assert tail_cases == int(expected["tail_observed_cases"])
        assert tail_dates == int(expected["tail_observed_dates"])
        diagnostics.append(dict(
            deadline_seconds=1800, target_units=200, track=TRACK, policy=policy,
            replay_starts=len(cases), marked_starts=len(marks), marked_source_dates=6,
            marked_positive_fills=sum(n for _, n in marked_cases),
            marked_walking_fills=sum(walking[(r["program_id"], policy)] for r in marked_rows),
            marked_multilevel_fills=sum(multilevel[(r["program_id"], policy)] for r in marked_rows),
            date_weighted_marked_squared_remaining_seconds=date_weighted_mean([
                (r["day"], float(r["remaining_squared_seconds"])) for r in marked_rows
            ]),
            **{"marked_mean_" + key: date_weighted_mean([(r["day"], float(r[key])) for r in marked_rows])
               for key in COMPONENTS},
            date_weighted_marked_mean_bp=float(expected["empirical_mean"]),
            tail_observed_cases=tail_cases, tail_observed_dates=tail_dates,
            **{"tail_" + key: value for key, value in tails.items()},
            date_weighted_marked_cvar95_bp=float(expected["cvar"]),
        ))
        for fee in MINUTE_FEES:
            overbudget = [(r, n) for r, n in cases if fee * n > Decimal(r["final_cash"])]
            overbudget_marked = [(r, n) for r, n in marked_cases if fee * n > Decimal(r["final_cash"])]
            added = [
                (r["day"], float(fee * n * 10000 / (Decimal(r["target_quantity_exact"]) * Decimal(r["arrival_midpoint"]))))
                for r, n in marked_cases
            ]
            losses = [(r["day"], float(r["marked_shortfall_bps"]) + cost) for (r, _), (_, cost) in zip(marked_cases, added)]
            mean, cvar = equally_weighted_by_date(losses)
            if fee == 0:
                expected = baseline[(TRACK, policy, 0., 0.)]
                require_equal(mean, expected["empirical_mean"])
                require_equal(cvar, expected["cvar"])
            mean_added = date_weighted_mean(added)
            results.append(dict(
                deadline_seconds=1800, target_units=200, track=TRACK, policy=policy,
                fee_per_child_research_cash=str(fee), replay_starts=len(cases),
                original_completed=sum(complete(row) for row, _ in cases),
                average_positive_fills=sum(n for _, n in cases) / len(cases), marked_starts=len(marks),
                all_started_dates=8, marked_source_dates=6, overbudget_starts=len(overbudget),
                overbudget_marked_starts=len(overbudget_marked),
                date_weighted_fee_overlay_mean_bp=mean_added, date_weighted_marked_mean_bp=mean,
                date_weighted_marked_cvar95_bp=cvar,
                interpretation="fixed_fill_cost_overlay_violates_original_budget" if overbudget else "fixed_fill_cost_overlay_affordable",
            ))
    assert len(results) == 45 and len(diagnostics) == 9
    return results, diagnostics


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--second-study", type=Path, required=True)
    parser.add_argument("--minute-study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    short = short_replay(args.second_study)
    minute, diagnostics = minute_fee_stress(args.minute_study)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "inventory_fee_replay_60s.csv", short)
    write(args.output / "fixed_fill_fee_sensitivity_30m.csv", minute)
    write(args.output / "execution_tail_attribution_30m.csv", diagnostics)
    print(f"Verified both frozen-risk baselines and wrote {len(short)} + {len(minute)} + {len(diagnostics)} aggregate rows.")


if __name__ == "__main__":
    main()
