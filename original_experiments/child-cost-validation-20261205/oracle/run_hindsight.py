"""Feasible ex-post SPY/BATS schedule search using the original minute replay engine."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, localcontext
from fractions import Fraction
import gzip
import hashlib
import inspect
from itertools import product
import json
from math import fsum, isclose, isfinite
from multiprocessing import get_context
from pathlib import Path
import os
import sys
from time import monotonic

D = Decimal
Q = D(200)
NS = 1_000_000_000
DEADLINES = (300, 600, 900, 1800)
MODES = ("strict_stop", "segment_resume_same_run_epoch")
TRACK = "discrete_snapshot"
TRACK_OPTIONS = ("strict_history", "discrete_snapshot")
HISTORICAL = "archived::"
NEW_CANDIDATE = "hindsight::"
MARK_COHORT = "cross_all_four_deadlines_common_terminal_mark"
KEEP_FIELDS = (
    "program_id", "day", "start_grid_id", "start_ns", "start_us", "target_quantity_exact",
    "remaining_quantity_exact", "executed_quantity", "research_cash_budget", "research_cash_spent",
    "terminal_mark_grid_id", "terminal_mark_ns", "terminal_midpoint", "arrival_midpoint",
    "marked_shortfall_bps", "executed_shortfall_bps", "walking_bps", "timing_bps", "spread_bps",
    "unfinished_mark_bps", "halted", "halt_reason", "qualified_terminal_quote_available",
    "initial_session_id", "last_capture_session_id", "terminal_mark_session_id",
)
PROVENANCE = {}
SOURCE = None
ARCHIVE = None
ENGINE = None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_rows(folder, name):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    expected = manifest["artifacts"][name]
    path = folder / name
    assert path.stat().st_size == expected["bytes"] and digest(path) == expected["sha256"], name
    PROVENANCE[str(path.relative_to(ARCHIVE))] = expected["sha256"]
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def instrument_replay(module):
    """Add a fourth controller branch without changing source/fill code paths."""
    implementation = inspect.getsource(module.simulate_minute_program.__wrapped__)
    signature_before = "partition='minute_operational_all_started',capture_route=None):"
    signature_after = "partition='minute_operational_all_started',capture_route=None,schedule=None,schedule_respects_milestone=False):"
    branch_before = "        if policy=='fastest_feasible':desired=cap;reason='fastest_feasible_same_caps'"
    branch_after = """        if schedule is not None:
            assert policy == 'fastest_feasible'
            desired = min(cap, schedule.get(row['grid_id'], Decimal(0)))
            if schedule_respects_milestone:
                desired = min(desired, B)
            reason = 'hindsight_schedule_replay'
        elif policy=='fastest_feasible':desired=cap;reason='fastest_feasible_same_caps'"""
    assert implementation.count(signature_before) == implementation.count(branch_before) == 1
    implementation = implementation.replace(signature_before, signature_after).replace(branch_before, branch_after)
    implementation = implementation.replace(
        "milestone_applies=policy not in ('fastest_feasible','twap')",
        "milestone_applies=schedule_respects_milestone or policy not in ('fastest_feasible','twap')",
    ).replace(
        "future_ladders_used_as_decision_inputs=False",
        "future_ladders_used_as_decision_inputs=schedule is not None",
    )
    namespace = vars(module).copy()
    exec(compile(implementation, "<original minute engine with hindsight schedule branch>", "exec"), namespace)
    return namespace["simulate_minute_program"]


def strict_edge(now, nxt):
    return (
        str(now["session_id"]) == str(nxt["session_id"])
        and str(now["generation"]) == str(nxt["generation"])
        and str(now["epoch"]) == str(nxt["epoch"])
        and str(now["episode_id"]) == str(nxt["episode_id"])
        and int(nxt["decision_ns"]) - int(now["decision_ns"]) == NS
        and SOURCE._true(nxt.get("source_continuous_from_previous_row"))
        and nxt.get("source_previous_grid_id") == now["grid_id"]
    )


def standalone_average(ladder, size):
    left = size
    cost = D(0)
    for price, available in ladder:
        take = min(left, available)
        left -= take
        cost += take * price
        if left == 0:
            return cost / size
    raise ValueError("Displayed depth insufficient even before ledger depletion")


def candidate_schedules(program, deadline, mode):
    """Rank legal next-second projected sweeps, before simulated depletion."""
    scan = SOURCE.minute_source_opportunities(program, deadline, mode)
    rows = list(scan["eligible_current_rows"])
    if scan["actual_terminal_row"] is not None:
        rows.append(scan["actual_terminal_row"])
    limits = SOURCE.MinuteDeadlineConfig(200., deadline, mode).acquisition_config()
    max_child = D(str(limits.max_child_quantity))
    fraction = D(str(limits.max_depth_fraction))
    price_rows = [(row, SOURCE.parse_ask_ladder(row["ask_ladder_json"])) for row in rows]
    volume_rows = [(row, ladder, sum((v for _, v in ladder), D(0))) for row, ladder in price_rows]
    edges = []
    start = int(program["rows"][0]["decision_ns"])
    for (row, _, depth), (nxt, next_ladder, next_depth) in zip(volume_rows, volume_rows[1:]):
        if not strict_edge(row, nxt):
            continue
        cap = min(max_child, fraction * depth, fraction * next_depth)
        if cap <= 0:
            continue
        index = (int(row["decision_ns"]) - start) // NS
        # A cheap first clip and a cheap full child can rank slots differently.
        edges.append((index, row["grid_id"], cap, standalone_average(next_ladder, cap),
                      standalone_average(next_ladder, min(cap, D(5)))))
    schedules = {}
    for column, mult in product((3, 4), (1, 2, 4)):
        ordered = sorted(edges, key=lambda x: (x[column], x[0]))
        selected = {}
        budget = Q * mult
        for _, grid, cap, _, _ in ordered:
            selected[grid] = cap
            budget -= cap
            if budget <= 0:
                break
        schedules[f"rank_{'full' if column == 3 else 'first5'}_global_{mult}x"] = (selected, False)
    for cuts, mult in ((2, 2), (4, 2), (4, 4), (8, 4)):
        selected = {}
        for j in range(cuts):
            start_s, end_s = deadline * j / cuts, deadline * (j + 1) / cuts
            ordered = sorted((x for x in edges if start_s <= x[0] < end_s), key=lambda x: (x[3], x[0]))
            budget = Q * mult / cuts
            for _, grid, cap, _, _ in ordered:
                selected[grid] = cap
                budget -= cap
                if budget <= 0:
                    break
        schedules[f"rank_full_{cuts}buckets_{mult}x"] = (selected, False)
    schedules["rank_full_global_4x_controller_milestone"] = (
        schedules["rank_full_global_4x"][0], True
    )
    schedules["rank_full_8buckets_4x_controller_milestone"] = (
        schedules["rank_full_8buckets_4x"][0], True
    )
    # This broad-price mask includes every eligible edge. Its only additional
    # constraint compared with fastest feasible is the bounded milestone.
    schedules["all_qualified_edges_controller_milestone"] = (
        {grid: cap for _, grid, cap, _, _ in edges}, True
    )
    return schedules, len(edges)


def comparable(row):
    return {k: row[k] for k in KEEP_FIELDS}


def is_true(value):
    return str(value) == "True"


def validate_same_path(given, saved):
    for field in ("day", "start_grid_id", "start_ns", "start_us", "initial_session_id",
                  "last_capture_session_id", "terminal_mark_grid_id", "terminal_mark_ns",
                  "terminal_mark_session_id", "halt_reason"):
        assert str(given[field]) == str(saved[field]), field
    for field in ("terminal_midpoint", "arrival_midpoint", "research_cash_budget"):
        a, b = float(given[field] or "nan"), float(saved[field] or "nan")
        assert (not isfinite(a) and not isfinite(b)) or isclose(a, b, abs_tol=1e-10), field
    assert is_true(given["qualified_terminal_quote_available"]) == is_true(saved["qualified_terminal_quote_available"])


def test_saved_fastest(programs, archived):
    """Check untouched and instrumented fastest match row-for-row and archive."""
    for mode in MODES:
        for deadline in DEADLINES:
            for program in (programs[0], programs[len(programs) // 2], programs[-1]):
                label = str(program["metadata"]["program_id"])
                config = SOURCE.MinuteDeadlineConfig(200., deadline, mode)
                kw = dict(track=TRACK, program_id=label, capture_route=program.get("capture_route"))
                original = SOURCE.simulate_minute_program(program["rows"], "fastest_feasible", config, **kw)
                modified = ENGINE(program["rows"], "fastest_feasible", config, **kw)
                for key, rows in original.items():
                    assert rows == modified[key] or json.dumps(rows, sort_keys=True) == json.dumps(
                        modified[key], sort_keys=True
                    ), key
                observed = original["outcome"]
                saved = archived[(mode, deadline, label)]["fastest_feasible"]
                validate_same_path(observed, saved)
                for k in ("remaining_quantity_exact", "target_quantity_exact"):
                    assert D(observed[k]) == D(saved[k]), k
                for k in ("research_cash_spent", "executed_shortfall_bps"):
                    assert isclose(float(observed[k]), float(saved[k]), rel_tol=0, abs_tol=1e-9), k


PROGRAMS = []


def run_case(task):
    index, deadline, mode = task
    program = PROGRAMS[index]
    label = str(program["metadata"]["program_id"])
    with localcontext() as ctx:
        ctx.prec = 100
        candidates, edges = candidate_schedules(program, deadline, mode)
    config = SOURCE.MinuteDeadlineConfig(200., deadline, mode)
    out = []
    cache = {}
    for key, (requests, milestone) in candidates.items():
        ident = (tuple(sorted(requests.items())), milestone)
        if ident not in cache:
            result = ENGINE(program["rows"], "fastest_feasible", config, track=TRACK, program_id=label,
                            capture_route=program.get("capture_route"), schedule=requests,
                            schedule_respects_milestone=milestone)
            case = result["outcome"]
            assert float(case["research_cash_spent"]) <= float(case["research_cash_budget"])
            assert sum((Fraction(f["filled_quantity_exact"]) for f in result["fills"]), Fraction(0)) + Fraction(
                case["remaining_quantity_exact"]
            ) == Q
            assert all(int(f["fill_ns"]) - int(f["decision_ns"]) == NS for f in result["fills"])
            cache[ident] = comparable(case)
        out.append(dict(cache[ident], candidate=key, respect_controller_milestone=milestone,
                        operational_mode=mode, deadline_seconds=deadline, eligible_next_edges=edges))
    return out


def equal_date_stats(items):
    counts = Counter(r["day"] for r, _ in items)
    weighted = sorted(
        ((float(value), 1 / (len(counts) * counts[row["day"]])) for row, value in items), reverse=True
    )
    weight_left = .05
    terms = []
    for value, weight in weighted:
        portion = min(weight_left, weight)
        terms.append(value * portion)
        weight_left -= portion
        if weight_left <= 1e-15:
            break
    assert weight_left < 1e-12
    return fsum(v * w for v, w in weighted), fsum(terms) / .05


def outcome_mark(row):
    return float(row["marked_shortfall_bps"] or "nan")


def select(rows, goal):
    """No future fill inference; choose only whole, already evaluated schedules."""
    if goal == "minimum_marked_cost":
        return min(rows, key=lambda r: (outcome_mark(r), D(r["remaining_quantity_exact"]), r["candidate"]))
    # If completion is infeasible within the menu, prioritize acquiring more.
    return min(rows, key=lambda r: (
        D(r["remaining_quantity_exact"]),
        outcome_mark(r) if isfinite(outcome_mark(r)) else float(r["executed_shortfall_bps"]),
        r["candidate"],
    ))


def writer(path, rows):
    assert rows
    if path.suffix == ".gz":
        handle = gzip.open(path, "wt", encoding="utf-8", newline="")
    else:
        handle = path.open("w", encoding="utf-8", newline="")
    with handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_historical():
    outcomes = defaultdict(dict)
    for row in verified_rows(
        ARCHIVE / "inference/Q200", "all_started_cases.csv.gz"
    ):
        if row["track"] != TRACK:
            continue
        assert row["risk_bps"] == row["fee_per_child"] == "0.0"
        key = (row["operational_mode"], int(row["deadline_seconds"]), row["program_id"])
        assert row["policy"] not in outcomes[key]
        outcomes[key][row["policy"]] = row
    assert len(outcomes) == 53 * 4 * 2 and {len(x) for x in outcomes.values()} == {9}
    marks = defaultdict(dict)
    for row in verified_rows(ARCHIVE / "inference/Q200", "cross_deadline_coverage.csv.gz"):
        if row["track"] == TRACK and row["cohort"] == MARK_COHORT:
            marks[row["operational_mode"]][row["program_id"]] = row["included_in_common_cohort"] == "True"
    assert set(marks) == set(MODES) and set(len(x) for x in marks.values()) == {53}
    assert sum(marks["segment_resume_same_run_epoch"].values()) == 39
    return outcomes, marks


def normalized_archived(archived):
    return {key: [dict(comparable(row), candidate=HISTORICAL + name)
                  for name, row in rows.items()] for key, rows in archived.items()}


def summarize(archived, marks, hindsight, additional=()):
    package = normalized_archived(archived)
    extended = defaultdict(list)
    for row in hindsight:
        key = (row["operational_mode"], int(row["deadline_seconds"]), row["program_id"])
        validate_same_path(row, archived[key]["fastest_feasible"])
        extended[key].append(dict(row, candidate=NEW_CANDIDATE + row["candidate"]))
    extended_causal = defaultdict(list)
    for row in additional:
        key = (row["operational_mode"], int(row["deadline_seconds"]), row["program_id"])
        if row["track"] != TRACK or row.get("policy") in {"fastest_feasible", "twap"}:
            continue
        if row.get("cost_rule") != "child_from_touch":
            continue
        assert key in package and row.get("cost_rule"), key
        compared = comparable(row)
        compared["qualified_terminal_quote_available"] = is_true(compared["qualified_terminal_quote_available"])
        validate_same_path(compared, archived[key]["fastest_feasible"])
        extended_causal[key].append(dict(compared, candidate=row["cost_rule"] + "::" + row["policy"]))
    complete_new_scenarios = set()
    for mode, deadline in product(MODES, DEADLINES):
        keys = {key for key in package if key[:2] == (mode, deadline)}
        full = {key for key in keys if len(extended_causal[key]) == 7}
        for key in keys:
            assert len(extended_causal[key]) <= 7
            assert len({r["candidate"] for r in extended_causal[key]}) == len(extended_causal[key])
        if full == keys:
            complete_new_scenarios.add((mode, deadline))
    public = []
    private = []
    for mode, deadline in product(MODES, DEADLINES):
        keys = sorted(k for k in package if k[:2] == (mode, deadline))
        assert len(keys) == 53
        suites = ["archived_fastest", "archived_causal_menu"]
        if hindsight:
            suites += ["expanded_hindsight_menu", "quota_scoped_expanded_hindsight"]
        if (mode, deadline) in complete_new_scenarios:
            suites.append("archived_and_new_causal_menu")
            if hindsight:
                suites += ["expanded_all", "quota_scoped_expanded_all"]
        for suite in suites:
            all_options = []
            max_count = 0
            for key in keys:
                options = package[key]
                if suite == "archived_fastest":
                    options = [r for r in options if r["candidate"] == HISTORICAL + "fastest_feasible"]
                if suite in {"expanded_hindsight_menu", "expanded_all", "quota_scoped_expanded_hindsight",
                              "quota_scoped_expanded_all"}:
                    assert len(extended[key]) == 13
                    if suite in {"quota_scoped_expanded_hindsight", "quota_scoped_expanded_all"}:
                        options = [r for r in options if r["candidate"] not in {
                            HISTORICAL + "fastest_feasible", HISTORICAL + "twap",
                        }]
                        options += [r for r in extended[key] if str(r["respect_controller_milestone"]) == "True"]
                        assert len(options) == 10
                    else:
                        options = options + extended[key]
                if suite in {"archived_and_new_causal_menu", "expanded_all", "quota_scoped_expanded_all"}:
                    options = options + extended_causal[key]
                max_count = max(max_count, len(options))
                all_options.append((key, options))
            for goal in ("completion_first", "minimum_marked_cost"):
                selected = []
                marked = []
                available = []
                for key, options in all_options:
                    is_marked = marks[mode][key[2]]
                    assert not is_marked or all(isfinite(outcome_mark(r)) for r in options)
                    eligible = any(D(r["remaining_quantity_exact"]) == 0 for r in options)
                    available.append(eligible)
                    if goal == "minimum_marked_cost" and not is_marked:
                        continue
                    choice = select(options, goal)
                    selected.append(choice)
                    if is_marked:
                        marked.append((choice, outcome_mark(choice)))
                    if is_marked and goal == "minimum_marked_cost":
                        assert all(outcome_mark(choice) <= outcome_mark(other) for other in options)
                    if goal == "completion_first":
                        assert (D(choice["remaining_quantity_exact"]) == 0) == eligible
                    private.append(dict(mode=mode, track=TRACK, deadline_seconds=deadline, suite=suite, objective=goal,
                                        program_id=key[2], day=choice["day"], mark_qualified=is_marked,
                                        selected=choice["candidate"], complete=D(choice["remaining_quantity_exact"]) == 0,
                                        any_menu_schedule_completed=eligible, remaining_units=choice["remaining_quantity_exact"],
                                        marked_loss_bp=outcome_mark(choice)))
                mean, cvar = equal_date_stats(marked)
                def completed(rows):
                    return sum(D(r["remaining_quantity_exact"]) == 0 for r in rows)
                marked_rows = [r for r, _ in marked]
                public.append(dict(
                    operational_mode=mode, track=TRACK, deadline_seconds=deadline, menu=suite, objective=goal,
                    candidate_schedules_per_start=max_count, replay_starts=len(keys),
                    marked_starts=len(marked), marked_dates=len({r["day"] for r in marked_rows}),
                    selected_starts=len(selected), selected_completed=completed(selected),
                    selected_completed_on_marks=completed(marked_rows),
                    starts_with_a_completing_menu_schedule=sum(available),
                    starts_without_a_completing_menu_schedule=len(keys) - sum(available),
                    missing_common_mark_starts=len(keys) - len(marked),
                    marked_starts_with_a_completing_menu_schedule=sum(
                        possible for (key, _), possible in zip(all_options, available) if marks[mode][key[2]]
                    ),
                    unmarked_starts_with_a_completing_menu_schedule=sum(
                        possible for (key, _), possible in zip(all_options, available) if not marks[mode][key[2]]
                    ),
                    marked_sample_selected_mean_remaining_units=fsum(
                        float(r["remaining_quantity_exact"]) for r in marked_rows
                    ) / len(marked),
                    equal_date_marked_mean_bp=mean, equal_date_marked_cvar95_bp=cvar,
                    new_hindsight_schedules_selected_on_marks=sum(
                        r["candidate"].startswith(NEW_CANDIDATE) for r in marked_rows
                    ),
                    new_hindsight_schedules_selected=sum(
                        r["candidate"].startswith(NEW_CANDIDATE) for r in selected
                    ),
                    child_touch_schedules_selected_on_marks=sum(
                        r["candidate"].startswith("child_from_touch::") for r in marked_rows
                    ),
                    child_touch_schedules_selected=sum(
                        r["candidate"].startswith("child_from_touch::") for r in selected
                    ),
                ))
    return public, private


def main():
    global SOURCE, ARCHIVE, ENGINE, PROGRAMS, TRACK
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--menu-only", action="store_true")
    p.add_argument("--aggregate-only", type=Path)
    p.add_argument("--additional-causal", type=Path)
    p.add_argument("--summary-track", choices=TRACK_OPTIONS + ("both",), default="both")
    args = p.parse_args()
    ARCHIVE = args.archive.resolve()
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    PROVENANCE["analysis_script_sha256"] = digest(Path(__file__))
    archived, marks = load_historical()
    if args.menu_only:
        rows = []
    elif args.aggregate_only:
        PROVENANCE["validated_hindsight_outcome_sha256"] = digest(args.aggregate_only)
        with gzip.open(args.aggregate_only, "rt", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for item in rows:
            item["qualified_terminal_quote_available"] = item["qualified_terminal_quote_available"] == "True"
    else:
        sys.path.insert(0, str(ARCHIVE))
        os.environ.setdefault("SPY_BATS_REPO_ROOT", str(Path(__file__).resolve().parents[3]))
        from minute_study_support import source_cohort
        from orderbook import minute_deadline_purchasing as original
        SOURCE, ENGINE = original, instrument_replay(original)
        PROVENANCE["minute_engine_source"] = digest(Path(inspect.getsourcefile(original)))
        start = monotonic()
        _, selected = source_cohort()
        PROGRAMS = selected["programs"]
        assert len(PROGRAMS) == 53
        assert {str(x["metadata"]["program_id"]) for x in PROGRAMS} == {k[2] for k in archived}
        test_saved_fastest(PROGRAMS, archived)
        print(f"Source audit and 24 unchanged-path parity checks passed in {monotonic() - start:.1f}s.", flush=True)
        tasks = [(i, deadline, mode) for deadline, mode, i in product(DEADLINES, MODES, range(53))]
        rows = []
        with get_context("fork").Pool(args.workers) as pool:
            for n, out in enumerate(pool.imap_unordered(run_case, tasks), 1):
                rows.extend(out)
                if n % 40 == 0 or n == len(tasks):
                    print(f"{n}/{len(tasks)} replay obligations after {monotonic() - start:.1f}s.", flush=True)
        rows.sort(key=lambda r: (r["operational_mode"], r["deadline_seconds"], r["program_id"], r["candidate"]))
        writer(args.output / "private_hindsight_schedule_outcomes.csv.gz", rows)

    additional = []
    if args.additional_causal:
        from io import BytesIO, TextIOWrapper
        # Read exactly one version even when the causal writer publishes atomically.
        raw = args.additional_causal.read_bytes()
        PROVENANCE["additional_causal_outcome_sha256"] = hashlib.sha256(raw).hexdigest()
        blob = BytesIO(raw)
        stream = gzip.GzipFile(fileobj=blob) if args.additional_causal.suffix == ".gz" else blob
        with TextIOWrapper(stream, encoding="utf-8", newline="") as f:
            additional = list(csv.DictReader(f))
    public = []
    private = []
    tracks = TRACK_OPTIONS if args.summary_track == "both" else (args.summary_track,)
    for track in tracks:
        # Standalone possible actions and source eligibility are policy-independent.
        # The hindsight schedule branch does not read a feature track or a model.
        TRACK = track
        archived, marks = load_historical()
        summary, selections = summarize(archived, marks, rows, additional)
        public.extend(summary)
        private.extend(selections)
    writer(args.output / "hindsight_comparison.csv", public)
    writer(args.output / "private_selected_schedules.csv.gz", private)
    (args.output / "provenance.json").write_text(json.dumps(PROVENANCE, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
