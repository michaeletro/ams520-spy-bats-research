"""Offline variable-notional replay on the preserved 53-start SPY/BATS cohort."""

import argparse
from collections import Counter
import csv
from decimal import Decimal as D, ROUND_FLOOR, localcontext
from functools import lru_cache
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "minute-deadline-purchasing-20261115"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ORIGINAL))

from minute_study_support import MinuteForecastCache, source_cohort, sha, save
from orderbook.daily_gap_purchasing import LEARNED, NS, _capacity, _forecast, _point, _true
from orderbook.minute_deadline_purchasing import EMPIRICAL_DEADLINES, minute_source_opportunities
from orderbook.portfolio_acquisition import AcquisitionConfig, parse_ask_ladder
from replay_engine import ReplayConfig, TIERS, engine, engine_sha256, optimizer_sha256

MODE = "segment_resume_same_run_epoch"
TRACK = "discrete_snapshot"
POLICIES = ("fastest_feasible", "twap", *LEARNED)
REFERENCE = {}
PROVIDERS = {}
PROGRAMS = []
DEADLINE_SCANS = {}
DOLLAR_PROVIDER_FACTORY = None
SCHEDULED_DATES = {}
DIAGNOSTICS = (
    "model_available_decisions", "feature_available_decisions", "model_active_decisions",
    "model_eligible_decisions", "fallback_decisions", "total_decisions", "pre_model_warmup_decisions",
    "program_model_status", "halt_reason", "milestone_noop_decisions", "planner_infeasible_decisions",
    "pending_boundary_cancellations", "qualified_capture_resumptions", "expected_price_change_bps",
    "target_wait_area_seconds",
)
BENCHMARK_FIELDS = {
    "arrival_notional": None,
    "capital_limit": "research_cash_budget",
    "spend": "research_cash_spent",
    "shares_filled": "executed_quantity",
    "completion_fraction": "completion_rate",
    "completed": "completed",
    "marked_loss_bp": "marked_shortfall_bps",
    "executed_bp": "executed_shortfall_bps",
    "walking_bp": "walking_bps",
    "spread_bp": "spread_bps",
    "timing_bp": "timing_bps",
    "qualified_deadline_mark": "qualified_terminal_quote_available",
    "filled_children": None,
}


def parity_reference():
    path = ORIGINAL / "inference/Q200/all_started_cases.csv.gz"
    with gzip.open(path, "rt") as handle:
        rows = {
            (r["program_id"], int(r["deadline_seconds"]), r["policy"]): r
            for r in csv.DictReader(handle)
            if r["operational_mode"] == MODE and r["track"] == TRACK
            and float(r["risk_bps"]) == float(r["fee_per_child"]) == 0
        }
    assert len(rows) == 53 * 4 * len(engine.POLICIES)
    return rows


def same(value, reference, check):
    if value is None or isinstance(value, float) and math.isnan(value):
        assert reference in (None, "") or math.isnan(float(reference)), (check, value, reference)
    elif isinstance(value, bool):
        assert value == (reference is True or reference == "True"), (check, value, reference)
    elif isinstance(value, (int, float)):
        assert math.isclose(value, float(reference), abs_tol=1e-10, rel_tol=1e-12), (
            check, value, reference
        )
    else:
        assert str(value) == str(reference), (check, value, reference)


def compare_original(outcome, reference, identity):
    fields = set(BENCHMARK_FIELDS.values()) - {None} | set(DIAGNOSTICS)
    fields |= {"terminal_mark_grid_id", "last_observed_us", "cancellation_count"}
    for key in fields:
        same(outcome[key], reference[key], (identity, key))
    for key in ("executed_quantity_exact", "remaining_quantity_exact"):
        assert D(outcome[key]) == D(reference[key]), (identity, key)


def summarize_result(identity, result, lookup):
    outcome = result["outcome"]
    mark = outcome["marked_shortfall_bps"]
    requested_reasons = Counter(
        row["reason"] for row in result["decisions"]
        if row["fallback_used"] or row["reason"] == "finite_grid_infeasible_common_fastest_recovery"
    )
    causes = dict(sorted(requested_reasons.items()))
    record = {**identity, **{key: outcome[value] for key, value in BENCHMARK_FIELDS.items() if value}}
    record.update(
        arrival_notional=float(D(identity["exact_target_units"]) * D(str(identity["arrival_midpoint"]))),
        marked_loss_bp=mark if math.isfinite(mark) else None,
        filled_children=sum(fill["filled_quantity"] > 0 for fill in result["fills"]),
        source_mark_grid_id=outcome["terminal_mark_grid_id"],
        start_us=outcome["start_us"],
        information_start_us=outcome["information_start_us"],
        information_end_us=outcome["information_end_us"],
        exclusion_reason="",
        fallback_reasons=causes,
        model_active_outside_train_quantity_decisions=sum(
            bool(lookup(str(d["decision_grid_id"]), TRACK, identity["conditional_target_shares"])
                 .get("parent_quantity_outside_train_range"))
            for d in result["decisions"] if d["model_active"]
        ),
        feasible_model_decisions=sum(
            d["model_active"] and d["reason"] == "causal_finite_grid_optimum"
            for d in result["decisions"]
        ),
        positive_model_children=sum(
            d["model_active"] and d["reason"] == "causal_finite_grid_optimum"
            and d["requested_quantity"] > 0 for d in result["decisions"]
        ),
    )
    record.update({key: outcome[key] for key in DIAGNOSTICS})
    return record


def verify_fills(result, originals, quantity, arrived):
    """Independently check every attempted fill's original strict edge and caps."""
    caps = AcquisitionConfig()
    child_limit, depth_fraction = D(str(caps.max_child_quantity)), D(str(caps.max_depth_fraction))
    orders = {str(row["decision_grid_id"]): row for row in result["decisions"]}
    with localcontext() as arithmetic:
        arithmetic.prec = 1024
        executed = D(0)
        arrival_budget = quantity * arrived * (D(1) + D(str(caps.budget_buffer_bps)) / D(10000))
        spent = D(0)
        last_fill_ns = -1
        for fill in result["fills"]:
            decision = originals[str(fill["decision_grid_id"])]
            source = originals[str(fill["fill_grid_id"])]
            order = orders[str(fill["decision_grid_id"])]
            when = int(source["decision_ns"])
            request, filled = D(fill["requested_quantity_exact"]), D(fill["filled_quantity_exact"])
            assert _point(decision) and _point(source)
            assert when > last_fill_ns and when == int(decision["decision_ns"]) + NS
            assert all(str(decision[k]) == str(source[k]) for k in ("session_id", "generation", "epoch", "episode_id"))
            assert _true(source["source_continuous_from_previous_row"])
            assert source["source_previous_grid_id"] == decision["grid_id"]
            assert 0 <= filled <= request == D(order["requested_quantity_exact"]) <= D(order["current_cap_exact"]) <= child_limit
            levels = parse_ask_ladder(source["ask_ladder_json"])
            assert filled <= sum((q for p, q in levels), D(0)) * depth_fraction
            visible = dict(levels)
            consumed = [(D(p), D(q)) for p, q in json.loads(fill["levels_used_json"])]
            assert all(0 < q <= visible[p] for p, q in consumed)
            assert sum((q for p, q in consumed), D(0)) == filled
            spent += sum((p * q for p, q in consumed), D(0))
            executed += filled
            assert executed <= quantity and spent <= arrival_budget
            last_fill_ns = when
        outcome = result["outcome"]
        assert D(outcome["executed_quantity_exact"]) == executed
        assert D(outcome["remaining_quantity_exact"]) == quantity - executed
        assert math.isclose(float(spent), outcome["research_cash_spent"], rel_tol=1e-12, abs_tol=1e-10)


def prepare_current_provider(provider, originals):
    """Share exactly equivalent current-row validations across arms and deadlines."""
    @lru_cache(maxsize=None)
    def lookup(grid_id, track, quantity):
        return provider(originals[grid_id], track=track, quantity=quantity)

    def cached(row, *, track, quantity):
        return lookup(str(row["grid_id"]), track, quantity)

    @lru_cache(maxsize=None)
    def validate_from_original(grid_id, track, quantity):
        answer, audit = _forecast(cached, originals[grid_id], track, quantity)
        return answer, dict(audit)

    def checked(row, track, quantity):
        answer, audit = validate_from_original(str(row["grid_id"]), track, quantity)
        return answer, audit.copy()

    cached.validated_current_point = checked
    cached.lookup = lookup
    return cached


def evaluate(task):
    if task[1] is None:
        index, _, tier, mode = task
        program = PROGRAMS[index]
        start = program["rows"][0]
        quantity = (D(tier) / D(start["midpoint"])).quantize(D("0.000000000001"), rounding=ROUND_FLOOR)
        provider = None
        if _capacity(start, quantity):
            if mode == "stream":
                dates = SCHEDULED_DATES[tier][index]
                releases = sealed_releases(tier, dates)
                provider = DOLLAR_PROVIDER_FACTORY(tier, program, releases=releases)
            else:
                provider = DOLLAR_PROVIDER_FACTORY(tier, program)
        if provider is not None:
            originals = {str(row["grid_id"]): row for row in program["rows"]}
            PROVIDERS[tier] = prepare_current_provider(provider, originals)
        try:
            rows = []
            for deadline in EMPIRICAL_DEADLINES:
                if (index, deadline) in DEADLINE_SCANS:
                    rows.extend(evaluate_deadline((index, deadline, tier, mode)))
            return rows
        finally:
            PROVIDERS.pop(tier, None)
    return evaluate_deadline(task)


def evaluate_deadline(task):
    index, deadline, tier, mode = task
    program = PROGRAMS[index]
    start = program["rows"][0]
    arrived = D(start["midpoint"])
    quantity = D("200.0") if mode == "parity" else (
        D(tier) / arrived
    ).quantize(D("0.000000000001"), rounding=ROUND_FLOOR)
    admissible = _capacity(start, quantity)
    program_id = program["metadata"]["program_id"]
    policy_set = engine.POLICIES if mode == "parity" else POLICIES
    if mode == "benchmarks":
        policy_set = POLICIES[:2]
    scan = DEADLINE_SCANS.get((index, deadline))
    if admissible and scan is None:
        scan = minute_source_opportunities(program, deadline, MODE)
    provider = PROVIDERS.get(tier) if admissible else None
    if admissible and mode in ("parity", "learned", "stream") and provider is None:
        raise RuntimeError("No forecast provider for a qualified tier")
    rows = []
    # One program shares the same arrival-fixed target across all six arms.
    # Cache current-only responses so model prediction work is never repeated
    # across the six arm replays, which may have different completion times.
    originals = {str(row["grid_id"]): row for row in program["rows"]}
    cached = None if provider is None else provider
    if provider is not None and not getattr(provider, "validated_current_point", None):
        cached = prepare_current_provider(provider, originals)

    for policy in policy_set:
        identity = dict(
            program_id=program_id, day=start["day"], deadline_seconds=deadline, policy=policy,
            dollars=tier, conditional_target_shares=float(quantity), exact_target_units=str(quantity),
            arrival_midpoint=float(arrived), admissible=admissible, track=TRACK, operational_mode=MODE,
        )
        if not admissible:
            excluded = dict.fromkeys(BENCHMARK_FIELDS)
            excluded.update(
                arrival_notional=float(arrived * quantity), capital_limit=float(arrived * quantity * D("1.01")),
                completed=False, qualified_deadline_mark=False,
            )
            rows.append({**identity, **excluded, "exclusion_reason": "original_full_target_depth_unavailable_at_start"})
            continue
        cfg = ReplayConfig(quantity, deadline, MODE)
        result = engine.simulate_minute_program(
            program["rows"], policy, cfg, track=TRACK, forecast_provider=cached, program_id=program_id,
            capture_route=program["capture_route"], risk_bps=0., fee_per_child=0.,
        )
        verify_fills(result, originals, quantity, arrived)
        outcome = result["outcome"]
        terminal = scan["actual_terminal_row"]
        assert outcome["qualified_terminal_quote_available"] == (terminal is not None)
        assert str(outcome["terminal_mark_grid_id"]) == (str(terminal["grid_id"]) if terminal else "")
        assert str(outcome["last_observed_us"]) == str(scan["last_observed_us"] or outcome["start_us"])
        for name, value in scan["source_counters"].items():
            assert outcome[name] == value, (identity, name, value, outcome[name])
        if mode == "parity":
            compare_original(outcome, REFERENCE[(program_id, deadline, policy)], identity)
        record = summarize_result(identity, result, cached.lookup if cached is not None else None)
        if mode == "benchmarks":
            benchmark = REFERENCE[(tier, program_id, deadline, policy)]
            for name in BENCHMARK_FIELDS:
                same(record[name], benchmark[name], (identity, name))
        rows.append(record)
    if mode == "benchmarks" and not admissible:
        for row in rows:
            key = (tier, program_id, deadline, row["policy"])
            assert REFERENCE[key]["admissible"] is False, key
    return rows


@lru_cache(maxsize=32)
def sealed_releases(tier, dates):
    from joblib import load

    forecasts = []
    for day in dates:
        path = OUT / f"fit_release_{tier}_{day}.joblib"
        fitted = load(path)
        meta = fitted["metadata"]
        if int(meta["tier"]) != tier or str(meta["release_day"]) != day:
            raise RuntimeError("Wrong sealed release identity at replay")
        forecasts.append(fitted)
    return tuple(forecasts)


def scheduled_release_dependencies(indices, tiers, deadlines):
    for tier in tiers:
        SCHEDULED_DATES[tier] = {}
        if tier < 10_000_000:
            with (OUT / f"fit_{tier}_release_schedule.csv").open() as handle:
                schedule = tuple((str(row["day"]), int(row["release_decision_us"]))
                                 for row in csv.DictReader(handle))
            assert schedule and all(a[1] < b[1] for a, b in zip(schedule, schedule[1:]))
        else:
            schedule = ()
        for index in indices:
            # A later-release model cannot pass the original gate on any
            # eligible decision. This includes genuine qualified source switches.
            eligible_points = [
                row for deadline in deadlines
                for row in DEADLINE_SCANS[index, deadline]["eligible_current_rows"]
            ]
            last = max(int(row["decision_us"]) for row in eligible_points)
            SCHEDULED_DATES[tier][index] = tuple(day for day, release in schedule if release <= last)


def stream_replay(options, indices, tiers, deadlines, started):
    """Publish each finished tier atomically while continuing earliest ready cases."""
    scheduled_release_dependencies(indices, tiers, deadlines)
    pending = [(index, tier) for tier in tiers for index in indices]
    pending.sort(key=lambda pair: (len(SCHEDULED_DATES[pair[1]][pair[0]]), pair[1], pair[0]))
    count_by_tier = Counter()
    rows_by_tier = {tier: [] for tier in tiers}
    start_suffix = "-smoke" if options.smoke else ""
    max_wait = time.monotonic() + 1800
    with mp.get_context("fork").Pool(options.workers) as pool:
        active = {}
        while pending or active:
            available = options.workers - len(active)
            for key in pending[:]:
                if not available:
                    break
                index, tier = key
                expected = SCHEDULED_DATES[tier][index]
                if not all((OUT / f"fit_release_{tier}_{day}.joblib").exists() for day in expected):
                    continue
                active[key] = pool.apply_async(evaluate, ((index, None, tier, "stream"),))
                pending.remove(key)
                available -= 1
            for key, job in list(active.items()):
                if not job.ready():
                    continue
                index, tier = key
                new_rows = job.get()
                assert len(new_rows) == len(deadlines) * len(POLICIES)
                rows_by_tier[tier].extend(new_rows)
                count_by_tier[tier] += 1
                del active[key]
                complete = count_by_tier[tier]
                if complete % 10 == 0 or complete == len(indices):
                    print(f"{tier}: {complete}/{len(indices)} anchor replays, "
                          f"{time.monotonic() - started:.1f}s", flush=True)
                if complete == len(indices):
                    rows = rows_by_tier.pop(tier)
                    rows.sort(key=lambda r: (r["program_id"], r["deadline_seconds"], r["policy"]))
                    path = OUT / f"replay-outcomes-{tier}{start_suffix}.jsonl"
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("w") as handle:
                        for row in rows:
                            handle.write(json.dumps(row, allow_nan=False) + "\n")
                    tmp.replace(path)
                    write_meta(path, len(rows), len(indices), options, started,
                               release_dependencies=SCHEDULED_DATES[tier])
            if pending or active:
                if time.monotonic() > max_wait:
                    raise RuntimeError("Timed out waiting for sealed release-dependent historical paths")
                time.sleep(.2)


def write_meta(path, count, tasks, options, started, **extra):
    save(path.with_suffix(".meta.json"), dict(
        outcomes=count, task_count=tasks, mode=options.mode, study_track=TRACK, operational_mode=MODE,
        benchmark_and_fill_rules_preserved=True, expected_price_change_bps=0.,
        preserved_cohort_size=len(PROGRAMS), exact_target="floor to 12 decimals of dollars / arrival midpoint",
        elapsed_seconds=time.monotonic()-started, original_simulator_sha256=sha(engine.__file__),
        specialized_simulator_sha256=engine_sha256, specialized_optimizer_sha256=optimizer_sha256,
        replay_outcomes_sha256=sha(path), **extra,
    ))


def main():
    global DOLLAR_PROVIDER_FACTORY
    args = argparse.ArgumentParser()
    args.add_argument("--mode", choices=("parity", "benchmarks", "learned", "stream"), default="learned")
    args.add_argument("--workers", type=int, default=10)
    args.add_argument("--smoke", action="store_true")
    args.add_argument("--tier", type=int, choices=TIERS)
    options = args.parse_args()
    started = time.monotonic()
    _, cohort = source_cohort()
    PROGRAMS.extend(cohort["programs"])
    tiers = (options.tier,) if options.tier else TIERS
    if options.mode == "parity":
        REFERENCE.update(parity_reference())
        PROVIDERS[None] = MinuteForecastCache(200, ORIGINAL / "forecasts/Q200")
        tiers = (None,)
    elif options.mode == "benchmarks":
        path = ROOT / "dollar-size-stress-20261205" / "benchmark-outcomes.jsonl"
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                key = (row["dollars"], row["program_id"], row["deadline_seconds"], row["policy"])
                REFERENCE[key] = row
    else:
        from fit_dollars import load_fit, load_points, provider

        DOLLAR_PROVIDER_FACTORY = provider
        for tier in tiers:
            if tier < 10_000_000 and options.mode != "stream":
                load_fit(tier)
        if any(tier < 10_000_000 for tier in tiers):
            load_points()
    indices = range(0, len(PROGRAMS), 9) if options.smoke else range(len(PROGRAMS))
    deadlines = EMPIRICAL_DEADLINES[:1] if options.smoke else EMPIRICAL_DEADLINES
    for index in indices:
        for deadline in deadlines:
            DEADLINE_SCANS[index, deadline] = minute_source_opportunities(PROGRAMS[index], deadline, MODE)
    if options.mode == "stream":
        stream_replay(options, indices, tiers, deadlines, started)
        return
    tasks = [
        (index, deadline, tier, options.mode)
        for tier in tiers for index in indices for deadline in deadlines
    ]
    if options.mode == "learned":
        tasks = [(index, None, tier, options.mode) for tier in tiers for index in indices]
    prefix = "replay-outcomes" if options.mode == "learned" else "replay-" + options.mode
    suffix = (f"-{options.tier}" if options.tier else "") + ("-smoke" if options.smoke else "")
    path = OUT / (prefix + suffix + ".jsonl")
    tmp = path.with_suffix(".tmp")
    print(f"Replay {len(tasks)} program-deadline-dollar cases with {options.workers} workers", flush=True)
    count = 0
    with mp.get_context("fork").Pool(options.workers) as pool, tmp.open("w") as output:
        for finished, rows in enumerate(pool.imap_unordered(evaluate, tasks), 1):
            for row in rows:
                output.write(json.dumps(row, allow_nan=False) + "\n")
                count += 1
            if finished % 12 == 0 or finished == len(tasks):
                output.flush()
                print(f"{finished}/{len(tasks)} cases, {count} outcomes, {time.monotonic() - started:.1f}s", flush=True)
    tmp.replace(path)
    write_meta(path, count, len(tasks), options, started)


if __name__ == "__main__":
    main()





