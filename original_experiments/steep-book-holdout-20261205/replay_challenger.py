"""Offline Q200 test of an arrival-triggered pacing rule against fastest feasible."""
from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache
import ast
import hashlib
from importlib.util import find_spec
from math import isfinite
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
RESEARCH = Path(__file__).resolve().parents[2] / "research/liquidity_aware_hedging"
sys.path.insert(0, str(RESEARCH))
from orderbook import minute_deadline_purchasing as frozen


Q = 200
CAP = 100
DEPTH_CAP = Decimal(".05")
DEADLINE = 600
SWITCH = 300
UPPER_TERCILE = 0.7291981230289103
TRACK = "discrete_snapshot"
MODE = "segment_resume_same_run_epoch"
CHALLENGER = "steep_monotone_then_fastest"
CONTROL = "fastest_feasible"
LEARNED = "flex_slope_changes"
SIMULATOR_SHA256 = "85cd357454fed3796eaeda3b670df00d9d55cd0c8dc813545f2c31bd06467deb"

PRESERVED_START_AND_MARK = (
    "start_grid_id", "start_ns", "start_us", "day", "arrival_midpoint",
    "target_quantity_exact", "deadline_ns", "deadline_us", "research_cash_budget",
    "qualified_terminal_quote_available", "terminal_mark_available",
    "terminal_mark_grid_id", "terminal_mark_ns", "terminal_mark_us", "terminal_midpoint",
    "halted", "halt_reason", "expected_price_change_bps",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class HoldoutReplayConfig(frozen.MinuteDeadlineConfig):
    """Use the existing, independently verified cap-100 setup."""
    def acquisition_config(self):
        config = super().acquisition_config()
        require(
            self.quantity == Q and self.deadline_seconds == DEADLINE
            and self.operational_mode == MODE and config.max_child_quantity == 25
            and Decimal(str(config.max_depth_fraction)) == DEPTH_CAP
            and config.latency_steps == 1 and config.budget_buffer_bps == 100,
            "Acquisition baseline changed",
        )
        return replace(config, max_child_quantity=float(CAP))


CONFIG = HoldoutReplayConfig(quantity=float(Q), deadline_seconds=DEADLINE, operational_mode=MODE)


@lru_cache(maxsize=1)
def challenger_kernel():
    """Clone the pinned simulator and change only its decision policy lookup."""
    spec = find_spec(frozen.__name__)
    original_file = Path(spec.origin)
    original = original_file.read_bytes()
    require(hashlib.sha256(original).hexdigest() == SIMULATOR_SHA256, "Frozen minute simulator changed")
    module = ast.parse(original, filename=str(original_file))
    function, = (node for node in module.body
                 if isinstance(node, ast.FunctionDef) and node.name == "simulate_minute_program")
    source = original.decode("utf-8").splitlines()
    start_line = function.decorator_list[0].lineno - 1
    source = "\n".join(source[start_line:function.end_lineno]) + "\n"
    first = "        if policy=='fastest_feasible':desired=cap;reason='fastest_feasible_same_caps'"
    last = "        if desired>0:pending=dict(quantity=desired"
    require(source.count(first) == 1 and source.count(last) == 1, "Original decision seam changed")
    begin, end = source.index(first), source.index(last)
    decision = source[begin:end]
    require(len(re.findall(r"\bpolicy\b", decision)) == 8, "Original policy lookup count changed")
    branch = (
        "        decision_policy = policy\n"
        "        if policy == _CHALLENGER_POLICY:\n"
        "            decision_policy = 'flex_slope_changes' if now-start_ns < _SWITCH_NATIVE_NS "
        "else 'fastest_feasible'\n"
    )
    compiled = source[:begin] + branch + re.sub(r"\bpolicy\b", "decision_policy", decision) + source[end:]
    ctx = dict(vars(frozen))
    ctx.update(POLICIES=tuple(frozen.POLICIES) + (CHALLENGER,),
               _CHALLENGER_POLICY=CHALLENGER, _SWITCH_NATIVE_NS=SWITCH * frozen.NS)
    exec(compile(compiled, str(ROOT / "guarded_replay_decision_router.py"), "exec"), ctx)
    return ctx["simulate_minute_program"]


def trigger_metadata(row, upper_tercile=UPPER_TERCILE):
    require(frozen._capacity(row, Q), "Expected originally qualified full-parent arrival")
    levels = frozen.parse_ask_ladder(row["ask_ladder_json"])
    best_ask = levels[0][1]
    depth = sum(size for _, size in levels)
    ledger = frozen.VisibleLiquidityLedger()
    ledger.update(row["ask_ladder_json"])
    initial_child = min(Decimal(Q), Decimal(CAP), depth * DEPTH_CAP, ledger.available_depth())
    require(initial_child > 0 and ledger.observed_depth() == depth,
            "Initial quote and ledger did not agree")
    slope = row.get("ask_slope_quantity_bps_per_1000")
    try:
        slope = float(slope)
    except (TypeError, ValueError):
        slope = None
    if slope is not None and not isfinite(slope):
        slope = None
    if upper_tercile is not None:
        require(isfinite(upper_tercile), "Regime cutoff must be finite or unavailable")
    steep = slope > upper_tercile if slope is not None and upper_tercile is not None else False
    exposed = initial_child > best_ask
    return {
        "slope_available": slope is not None,
        "arrival_ask_slope_bp_per_1000": slope,
        "upper_tercile_bp_per_1000": upper_tercile,
        "steep_at_arrival": steep,
        "initial_child_would_walk": exposed,
        "triggered": steep and exposed,
        "arrival_best_ask_units": str(best_ask),
        "arrival_displayed_ask_depth": str(depth),
        "initial_feasible_child_exact": str(initial_child),
    }


def check_result(result, rows_by_grid, switched, trigger):
    """Independently check caps, next-quote identity and forecast routing."""
    outcome = result["outcome"]
    start_ns = int(outcome["start_ns"])
    decision_by_grid = {decision["decision_grid_id"]: decision for decision in result["decisions"]}
    active_before, fastest_after, fallback_before, positive, walked = 0, 0, 0, 0, 0
    for rowid, decision in decision_by_grid.items():
        row = rows_by_grid[rowid]
        original_depth = sum(size for _, size in frozen.parse_ask_ladder(row["ask_ladder_json"]))
        q = Decimal(decision["requested_quantity_exact"])
        c = Decimal(decision["current_cap_exact"])
        require(0 <= q <= c <= min(Decimal(CAP), original_depth * DEPTH_CAP)
                and decision["expected_price_change_bps"] == 0
                and decision["future_ladders_used_as_decision_inputs"] is False, "Decision eligibility changed")
        before = int(decision["decision_ns"]) < start_ns + SWITCH * frozen.NS
        use_model = switched and trigger and before
        if not use_model:
            require(decision["reason"] == "fastest_feasible_same_caps"
                    and q == c and not decision["model_active"] and not decision["fallback_used"],
                    "Control or post-switch request deviated from fastest feasible")
            fastest_after += int(switched and trigger and not before)
        else:
            active_before += int(decision["model_active"])
            fallback_before += int(decision["fallback_used"])
    for fill in result["fills"]:
        q = Decimal(fill["filled_quantity_exact"])
        fill_row = rows_by_grid[fill["fill_grid_id"]]
        origin_row = rows_by_grid[fill["decision_grid_id"]]
        decision = decision_by_grid[fill["decision_grid_id"]]
        depth = sum(size for _, size in frozen.parse_ask_ladder(fill_row["ask_ladder_json"]))
        require(0 <= q <= min(Decimal(CAP), depth * DEPTH_CAP,
                              Decimal(decision["requested_quantity_exact"]))
                and int(fill["fill_ns"]) - int(fill["decision_ns"]) == frozen.NS
                and all(str(origin_row[field]) == str(fill_row[field])
                        for field in ("session_id", "run_id", "epoch", "generation", "episode_id"))
                and fill_row["source_previous_grid_id"] == fill["decision_grid_id"]
                and frozen._true(fill_row["source_continuous_from_previous_row"])
                and frozen._point(origin_row) and frozen._point(fill_row),
                "Fill violated original cap or exact qualified quote")
        positive += int(q > 0)
        walked += int(fill["walking_notional"] > 1e-12)
    require(outcome["research_cash_spent"] <= outcome["research_cash_budget"]
            and outcome["target_quantity"] == Q and outcome["expected_price_change_bps"] == 0,
            "Target, cash, or expected return changed")
    return {
        "before_switch_active_model_decisions": active_before,
        "before_switch_fallback_decisions": fallback_before,
        "after_switch_fastest_decisions": fastest_after,
        "positive_fills": positive,
        "walking_fills": walked,
        "max_filled_quantity": max((row["filled_quantity"] for row in result["fills"]), default=0),
    }


def tagged_fastest(reference):
    output = deepcopy(reference)
    for value in output.values():
        for row in value if isinstance(value, list) else [value]:
            row["policy"] = CHALLENGER
    return output


def same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float)
                     and not isfinite(a) and not isfinite(b))


def run_challenger(program, upper_tercile=UPPER_TERCILE, forecast_provider=None):
    """Run both arms independently on the same observed program and route."""
    rows = program["rows"]
    trigger = trigger_metadata(rows[0], upper_tercile)
    settings = dict(config=CONFIG, track=TRACK, program_id=program["metadata"]["program_id"],
                    risk_bps=0., fee_per_child=0., capture_route=program["capture_route"],
                    partition="preregistered_steep_book_development_frozen_test")
    reference = frozen.simulate_minute_program(rows, CONTROL, **settings)
    if trigger["triggered"]:
        challenger = challenger_kernel()(rows, CHALLENGER, forecast_provider=forecast_provider, **settings)
    else:
        challenger = tagged_fastest(reference)
    require(all(same(reference["outcome"][field], challenger["outcome"][field])
                for field in PRESERVED_START_AND_MARK), "Paired starts or qualified marks disagree")
    rows_by_grid = {row["grid_id"]: row for row in rows}
    for switched, result in ((False, reference), (True, challenger)):
        counts = check_result(result, rows_by_grid, switched, trigger["triggered"])
        result["outcome"].update(trigger, **counts, child_cap=CAP, switch_second=SWITCH)
    return {
        "meta": trigger,
        "outcomes": [reference["outcome"], challenger["outcome"]],
        "decisions": reference["decisions"] + challenger["decisions"],
        "fills": reference["fills"] + challenger["fills"],
        "cancellations": reference["cancellations"] + challenger["cancellations"],
        "capture_events": reference["capture_events"] + challenger["capture_events"],
    }


def replay_pairs(programs, upper_thresholds_by_day=None, forecast_provider=None):
    """Yield audited per-start data. The usual call fixes the published threshold."""
    for program in programs:
        day = program["rows"][0]["day"]
        threshold = UPPER_TERCILE if upper_thresholds_by_day is None else upper_thresholds_by_day.get(day)
        yield run_challenger(program, threshold, forecast_provider)
