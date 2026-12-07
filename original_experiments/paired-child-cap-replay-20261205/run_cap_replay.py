"""Replay paired 25/50/100 absolute child caps in the unchanged Q200 controller."""
import argparse
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from functools import lru_cache
import gzip
import itertools
import json
from math import isclose, isfinite
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import monotonic

import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("SPY_BATS_PRIVATE_STUDIES", Path.home() / "orderbook-analysis")) / "minute-deadline-purchasing-20261115"
ARCHIVE = BASE / "simulations/Q200"
BASELINE_SHA = "e0c4d4e7ff7aff4ba6096642b4909bd3d44a5ce0a6f543919efe52959d27a028"
sys.path.insert(0, str(BASE))
os.environ.setdefault("SPY_BATS_REPO_ROOT", str(Path(__file__).resolve().parents[2]))
import minute_study_support as frozen
from orderbook import minute_deadline_purchasing as replay


CAPS = (25, 50, 100)
DEADLINES = (300, 600, 900, 1800)
TRACKS = ("discrete_snapshot", "strict_history")
MODES = ("segment_resume_same_run_epoch", "strict_stop")
KEY = ("program_id", "policy")
PRESERVE = (
    "day", "start_grid_id", "start_ns", "deadline_ns", "start_us",
    "terminal_mark_grid_id", "terminal_mark_ns", "terminal_mark_us",
    "qualified_terminal_quote_available", "terminal_mark_available", "terminal_midpoint",
    "research_cash_budget", "halted", "halt_reason",
)
PARITY = (
    *PRESERVE, "completed", "executed_quantity_exact", "remaining_quantity_exact",
    "completion_rate", "research_cash_spent", "executed_shortfall_bps",
    "marked_shortfall_bps", "unfinished_mark_bps",
    "unfilled_quantity_seconds_exact", "unfilled_squared_quantity_seconds_exact",
    "held_quantity_seconds_exact", "timing_bps", "spread_bps", "walking_bps",
    "adverse_bps", "fees_bps", "model_active_decisions", "model_eligible_decisions",
    "fallback_decisions", "pre_model_warmup_decisions", "total_decisions",
    "cancellation_count", "milestone_noop_decisions", "planner_infeasible_decisions",
)
FILL_FIELDS = (
    "program_id", "day", "policy", "decision_grid_id", "fill_grid_id",
    "decision_ns", "fill_ns", "decision_us", "fill_us", "session_id", "epoch", "generation",
    "requested_quantity_exact", "filled_quantity_exact", "filled_quantity",
    "remaining_quantity_exact", "research_notional", "research_fee", "proxy_price",
    "timing_notional", "spread_notional", "walking_notional", "adverse_notional",
    "fees_notional", "levels_used_json",
)
PROGRAMS = ()
CACHE = None
BASELINE = {}
OUTPUT = HERE


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class ResearchCapConfig(replay.MinuteDeadlineConfig):
    """Vary the one shared decision/fill limit, after original validation."""
    absolute_child_cap: int = 25

    def acquisition_config(self):
        original = super().acquisition_config()
        require(self.absolute_child_cap in CAPS and self.quantity == 200
                and self.deadline_seconds in DEADLINES and original.max_child_quantity == 25
                and original.max_depth_fraction == .05,
                "The cap stress no longer matches the frozen original specification")
        return replace(original, max_child_quantity=float(self.absolute_child_cap))


def read_baseline():
    require(frozen.sha(ARCHIVE / "manifest.json") == BASELINE_SHA,
            "Frozen replay manifest changed")
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    result = {}
    for deadline, mode, track in itertools.product(DEADLINES, MODES, TRACKS):
        name = f"D{deadline}/{mode}/{track}/risk0_fee0/outcomes.csv.gz"
        path = ARCHIVE / name
        require(frozen.sha(path) == manifest["artifacts"][name]["sha256"],
                "Frozen case outcomes changed")
        names = pd.read_csv(path, nrows=0).columns
        exact = {c: str for c in names if c.endswith(("_id", "_ns", "_us", "_exact"))}
        frame = pd.read_csv(path, dtype=exact, float_precision="round_trip").fillna("")
        require(len(frame) == 53 * 9 and not frame.duplicated(list(KEY)).any(),
                "Frozen baseline does not have 53 starts and nine policies")
        result[deadline, mode, track] = frame.set_index(list(KEY)).to_dict("index")
    return result


def same(actual, expected):
    if isinstance(actual, float) and not isfinite(actual):
        return expected == ""
    return actual == expected


@lru_cache(maxsize=131072)
def ask_depth(ladder_json):
    return sum((size for _, size in replay.parse_ask_ladder(ladder_json)), Decimal(0))


def validate_fills(answer, rows, cap):
    decisions = {x["decision_grid_id"]: x for x in answer["decisions"]}
    positive = []
    for decision in decisions.values():
        require(decision["expected_price_change_bps"] == 0
                and not decision["future_ladders_used_as_decision_inputs"],
                "A directional or future-data assumption changed")
        q, c = map(Decimal, (decision["requested_quantity_exact"], decision["current_cap_exact"]))
        row = rows[decision["decision_grid_id"]]
        require(0 <= q <= c <= min(Decimal(cap), ask_depth(row["ask_ladder_json"]) * Decimal(".05")),
                "Request did not respect both original depth and experimental caps")

    totals = dict(walking_fills=0, fills_above_25=0, fills_above_50=0)
    for fill in answer["fills"]:
        q = Decimal(fill["filled_quantity_exact"])
        if q <= 0:
            require(q == 0, "Negative simulated fill")
            continue
        origin = rows[fill["decision_grid_id"]]
        future = rows[fill["fill_grid_id"]]
        decision = decisions[fill["decision_grid_id"]]
        requested = Decimal(fill["requested_quantity_exact"])
        fill_depth = ask_depth(future["ask_ladder_json"])
        request_depth = ask_depth(origin["ask_ladder_json"])
        with localcontext() as ctx:
            ctx.prec = 1024
            require(requested == Decimal(decision["requested_quantity_exact"])
                    and q <= min(requested, Decimal(cap), fill_depth * Decimal(".05")),
                    "Positive fill violated the request, depth or cap")
            require(int(fill["fill_ns"]) - int(fill["decision_ns"]) == replay.NS
                    and all(str(origin[k]) == str(future[k])
                            for k in ("session_id", "run_id", "epoch", "generation", "episode_id"))
                    and future["source_previous_grid_id"] == fill["decision_grid_id"]
                    and replay._true(future["source_continuous_from_previous_row"])
                    and replay._point(origin) and replay._point(future),
                    "Simulated fill did not use an original exact, qualified one-second edge")
        walking = fill["walking_notional"]
        require(walking >= -1e-8, "Negative displayed walking cost")
        best = replay.parse_ask_ladder(future["ask_ladder_json"])[0][0]
        first_size = replay.parse_ask_ladder(future["ask_ladder_json"])[0][1]
        row = {x: fill[x] for x in FILL_FIELDS}
        row.update(
            child_cap=cap, operational_mode=fill["operational_mode"], track=fill["track"],
            deadline_seconds=fill["deadline_seconds"], request_book_depth=float(request_depth),
            fill_book_depth=float(fill_depth), fill_best_ask=float(best), fill_best_ask_units=float(first_size),
            decision_cap_exact=decision["current_cap_exact"],
            decision_model_active=decision["model_active"], decision_reason=decision["reason"],
            planned_tranche_quantity_exact=decision["planned_tranche_quantity_exact"],
            arrival_midpoint=answer["outcome"]["arrival_midpoint"],
            child_walking_bps=walking * 10000 / (answer["outcome"]["arrival_midpoint"] * float(q)),
        )
        positive.append(row)
        totals["walking_fills"] += walking > 1e-12
        totals["fills_above_25"] += q > 25
        totals["fills_above_50"] += q > 50

    outcome = answer["outcome"]
    require(isclose(sum(f["filled_quantity"] for f in positive), outcome["executed_quantity"],
                    rel_tol=0, abs_tol=1e-8)
            and outcome["research_cash_spent"] <= outcome["research_cash_budget"]
            and outcome["target_quantity"] == 200 and outcome["expected_price_change_bps"] == 0,
            "Outcome cash, quantity or price assumption did not reconcile")
    totals.update(positive_fills=len(positive), fill_attempts=len(answer["fills"]),
                  max_filled_quantity=max((f["filled_quantity"] for f in positive), default=0),
                  max_requested_quantity=max((d["requested_quantity"] for d in decisions.values()), default=0))
    totals.update(requests_above_25=sum(Decimal(d["requested_quantity_exact"]) > 25 for d in decisions.values()),
                  requests_above_50=sum(Decimal(d["requested_quantity_exact"]) > 50 for d in decisions.values()),
                  decision_cap_above_25=sum(Decimal(d["current_cap_exact"]) > 25 for d in decisions.values()),
                  decision_cap_above_50=sum(Decimal(d["current_cap_exact"]) > 50 for d in decisions.values()),
                  max_decision_cap=max((float(d["current_cap_exact"]) for d in decisions.values()), default=0))
    return positive, totals


def clean(rows):
    return [{key: (None if isinstance(value, float) and not isfinite(value) else value)
             for key, value in row.items()} for row in rows]


def destination(cap, deadline, mode, track, ix):
    return OUTPUT / f"batches/{cap}/{deadline}/{mode}/{track}/{ix:02d}.json.gz"


def run(task):
    cap, deadline, mode, track, ix = task
    program = PROGRAMS[ix]
    pid = program["metadata"]["program_id"]
    cfg = ResearchCapConfig(quantity=200., deadline_seconds=deadline, operational_mode=mode,
                            absolute_child_cap=cap)
    rows = {x["grid_id"]: x for x in program["rows"]}
    expected = BASELINE[deadline, mode, track]
    outcomes, fills = [], []
    for policy in replay.POLICIES:
        answer = replay.simulate_minute_program(
            program["rows"], policy, cfg, track=track, forecast_provider=CACHE,
            program_id=pid, risk_bps=0., fee_per_child=0., capture_route=program["capture_route"],
        )
        outcome = answer["outcome"]
        for key in (PARITY if cap == 25 else PRESERVE):
            require(same(outcome[key], expected[pid, policy][key]),
                    f"Cap {cap} replay disagrees with frozen {key}")
        rows_for_policy, totals = validate_fills(answer, rows, cap)
        outcomes.append(dict(outcome, **totals, child_cap=cap, case_index=ix,
                             cost_rule="original_parent_increment"))
        fills.extend(rows_for_policy)
    dest = destination(*task)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=2) as stream:
        json.dump({
            "meta": dict(child_cap=cap, deadline_seconds=deadline, operational_mode=mode,
                         track=track, case_index=ix),
            "outcomes": clean(outcomes), "fills": clean(fills),
        }, stream, allow_nan=False, separators=(",", ":"))
    tmp.chmod(0o600)
    tmp.replace(dest)
    return task, len(fills)


def main():
    global PROGRAMS, CACHE, BASELINE, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    proof = json.loads((BASE / "software_validation.json").read_text())
    require(proof["passed"] and proof["protocol_sha256"] == frozen.PROTOCOL,
            "Frozen software proof did not pass")
    _, cohort = frozen.source_cohort()
    PROGRAMS = tuple(cohort["programs"])
    CACHE = frozen.MinuteForecastCache(200., BASE / "forecasts/Q200")
    BASELINE = read_baseline()
    tasks = []
    for mode, track in itertools.product(MODES, TRACKS):
        for ix in range(len(PROGRAMS)):
            for deadline in DEADLINES:
                tasks.extend((cap, deadline, mode, track, ix) for cap in CAPS)
    if args.smoke:
        tasks = [(cap, 1800, MODES[0], TRACKS[0], 0) for cap in CAPS]
    pending = [task for task in tasks if not destination(*task).is_file()]
    print(json.dumps(dict(phase="verified_sources", starts=len(PROGRAMS), queued=len(pending),
                          seconds=round(monotonic() - start, 1),
                          original_manifest_sha256=BASELINE_SHA,
                          forecast_manifest_sha256=CACHE.manifest_sha256)), flush=True)
    total_fills = 0
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(args.workers) as pool:
        for count, (task, fills) in enumerate(pool.imap_unordered(run, pending), 1):
            total_fills += fills
            if count % 25 == 0 or count == len(pending):
                print(json.dumps(dict(phase="replay", done=count, queued=len(pending),
                                      latest=task, new_positive_fills=total_fills,
                                      seconds=round(monotonic() - start, 1))), flush=True)
    require(all(destination(*task).is_file() for task in tasks), "Missing replay batch")
    status = dict(phase="finished", batches=len(tasks), cases=len(tasks) * 9,
                  caps=CAPS, deadlines=DEADLINES, tracks=TRACKS, modes=MODES,
                  last_run_new_positive_fills=total_fills, seconds=monotonic()-start,
                  original_manifest_sha256=BASELINE_SHA,
                  forecast_manifest_sha256=CACHE.manifest_sha256)
    (OUTPUT / "replay-status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
