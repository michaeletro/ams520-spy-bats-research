"""Trace the worst marked triggered holdout start without exporting raw identifiers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import gzip
import hashlib
import json
from math import isclose
import os
from pathlib import Path
from time import monotonic
from zoneinfo import ZoneInfo

from threadpoolctl import threadpool_limits

from model.frozen_q200_holdout import load_holdout
from replay_challenger import (
    CAP, CHALLENGER, CONTROL, DEADLINE, DEPTH_CAP, MODE, Q, ROOT, SWITCH, TRACK,
    frozen, require, run_challenger,
)
from run_holdout_replay import PROTOCOL_SHA256, cohort_from_source, sanitized


SOURCE_SHA256 = "b308460689ac1a6a726742df697ca879617b2641f07048ae4bee378f06b79906"
OUTCOME_METRICS = {
    "completed": "completed", "executed_units": "executed_quantity",
    "residual_units": "remaining_quantity", "marked_shortfall_bp": "marked_shortfall_bps",
    "executed_shortfall_bp": "executed_shortfall_bps", "timing_bp": "timing_bps",
    "spread_bp": "spread_bps", "walking_bp": "walking_bps",
    "unfinished_mark_bp": "unfinished_mark_bps", "adverse_bp": "adverse_bps",
    "fees_bp": "fees_bps", "positive_fills": "positive_fills", "walking_fills": "walking_fills",
    "before_switch_active_model_decisions": "before_switch_active_model_decisions",
    "before_switch_fallback_decisions": "before_switch_fallback_decisions",
    "after_switch_fastest_decisions": "after_switch_fastest_decisions",
    "target_wait_area_seconds": "target_wait_area_seconds",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def worst_pair(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == 39, "Unexpected holdout roster")
    eligible = []
    for row in rows:
        arms = {o["policy"]: o for o in row["outcomes"]}
        control, challenger = arms[CONTROL], arms[CHALLENGER]
        if not row["meta"]["triggered"] or not challenger["terminal_mark_available"]:
            continue
        require(control["terminal_mark_available"] and (
            control["terminal_mark_grid_id"], control["program_id"]
        ) == (challenger["terminal_mark_grid_id"], challenger["program_id"]),
            "Original triggered policy arms do not use the same endpoint")
        eligible.append((challenger["marked_shortfall_bps"], row))
    require(len(eligible) == 8, "Unexpected triggered marked cohort")
    eligible.sort(key=lambda item: item[0], reverse=True)
    require(eligible[0][0] > eligible[1][0], "Worst triggered outcome is not unique")
    return eligible[0][1]


def elapsed(timestamp, start):
    offset, remainder = divmod(int(timestamp) - start, frozen.NS)
    require(not remainder and 0 <= offset <= DEADLINE, "Elapsed event fell off native grid")
    return offset


def reconcile(rerun, archive):
    require(rerun["meta"] == archive["meta"], "Rerun activation condition differs from archive")
    checked = 0
    for before, after in zip(archive["outcomes"], sanitized(rerun["outcomes"])):
        require(before.keys() == after.keys(), "Rerun archive schema differs")
        for field in before:
            require(before[field] == after[field], f"Rerun archived outcome differs at {field}")
            checked += 1
    return checked


def market_trace(program, arrival, start):
    source = frozen.minute_source_opportunities(program, DEADLINE, MODE)
    observed = {elapsed(row["decision_ns"], start) for row in source["observed_rows"]}
    eligible = {elapsed(row["decision_ns"], start): row for row in source["eligible_current_rows"]}
    terminal = source["actual_terminal_row"]
    require(terminal is not None and elapsed(terminal["decision_ns"], start) == DEADLINE,
            "Worst triggered outcome lacks the required deadline mark")
    eligible[DEADLINE] = terminal
    rows = []
    for second in range(DEADLINE + 1):
        current = eligible.get(second)
        qualified = current is not None
        midpoint = (10000 * (float(current["midpoint"]) / arrival - 1)) if qualified else None
        status = "qualified" if qualified else "unqualified" if second in observed else "gap"
        strict_edge = bool(
            qualified and second - 1 in eligible
            and str(eligible[second - 1]["session_id"]) == str(current["session_id"])
            and str(eligible[second - 1]["generation"]) == str(current["generation"])
            and str(eligible[second - 1]["epoch"]) == str(current["epoch"])
            and str(eligible[second - 1]["episode_id"]) == str(current["episode_id"])
            and frozen._true(current["source_continuous_from_previous_row"])
            and current["source_previous_grid_id"] == eligible[second - 1]["grid_id"]
        )
        rows.append(dict(second=second, midpoint_bp=midpoint, disposition=status,
                         strict_edge_from_previous=strict_edge))
    return rows, terminal["grid_id"]


def policy_trace(outcome, fills, decisions, arrival, start, market):
    policy = outcome["policy"]
    result_fills = []
    filled_at = defaultdict(Decimal)
    decision_by_grid = {row["decision_grid_id"]: row for row in decisions if row["policy"] == policy}
    with localcontext() as ctx:
        ctx.prec = 1024
        for fill in fills:
            if fill["policy"] != policy:
                continue
            q = Decimal(fill["filled_quantity_exact"])
            if q == 0:
                continue
            request_second, fill_second = (elapsed(fill[field], start) for field in ("decision_ns", "fill_ns"))
            require(fill_second == request_second + 1 and market[fill_second]["strict_edge_from_previous"],
                    "Published fill is not on an independently qualified one-second edge")
            filled_at[fill_second] += q
            request = decision_by_grid[fill["decision_grid_id"]]
            item = dict(
                request_second=request_second, fill_second=fill_second,
                requested_units=float(Decimal(fill["requested_quantity_exact"])), units=float(q),
                vwap_bp_vs_arrival=10000 * (float(fill["proxy_price"]) / arrival - 1),
                request_regime=("fastest" if policy == CONTROL or request_second >= SWITCH
                                else "slope_model" if request["model_active"] else "original_fallback"),
            )
            for piece in ("timing", "spread", "walking", "adverse", "fees"):
                item[piece + "_bp"] = float(fill[piece + "_notional"]) * 10000 / (arrival * Q)
            require(isclose(sum(item[piece + "_bp"] for piece in ("timing", "spread", "walking", "adverse")),
                            item["vwap_bp_vs_arrival"] * float(q) / Q, rel_tol=0, abs_tol=1e-10),
                    "Per-child cost decomposition disagrees with simulated VWAP")
            result_fills.append(item)
        positions = []
        inventory = Decimal(0)
        for second in range(DEADLINE + 1):
            inventory += filled_at[second]
            positions.append(dict(second=second, cumulative_units=float(inventory),
                                  residual_units=float(Decimal(Q) - inventory)))
        require(inventory == Decimal(outcome["executed_quantity_exact"]),
                "Native fill accumulation differs from the original executed quantity")
    summary = {display: outcome[source] for display, source in OUTCOME_METRICS.items()}
    for cost in ("timing", "spread", "walking", "adverse", "fees"):
        require(isclose(sum(x[cost + "_bp"] for x in result_fills), summary[cost + "_bp"],
                        rel_tol=0, abs_tol=1e-10), "Component does not sum to parent result")
    require(isclose(summary["executed_shortfall_bp"] + summary["unfinished_mark_bp"],
                    summary["marked_shortfall_bp"], rel_tol=0, abs_tol=1e-10),
            "Executed and residual costs do not reconcile")
    require(len(result_fills) == summary["positive_fills"], "Positive fills missing from display trace")
    return dict(path=positions, fills=result_fills, outcome=summary)


def build_trace(program, rerun):
    arrival = rerun["outcomes"][0]["arrival_midpoint"]
    start = int(rerun["outcomes"][0]["start_ns"])
    local = datetime.fromtimestamp(int(rerun["outcomes"][0]["start_us"]) / 1_000_000, timezone.utc)
    local = local.astimezone(ZoneInfo("America/New_York"))
    mark, terminal = market_trace(program, arrival, start)
    require(all(row["terminal_mark_grid_id"] == terminal for row in rerun["outcomes"]),
            "Policy-independent trace mark not equal to archive")
    key = rerun["meta"]
    meta = dict(
        date_et=local.date().isoformat(), arrival_time_et=local.strftime("%H:%M:%S"),
        selection="Highest challenger marked shortfall among eight triggered marked holdout starts. This is a selected mechanism illustration.",
        horizon_seconds=DEADLINE, switch_seconds=SWITCH, quantity=Q,
        child_cap=CAP, display_fraction=float(DEPTH_CAP), track=TRACK, continuity=MODE,
        trigger=dict(slope_bp_per_1000=key["arrival_ask_slope_bp_per_1000"],
                     upper_tercile_bp_per_1000=key["upper_tercile_bp_per_1000"],
                     initial_child_units=float(key["initial_feasible_child_exact"]),
                     best_ask_units=float(key["arrival_best_ask_units"]),
                     displayed_ask_depth_units=float(key["arrival_displayed_ask_depth"]),
                     activated=key["triggered"]),
        units=dict(quote="midpoint basis points versus arrival midpoint",
                   vwap_bp_vs_arrival="per-child average execution-price basis points versus arrival midpoint",
                   cost_components_bp="basis points of 200-unit arrival notional",
                   timeline="elapsed native seconds from the shared start; observed quote holes stay blank",
                   strict_edge="both snapshots qualified, same capture/generation/epoch/episode, and the original exact predecessor edge"),
    )
    policies = {row["policy"]: policy_trace(row, rerun["fills"], rerun["decisions"], arrival, start, mark)
                for row in rerun["outcomes"]}
    return dict(meta=meta, market=mark, policies=policies,
                mark=dict(second=DEADLINE, midpoint_bp=mark[DEADLINE]["midpoint_bp"]))


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=ROOT / "fresh_nov18_all30_daily_matrix")
    parser.add_argument("--paired-outcomes", type=Path, default=ROOT / "private/paired_outcomes.jsonl.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "holdout-artifacts")
    args = parser.parse_args()
    start_clock = monotonic()
    require(digest(ROOT / "PROTOCOL.md") == PROTOCOL_SHA256, "Original holdout protocol changed")
    archive = worst_pair(args.paired_outcomes)
    target = archive["outcomes"][0]["program_id"]
    with threadpool_limits(limits=1):
        source, _, provider, _ = load_holdout(args.matrix, expected_manifest_sha256=SOURCE_SHA256)
        program, = [p for p in cohort_from_source(source) if p["metadata"]["program_id"] == target]
        rerun = run_challenger(program, forecast_provider=provider)
    fields = reconcile(rerun, archive)
    trace = build_trace(program, rerun)
    write(args.output / "trace.json", trace)
    write(args.output / "trace-verification.json", dict(
        marked_trigger_candidates=8, replay_starts_rerun=1, outcome_fields_exact=fields,
        archived_pairs_sha256=digest(args.paired_outcomes), source_manifest_sha256=SOURCE_SHA256,
        protocol_sha256=PROTOCOL_SHA256, trace_sha256=digest(args.output / "trace.json"),
        private_identifiers_exported=False,
        eligible_clock_points=sum(r["disposition"] == "qualified" for r in trace["market"]),
        market_disposition_counts=Counter(r["disposition"] for r in trace["market"]),
        strict_execution_edges=sum(r["strict_edge_from_previous"] for r in trace["market"]),
        fill_components_equal_aggregate=True,
        run_seconds=round(monotonic() - start_clock, 3),
    ))
    print(f"Verified exact rerun of both outcomes across {fields} fields")
    print("Saved ID-free timeline and audit")


if __name__ == "__main__":
    main()
