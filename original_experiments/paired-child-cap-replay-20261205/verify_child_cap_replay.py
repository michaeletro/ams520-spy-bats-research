"""Verify new child-cap batches against the sealed replay and source books.

Only prints aggregate checks. Requires the original archive, package and WSL
checkout. It reads existing runs and never launches market or brokerage tools.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, ROUND_FLOOR, localcontext
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys

OUTCOME_FIELDS = (
    "day", "start_grid_id", "start_ns", "start_us", "deadline_ns", "deadline_us",
    "terminal_mark_available", "qualified_terminal_quote_available", "terminal_mark_grid_id",
    "terminal_mark_us", "terminal_mark_ns", "terminal_midpoint", "arrival_midpoint",
    "target_quantity_exact", "executed_quantity_exact", "remaining_quantity_exact",
    "completed", "research_cash_budget", "research_cash_spent", "research_principal",
    "research_fees", "final_cash", "executed_shortfall_bps", "unfinished_mark_bps",
    "marked_shortfall_bps", "timing_bps", "spread_bps", "walking_bps",
    "adverse_bps", "fees_bps", "unfilled_quantity_seconds_exact",
    "unfilled_squared_quantity_seconds_exact", "held_quantity_seconds_exact",
    "total_decisions", "model_active_decisions", "model_eligible_decisions",
    "fallback_decisions", "cancellation_count", "halt_reason", "status",
    "expected_price_change_bps", "learned_price_models",
)
FILL_FIELDS = (
    "program_id", "policy", "decision_grid_id", "fill_grid_id", "session_id", "epoch",
    "generation", "decision_ns", "fill_ns", "decision_us", "fill_us",
    "requested_quantity_exact", "filled_quantity_exact", "remaining_quantity_exact",
    "research_notional", "research_fee", "proxy_price", "timing_notional",
    "spread_notional", "walking_notional", "adverse_notional", "fees_notional",

)
PRESENT = {"True", "true", "1"}
ABSENT = {"False", "false", "0"}
FLOAT_TOLERANCE = 2e-11


def check(test, description):
    if not test:
        raise AssertionError(description)


def D(v):
    return Decimal(str(v))


def close(a, b, tolerance=FLOAT_TOLERANCE):
    return math.isclose(float(a), float(b), rel_tol=2e-14, abs_tol=tolerance)


def flag(value):
    check(str(value) in PRESENT | ABSENT, "Malformed evidence flag")
    return str(value) in PRESENT


def compare(a, b, fields, desc):
    for field in fields:
        x, y = a[field], b[field]
        if isinstance(x, bool):
            compatible = x == flag(y)
        elif x is None or isinstance(x, float) and not math.isfinite(x):
            compatible = y == ""
        elif field.endswith("_exact"):
            compatible = D(x) == D(y)
        elif isinstance(x, (float, int)):
            compatible = close(x, y) if y else x == 0
        else:
            compatible = str(x) == str(y)
        check(compatible, f"{desc}: {field} differed")


def csvrows(path):
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def levels(f):
    x = f["levels_used_json"]
    if isinstance(x, str):
        x = json.loads(x)
    return [(D(price), D(size)) for price, size in x]


def quote_size(parse, row):
    return sum((q for _, q in parse(row["ask_ladder_json"])), Decimal(0))


def verify_ledger(rows, fills, parsed, targeted, cap, budget):
    """Independent price-key accounting over the admitted original rows."""
    known, available = {}, {}
    active_fills = {f["fill_grid_id"]:f for f in fills}
    fill_decisions = {f["decision_grid_id"]:f for f in fills}
    check(len(active_fills) == len(fills) == len(fill_decisions), "Repeated positive fill")
    remaining, cash = targeted, budget
    checked = 0
    for row in rows:
        grid = row["grid_id"]
        book = parsed(grid)
        for price, observed in book:
            if price not in known:
                available[price] = observed
            else:
                available[price] = min(observed, max(Decimal(0), available[price] + observed - known[price]))
            known[price] = observed
        depth_cap = D(".05") * sum((size for _, size in book), Decimal(0))
        liquidity = sum((available[price] for price, _ in book), Decimal(0))
        if grid in active_fills:
            fill = active_fills[grid]
            planned = min(remaining, D(fill["requested_quantity_exact"]), D(cap), depth_cap, liquidity)
            anticipated = []
            for price, _ in book:
                if planned == 0:
                    break
                if available[price] <= 0:
                    continue
                with localcontext() as divide:
                    divide.prec = 384
                    divide.rounding = ROUND_FLOOR
                    affordable = cash / price
                take = min(available[price], planned, affordable)
                if take <= 0:
                    break
                available[price] -= take
                liquidity -= take
                remaining -= take
                planned -= take
                cash -= take * price
                anticipated.append((price, take))
            check(anticipated == levels(fill), "Independent net-visible ledger or cheapest-first fill mismatch")
            checked += 1
        if grid in fill_decisions:
            anticipated_cap = min(remaining, D(cap), depth_cap, liquidity)
            check(anticipated_cap == D(fill_decisions[grid]["decision_cap_exact"]),
                  "Independent net-visible ledger disagrees on the request cap")
    check(checked == len(fills), "Fill is absent from independently scanned source opportunities")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--complete-primary", action="store_true")
    parser.add_argument("--complete-all", action="store_true")
    parser.add_argument("--complete-cap", action="store_true")
    parser.add_argument("--cap", type=int, choices=(25, 50, 100))
    parser.add_argument("--mode", choices=("segment_resume_same_run_epoch", "strict_stop"))
    parser.add_argument("--track", choices=("discrete_snapshot", "strict_history"))
    parser.add_argument("--deadline", type=int, choices=(300, 600, 900, 1800))
    parser.add_argument("--verify-ledger", action="store_true")
    a = parser.parse_args()

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(a.archive))
    import minute_study_support as frozen
    from orderbook import minute_deadline_purchasing as original
    from orderbook.daily_gap_purchasing import _point
    from orderbook.portfolio_acquisition import parse_ask_ladder
    _, cohort = frozen.source_cohort()
    programs = {p["metadata"]["program_id"]: p for p in cohort["programs"]}
    check(len(programs) == 53, "Source roster changed")
    paths = sorted(a.study.glob("batches/*/*/*/*/*.json.gz"))
    check(paths, "No finished batches")
    groups = defaultdict(list)
    for path in paths:
        cap, horizon, mode, track, _ = path.relative_to(a.study / "batches").parts
        if (a.cap is None or a.cap == int(cap)) and (a.deadline is None or a.deadline == int(horizon)) \
                and (a.mode is None or a.mode == mode) and (a.track is None or a.track == track):
            groups[int(cap), int(horizon), mode, track].append(path)
    summary = {}

    @lru_cache(maxsize=None)
    def opportunities(pid, horizon, mode):
        return original.minute_source_opportunities(programs[pid], horizon, mode)
    for (cap, horizon, mode, track), batch_paths in sorted(groups.items()):
        archived = a.archive / "simulations" / "Q200" / f"D{horizon}" / mode / track / "risk0_fee0"
        o = {(r["program_id"], r["policy"]): r for r in csvrows(archived / "outcomes.csv.gz")}
        check(len(o) == 477, "Frozen outcome roster changed")
        batches = []
        covered_set = set()
        for path in batch_paths:
            with gzip.open(path, "rt") as fh:
                batch = json.load(fh)
            id_set = {str(r["program_id"]) for r in batch["outcomes"]}
            check(len(id_set) == 1 and not id_set & covered_set, "Duplicate/unidentified new program")
            covered_set |= id_set
            batches.append((batch, next(iter(id_set))))
        archived_fills = defaultdict(list)
        if cap == 25:
            for row in csvrows(archived / "fills.csv.gz"):
                if row["program_id"] in covered_set and float(row["filled_quantity"]) > 0:
                    archived_fills[row["program_id"], row["policy"]].append(row)
        counts = Counter(batches=len(batches))
        for batch, pid in batches:
            pg = programs[pid]
            check({r["policy"] for r in batch["outcomes"]} == set(original.POLICIES)
                  and len(batch["outcomes"]) == len(original.POLICIES), "New policy roster changed")
            window = opportunities(pid, horizon, mode)
            marks = window["actual_terminal_row"]
            rows_in_order = window["eligible_current_rows"] + ([marks] if marks is not None else [])
            source = {r["grid_id"]: r for r in pg["rows"]}

            @lru_cache(maxsize=None)
            def parsed(gid):
                return parse_ask_ladder(source[gid]["ask_ladder_json"])

            paths_filled = defaultdict(list)
            for fill in batch["fills"]:
                check(str(fill["program_id"]) == pid and fill["policy"] in original.POLICIES,
                      "Fill attached to wrong program or policy")
                paths_filled[fill["policy"]].append(fill)
            for outcome in batch["outcomes"]:
                policy = outcome["policy"]
                reference = o[pid, policy]
                check(float(outcome["expected_price_change_bps"]) == 0.0
                      and int(outcome["learned_price_models"]) == 0
                      and float(outcome["risk_bps"]) == 0.0
                      and float(outcome["fee_per_child"]) == 0.0, "Nonzero price/risk/fee inputs")
                check(outcome["track"] == track and outcome["operational_mode"] == mode
                      and int(outcome["deadline_seconds"]) == horizon, "Wrong batch identity")
                check(bool(outcome["terminal_mark_available"]) == (marks is not None)
                      and outcome["terminal_mark_grid_id"] == (marks["grid_id"] if marks else ""),
                      "Policy changed source-owned mark")
                for field in ("start_grid_id", "start_ns", "start_us", "deadline_ns",
                              "qualified_terminal_quote_available", "terminal_mark_available",
                              "terminal_mark_grid_id", "terminal_mark_us", "terminal_mark_ns",
                              "target_quantity_exact", "research_cash_budget"):
                    compare(outcome, reference, [field], "Archived common support")
                fills = sorted(paths_filled[policy], key=lambda r: int(r["fill_ns"]))
                targeted = D(outcome["target_quantity_exact"])
                cash, bought = Decimal(0), Decimal(0)
                last_ns = 0
                coarse_25_binding = 0
                for fill in fills:
                    now, last = int(fill["fill_ns"]), int(fill["decision_ns"])
                    gid, decision_id = fill["fill_grid_id"], fill["decision_grid_id"]
                    check(last_ns < now and now-last == 1_000_000_000 and now <= int(outcome["deadline_ns"]),
                          "Nonunique, non-native one-second fill")
                    last_ns = now
                    decision, book = source[decision_id], source[gid]
                    check(_point(decision) and _point(book), "Unqualified source point")
                    keys = ("session_id", "day", "run_id", "epoch", "generation", "episode_id",
                            "clock_epoch", "clock_generation", "request_generation")
                    check(all(str(decision.get(k)) == str(book.get(k)) for k in keys),
                          "Fill crossed original capture/clock/quality identity")
                    check(str(book["source_previous_grid_id"]) == decision_id
                          and flag(book["source_continuous_from_previous_row"]), "Non-native edge")
                    check(int(decision["decision_ns"]) == last and int(book["decision_ns"]) == now
                          and int(decision["decision_us"]) == int(fill["decision_us"])
                          and int(book["decision_us"]) == int(fill["fill_us"]),
                          "Exported fill clocks disagree with source")
                    if mode == "strict_stop":
                        check(str(book["session_id"]) == str(pg["rows"][0]["session_id"]),
                              "Strict-stop left its original capture")
                    asked, got = D(fill["requested_quantity_exact"]), D(fill["filled_quantity_exact"])
                    depth_dec = sum((q for _, q in parsed(decision_id)), Decimal(0))
                    depth_fill = sum((q for _, q in parsed(gid)), Decimal(0))
                    decision_cap = D(fill["decision_cap_exact"])
                    check(close(depth_dec,fill["request_book_depth"]) and close(depth_fill,fill["fill_book_depth"]),
                          "Exported depth disagrees with the sealed source")
                    check(0 < got <= asked <= decision_cap <= min(D(cap), depth_dec*D(".05"), targeted-bought)
                          and got <= min(D(cap), depth_fill*D(".05")), "Child cap violated")
                    used = levels(fill)
                    by_price = dict(parsed(gid))
                    check(all(p in by_price and 0 < q <= by_price[p] for p, q in used)
                          and all(used[i][0] < used[i+1][0] for i in range(len(used)-1))
                          and got == sum((q for _, q in used), Decimal(0)),
                          "Invalid executed level or quantity")
                    walked = sum(((p-parsed(gid)[0][0])*q for p, q in used), Decimal(0))
                    check(close(walked,fill["walking_notional"],1e-12),
                          "Recorded walking does not reconcile to quoted levels")
                    spend = sum((p*q for p,q in used), Decimal(0))
                    check(close(spend,fill["research_notional"])
                          and close(fill["research_fee"],0.) and close(fill["adverse_notional"],0.),
                          "Cash components drifted")
                    bought += got
                    cash += spend
                    check(D(fill["remaining_quantity_exact"]) == targeted-bought
                          and float(cash) <= outcome["research_cash_budget"]+FLOAT_TOLERANCE,
                          "Quantity or cash drift")
                    coarse_25_binding += got > 25
                    counts["positive_fills"] += 1
                    counts["walking_fills"] += walked > 0
                check(bought == D(outcome["executed_quantity_exact"])
                      and (bought == targeted) == outcome["completed"]
                      and close(cash,outcome["research_cash_spent"]),
                      "Outcome failed exact fill/cash reconciliation")
                if a.verify_ledger:
                    verify_ledger(rows_in_order, fills, parsed, targeted, cap,
                                  targeted * D(outcome["arrival_midpoint"]) * D("1.01"))
                    counts["ledger_reproduced_positive_fills"] += len(fills)
                counts["executed_above_25"] += coarse_25_binding
                if cap == 25:
                    compare(outcome, reference, OUTCOME_FIELDS, "25-unit archived outcome parity")
                    old_fills = sorted(archived_fills[pid, policy], key=lambda r:int(r["fill_ns"]))
                    check(len(fills) == len(old_fills), "25-unit archived fill count differs")
                    for fill, old_fill in zip(fills,old_fills):
                        compare(fill, old_fill, FILL_FIELDS, "25-unit archived fill path parity")
                        check(levels(fill) == levels(old_fill), "25-unit archived used levels differ")
                    counts["archived_fills_reproduced"] += len(old_fills)
                    counts["archived_outcomes_reproduced"] += 1
                counts["outcomes"] += 1
        group = "-".join(map(str,(cap,horizon,mode,track)))
        summary[group] = dict(counts)
        print(json.dumps({group:dict(counts)}),flush=True)
    if a.complete_primary:
        for cap in (25,50,100):
            for h in (300,600,900,1800):
                check(len(groups[cap,h,"segment_resume_same_run_epoch","discrete_snapshot"]) == 53,
                      "Primary run not complete")
    if a.complete_cap:
        check(a.cap in (25,50,100) and len(groups) == 16 and all(len(p) == 53 for p in groups.values()),
              "Cap run is incomplete on at least one setting")
    if a.complete_all:
        check(len(groups) == 48 and all(len(p) == 53 for p in groups.values()), "All-mode run not complete")
    print(json.dumps({"groups":len(summary),"aggregate":dict(sum((Counter(x) for x in summary.values()),Counter()))}))


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 1024
        main()