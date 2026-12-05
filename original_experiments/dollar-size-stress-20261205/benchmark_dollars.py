from pathlib import Path
import json
import math
import multiprocessing as mp
import os
import sys
import csv
import gzip
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "minute-deadline-purchasing-20261115"))
from minute_study_support import source_cohort
from orderbook.daily_gap_purchasing import _capacity, _true, NS
from orderbook.long_deadline_purchasing import _consume_long_finite, _guard_long_precision, _paced_quantity
from orderbook.minute_deadline_purchasing import minute_source_opportunities
from orderbook.portfolio_acquisition import AcquisitionConfig, VisibleLiquidityLedger, parse_ask_ladder

D = Decimal
TIERS = (1000, 10000, 100000, 1000000, 10000000)
DEADLINES = (300, 600, 900, 1800)
POLICIES = ("fastest_feasible", "twap")
MODE = "segment_resume_same_run_epoch"
CFG = AcquisitionConfig().validate()
POLICY_CONFIG = {"max_child": D(str(CFG.max_child_quantity)), "depth_fraction": D(str(CFG.max_depth_fraction)), "budget_multiple": D(1) + D(str(CFG.budget_buffer_bps))/D(10000)}
OUT = Path(__file__).resolve().parent

def replay(start, eligible, terminal, quantity, deadline, policy):
    with localcontext() as arithmetic:
        arithmetic.prec = 1024
        arithmetic.rounding = ROUND_HALF_EVEN
        mid0 = D(start["midpoint"])
        cap = POLICY_CONFIG["max_child"]
        depth_frac = POLICY_CONFIG["depth_fraction"]
        budget = quantity * mid0 * POLICY_CONFIG["budget_multiple"]
        remaining = quantity
        spent = D(0)
        timing = D(0)
        spread = D(0)
        walking = D(0)
        ledger = VisibleLiquidityLedger()
        pending = None
        fill_count = 0
        start_ns = int(start["decision_ns"])
        for row in eligible:
            if remaining == 0:
                break
            now = int(row["decision_ns"])
            row_mid = D(row["midpoint"])
            parsed = parse_ask_ladder(row["ask_ladder_json"])
            _guard_long_precision(remaining, spent, mid0, budget,
                                  *(v for pair in parsed for v in pair),
                                  *ledger.available.values(), *ledger.observed.values())
            ledger.update(row["ask_ladder_json"])
            if pending is not None:
                request, origin = pending
                legal = (
                    now == int(origin["decision_ns"]) + NS
                    and all(row[k] == origin[k] for k in ("session_id", "generation", "epoch", "episode_id"))
                    and _true(row["source_continuous_from_previous_row"])
                    and row["source_previous_grid_id"] == origin["grid_id"]
                )
                pending = None
                if legal:
                    best = parsed[0][0]
                    take = min(remaining, cap, ledger.observed_depth() * depth_frac,
                               ledger.available_depth(), request)
                    if take > 0:
                        fill = _consume_long_finite(ledger, take, budget - spent, 0, 0)
                        filled = fill["quantity"]
                        remaining -= filled
                        spent += fill["total_cash"]
                        timing += filled * (row_mid - mid0)
                        spread += filled * (best - row_mid)
                        walking += fill["notional"] - filled * best
                        fill_count += filled > 0
            if remaining == 0 or now == start_ns + deadline * NS:
                continue
            max_child = min(remaining, cap, ledger.observed_depth() * depth_frac, ledger.available_depth())
            slots = (deadline * NS - (now - start_ns)) // NS
            desired = max_child if policy == "fastest_feasible" else min(max_child, _paced_quantity(remaining, slots, deadline))
            if desired > 0:
                pending = (desired, row)
        execution = spent - (quantity - remaining) * mid0
        assert remaining >= 0 and spent <= budget and abs(execution - (timing + spread + walking)) < D("1e-8")
        opportunity = remaining * (D(terminal["midpoint"]) - mid0) if terminal else None
        ratio = D(10000) / (mid0 * quantity)
        return dict(
            arrival_notional=float(mid0 * quantity), capital_limit=float(budget), spend=float(spent),
            shares_filled=float(quantity - remaining), completion_fraction=float((quantity - remaining) / quantity),
            completed=remaining == 0, marked_loss_bp=float((execution + opportunity) * ratio) if opportunity is not None else None,
            executed_bp=float(execution * ratio), walking_bp=float(walking * ratio),
            spread_bp=float(spread * ratio), timing_bp=float(timing * ratio),
            qualified_deadline_mark=terminal is not None, filled_children=fill_count,
        )

def declared_reference():
    path = ROOT / "minute-deadline-purchasing-20261115/inference/Q200/all_started_cases.csv.gz"
    with gzip.open(path, "rt") as f:
        return {
            (r["program_id"], int(r["deadline_seconds"]), r["policy"]): r
            for r in csv.DictReader(f)
            if r["operational_mode"] == MODE and r["track"] == "discrete_snapshot" and r["policy"] in POLICIES
            and float(r["risk_bps"]) == float(r["fee_per_child"]) == 0
        }

REFERENCE = {}

def run_task(task):
    program, deadline, parity = task
    origin = program["rows"][0]
    mid = D(origin["midpoint"])
    program_id = program["metadata"]["program_id"]
    scan = minute_source_opportunities(program, deadline, MODE)
    terminal = scan["actual_terminal_row"]
    eligible = scan["eligible_current_rows"] + ([terminal] if terminal else [])
    rows = []
    for tier in ((None,) if parity else TIERS):
        quantity = D(200) if parity else (D(tier) / mid).quantize(D("0.000000000001"), rounding=ROUND_FLOOR)
        admissible = quantity > 0 and _capacity(origin, quantity)
        for policy in POLICIES:
            identity = dict(program_id=program_id, day=origin["day"], deadline_seconds=deadline,
                            policy=policy, dollars=tier, conditional_target_shares=float(quantity), exact_target_units=str(quantity),
                            arrival_midpoint=float(mid), admissible=admissible)
            result = replay(origin, eligible, terminal, quantity, deadline, policy) if admissible else {}
            if parity:
                assert admissible
                r = REFERENCE[(program_id, deadline, policy)]
                for key, k in (("spend", "research_cash_spent"), ("shares_filled", "executed_quantity"),
                               ("walking_bp", "walking_bps"), ("timing_bp", "timing_bps"),
                               ("spread_bp", "spread_bps"), ("executed_bp", "executed_shortfall_bps"),
                               ("marked_loss_bp", "marked_shortfall_bps")):
                    a, b = result[key], r[k]
                    if a is None:
                        assert not b or math.isnan(float(b)), (program_id, policy, key, a,b)
                    else:
                        assert b and math.isclose(a, float(b), abs_tol=1e-10, rel_tol=1e-12), (program_id, policy, key, a,b)
                assert result["completed"] == (r["completed"] == "True")
            rows.append({**identity, **result})
    return rows

def write_outcomes(name, batches):
    with (OUT / name).open("w") as output:
        for rows in batches:
            for row in rows:
                output.write(json.dumps(row, allow_nan=False)+"\n")

def main():
    global REFERENCE
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", default=6, type=int)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--quick-parity", action="store_true")
    args = parser.parse_args()
    REFERENCE = declared_reference()
    assert len(REFERENCE) == 53 * 4 * 2
    _, cohort = source_cohort()
    programs = cohort["programs"]
    if args.quick_parity:
        ps = [(p, 300, True) for i, p in enumerate(programs) if i % 6 == 0]
    else:
        ps = [(p, t, args.parity) for p in programs for t in DEADLINES]
    with mp.get_context("fork").Pool(args.workers) as pool:
        write_outcomes("benchmark-parity.jsonl" if args.parity or args.quick_parity else "benchmark-outcomes.jsonl",
                       pool.imap(run_task, ps))
    print(f"Completed {len(ps)} benchmark paths × {len(POLICIES)} policies"
          f"{'' if args.parity or args.quick_parity else ' × 5 dollar tiers'}.")

if __name__ == "__main__":
    main()

