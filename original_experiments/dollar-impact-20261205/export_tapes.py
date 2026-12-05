"""Observe verified child fills from the original frozen dollar replay."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DOLLAR = HERE.parent / "dollar-models-20261205"
sys.path.insert(0, str(DOLLAR))

import replay_runner as replay
from fit_dollars import load_fit, load_points, provider

TIERS = (1_000_000, 100_000, 10_000, 1_000)
VERIFY = replay.verify_fills
REFERENCE = {}
OBSERVED = {}


def key(row):
    return (row["dollars"], row["program_id"], row["deadline_seconds"], row["policy"])


@lru_cache(maxsize=8000)
def depth_top3(ladder):
    return float(sum(size for _, size in replay.parse_ask_ladder(ladder)[:3]))


def observe_verified_fills(result, originals, quantity, arrived):
    # Observe only after the original strict gate and per-fill replay audit pass.
    VERIFY(result, originals, quantity, arrived)
    outcome = result["outcome"]
    start_ns = int(outcome["start_ns"])
    deadline = outcome["deadline_seconds"]
    steps = []
    for child in result["fills"]:
        qty = child["filled_quantity"]
        if qty <= 0:
            continue
        source = originals[str(child["fill_grid_id"])]
        seconds, extra_ns = divmod(int(child["fill_ns"]) - start_ns, replay.NS)
        assert extra_ns == 0 and 0 < seconds <= deadline
        cash = child["research_notional"] + child["research_fee"]
        depth = depth_top3(source["ask_ladder_json"])
        assert math.isfinite(depth) and depth > 0 and cash > 0
        steps.append([seconds, qty, depth, cash, str(child["session_id"])])
    assert all(a[0] < b[0] for a, b in zip(steps, steps[1:]))
    assert math.isclose(sum(s[1] for s in steps), outcome["executed_quantity"], abs_tol=1e-9)
    assert math.isclose(math.fsum(s[3] for s in steps), outcome["research_cash_spent"], abs_tol=1e-8)
    fill_key = (outcome["program_id"], deadline, outcome["policy"])
    assert fill_key not in OBSERVED
    OBSERVED[fill_key] = steps


OUTCOME_FIELDS = (
    "conditional_target_shares", "exact_target_units", "arrival_midpoint", "admissible",
    "track", "operational_mode", "arrival_notional", "capital_limit", "spend",
    "shares_filled", "completion_fraction", "completed", "marked_loss_bp", "executed_bp",
    "walking_bp", "spread_bp", "timing_bp", "qualified_deadline_mark", "filled_children",
    "source_mark_grid_id", "start_us", "halt_reason", "expected_price_change_bps",
)


def run_task(task):
    index, tier = task
    replay.verify_fills = observe_verified_fills
    assert not OBSERVED
    output = []
    for row in replay.evaluate((index, None, tier, "learned")):
        k = key(row)
        frozen = REFERENCE[k]
        assert row["admissible"], k
        for field in OUTCOME_FIELDS:
            replay.same(row[field], frozen[field], (k, field))
        # Strict replay identity for provider timing and no-op/fallback behavior.
        for field in replay.DIAGNOSTICS:
            replay.same(row[field], frozen[field], (k, field))
        assert row["fallback_reasons"] == frozen["fallback_reasons"], k
        steps = OBSERVED.pop(k[1:])
        assert len(steps) == row["filled_children"], k
        output.append({**row, "fills": steps})
    assert not OBSERVED
    return tier, output


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def baseline(tier):
    name = f"replay-outcomes-{tier}"
    tape = DOLLAR / (name + ".jsonl")
    meta = json.loads((DOLLAR / (name + ".meta.json")).read_text())
    assert meta["replay_outcomes_sha256"] == digest(tape)
    assert meta["outcomes"] == 53 * 4 * 8
    assert meta["original_simulator_sha256"] == digest(Path(replay.engine.__file__))
    assert meta["specialized_optimizer_sha256"] == replay.optimizer_sha256
    with tape.open() as f:
        for line in f:
            row = json.loads(line)
            k = key(row)
            assert k not in REFERENCE
            REFERENCE[k] = row
    return meta["replay_outcomes_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--tier", type=int, choices=TIERS, nargs="+", default=TIERS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tiers = tuple(args.tier)
    assert len(set(tiers)) == len(tiers)
    started = time.monotonic()
    references = {tier: baseline(tier) for tier in tiers}
    replay.DOLLAR_PROVIDER_FACTORY = provider
    for tier in tiers:
        load_fit(tier)
    load_points()
    _, cohort = replay.source_cohort()
    replay.PROGRAMS.extend(cohort["programs"])
    indices = list(range(1, len(replay.PROGRAMS), 13) if args.smoke else range(len(replay.PROGRAMS)))
    assert len(replay.PROGRAMS) == 53 and len(replay.EMPIRICAL_DEADLINES) == 4
    for index in indices:
        program = replay.PROGRAMS[index]
        for seconds in replay.EMPIRICAL_DEADLINES:
            replay.DEADLINE_SCANS[index, seconds] = replay.minute_source_opportunities(program, seconds, replay.MODE)
    pending = [(index, tier) for tier in tiers for index in indices]
    print(f"{len(pending)} program-tier paths prepared in {time.monotonic()-started:.0f}s", flush=True)

    suffix = "-smoke" if args.smoke else ""
    paths = {tier: HERE / f"fill-tapes-{tier}{suffix}.jsonl.gz" for tier in tiers}
    temps = {tier: p.with_suffix(".tmp") for tier, p in paths.items()}
    count = Counter()
    child_count = Counter()
    audits = {}
    try:
        files = {tier: gzip.open(path, "wt", compresslevel=4) for tier, path in temps.items()}
        with mp.get_context("fork").Pool(args.workers) as pool:
            for tier, rows in pool.imap_unordered(run_task, pending):
                assert len(rows) == 4 * 8
                for sample in rows:
                    files[tier].write(json.dumps(sample, separators=(",", ":"), allow_nan=False) + "\n")
                    child_count[tier] += len(sample["fills"])
                count[tier] += 1
                if count[tier] % 10 == 0 or count[tier] == len(indices):
                    print(f"${tier}: {count[tier]}/{len(indices)} anchors at {time.monotonic()-started:.0f}s", flush=True)
                if count[tier] == len(indices):
                    files[tier].close()
                    temps[tier].replace(paths[tier])
                    audits[str(tier)] = {
                        "paths": count[tier], "cases": count[tier] * 4 * 8, "positive_fills": child_count[tier],
                        "file": paths[tier].name, "sha256": digest(paths[tier]), "sealed_zero_impact_sha256": references[tier],
                    }
    finally:
        for handle in files.values():
            handle.close()
    assert all(count[tier] == len(indices) for tier in tiers)
    manifest = {
        "status": "smoke_passed" if args.smoke else "complete",
        "tier_audits": audits,
        "elapsed_seconds": time.monotonic() - started,
        "qualified_only": True,
        "compared_zero_impact_fields": list(OUTCOME_FIELDS) + list(replay.DIAGNOSTICS) + ["fallback_reasons"],
        "fill_columns": ["elapsed_seconds", "filled_quantity", "observed_top3_ask_depth", "original_fill_cash", "session_id"],
        "fill_clock": "exact original monotonic elapsed seconds from program's qualified start",
        "depth_scope": "sum of first three original recorded ask levels at the qualified fill snapshot",
        "tape_order": "deterministic identity keys; paths written as workers finish",
        "frozen_runner_sha256": digest(DOLLAR / "replay_runner.py"),
        "frozen_replay_engine_sha256": digest(DOLLAR / "replay_engine.py"),
    }
    path = HERE / f"fill_tape_manifest{suffix}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(path, flush=True)


if __name__ == "__main__":
    main()
