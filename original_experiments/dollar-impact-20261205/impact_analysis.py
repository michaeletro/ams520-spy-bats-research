"""Add a decaying buy-pressure cost to the previously qualified execution tapes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
from math import fsum, inf, isclose
import os
from pathlib import Path
import sys

import numpy as np

from risk import cvar_intervals, weighted_risk

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "dollar-models-20261205"
BASE = ROOT.parent / "dollar-size-stress-20261205"
sys.path.insert(0, str(Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[2]))/'research/liquidity_aware_hedging'))
from orderbook.purchasing_inference import exact_cluster_signflip, holm_adjust

TIERS = (1000, 10000, 100000, 1000000)
CUTOFFS = (300, 600, 900, 1800)
TAUS = (5, 30, 120)
GRID = (0., .0001, .0003, .001, .003, .005, .01, .02, .03, .05, .08, .1, .12, .15, .2, .3, 1.)
BENCH = "fastest_feasible"
POLICIES = ("twap", "power_no_slopes", "power_slopes", "power_slope_changes",
            "flex_no_slopes", "flex_slopes", "flex_slope_changes")
MARKS = ("own_deadline", "common_30_minute")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return r["dollars"], r["deadline_seconds"], r["program_id"], r["policy"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def match(actual, expected):
    return isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-7)


def load_tier(tier):
    path = ROOT / f"fill-tapes-{tier}.jsonl.gz"
    original = STUDY / f"replay-outcomes-{tier}.jsonl"
    manifest = json.loads((STUDY / "comparison/comparison_manifest.json").read_text())
    assert digest(original) == manifest["comparison_inputs"][original.name]
    expected = {key(r): r for r in map(json.loads, original.read_text().splitlines())}
    tapes = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            tape = json.loads(line)
            ident = key(tape)
            assert ident not in tapes
            r = expected[ident]
            assert r["admissible"]
            for name in ("completed", "filled_children", "qualified_deadline_mark", "marked_loss_bp",
                         "executed_bp", "arrival_notional", "capital_limit"):
                value, reference = tape[name], r[name]
                assert value == reference or (
                    isinstance(value, float) and isinstance(reference, float) and match(value, reference)
                ), (ident, name, value, reference)
            fills = tape["fills"]
            assert len(fills) == r["filled_children"]
            assert match(fsum(float(fill[1]) for fill in fills), r["shares_filled"])
            assert match(fsum(float(fill[3]) for fill in fills), r["spend"])
            assert r["spend"] <= r["capital_limit"]
            tapes[ident] = (r, fills)
    assert set(tapes) == set(expected) and len(tapes) == 1696
    return tapes, digest(path)


def load_depths():
    """Optional all-visible-ask denominator supplied by the tape builder."""
    path = ROOT / "qualified-observed-depth.jsonl.gz"
    if not path.exists():
        return {}, None
    with gzip.open(path, "rt") as f:
        depths = {(r["program_id"], elapsed, session): (depth10, depth3)
                  for r in map(json.loads, f)
                  for elapsed, session, depth10, depth3 in r["depths"]}
    expected = json.loads((ROOT / "depth-normalizer-manifest.json").read_text())
    assert len(depths) == expected["qualified_rows"] and digest(path) == expected["sha256"]
    return depths, expected["sha256"]


def loadings(fills, program_id, arrival, depths):
    """Lagged pressure at each fill, increasing only after a positive own buy."""
    last = 0.
    tau = np.asarray(TAUS, dtype=float)
    modes = ("top3", "top10") if depths else ("top3",)
    level = np.zeros((len(modes), len(tau)))
    cost = np.zeros_like(level)
    for fill in fills:
        elapsed, q, depth, cash, session = fill[:5]
        elapsed, q, depth, cash = map(float, (elapsed, q, depth, cash))
        assert elapsed > last and elapsed.is_integer() and q > 0 and depth > 0 and cash > 0
        level *= np.exp2((last - elapsed) / tau)
        # Multiply a price premium in bp by this child's fraction of arrival notional.
        cost += (cash / arrival) * level
        if depths:
            depth10, depth3 = depths[(program_id, int(elapsed), str(session))]
            assert match(depth, depth3)
            d = np.array([depth, depth10])
        else:
            d = np.array([depth])
        assert np.all(d >= depth - 1e-10)
        level += (100. * q / d)[:, None]
        last = elapsed
    return {(mode, t): float(cost[i, j]) for i, mode in enumerate(modes) for j, t in enumerate(TAUS)}


def equal_dates(rows):
    days = [r["day"] for r in rows]
    ns = Counter(days)
    return np.array([1 / (len(ns) * ns[d]) for d in days]), days


def cash_cap(row, slope):
    room_bp = (row["capital_limit"] - row["spend"]) * 10000. / row["arrival_notional"]
    return max(0., room_bp) / slope if slope > 0 else inf


def mean_crossover(delta, gap, limit):
    if delta < -1e-10:
        return 0., "cheaper_at_zero"
    if gap <= 1e-12:
        return None, "no_positive_crossing"
    root = max(0., delta) / gap
    return root, "within_cash_limit" if root < limit else "at_or_beyond_cash_limit"


def cheaper_interval(base, slope, limit):
    """Strictly cheaper except at an interior tie endpoint."""
    tolerance = 1e-12
    if abs(slope) <= tolerance:
        return (0., limit) if base < -tolerance else (None, None)
    root = -base / slope
    if slope < 0 and max(0., root) < limit:
        return max(0., root), limit
    if slope > 0 and base < -tolerance:
        return 0., min(root, limit)
    return None, None


def paired_test(delta, days, weights):
    if len(set(days)) < 2:
        return None
    return exact_cluster_signflip(delta, days, weights=weights)["conditional_p_value"]


def marked_base(row, mark_id, marks):
    midpoint = marks[row["program_id"]][str(mark_id)]
    assert midpoint is not None
    return row["executed_bp"] + (1. - row["completion_fraction"]) * 10000. * (midpoint / row["arrival_midpoint"] - 1.)


def finite_or_none(x):
    return x if np.isfinite(x) else None


def analyze(tapes, top_depth, marks, common, output):
    paired, tails, sensitivity, cases = output
    modes = ("top3", "top10") if top_depth else ("top3",)
    slopes = {}
    for ident, (r, fills) in tapes.items():
        assert not fills or float(fills[-1][0]) <= r["deadline_seconds"]
        values = loadings(fills, r["program_id"], r["arrival_notional"], top_depth)
        slopes[ident] = values
        for (depth, half_life), loading in values.items():
            cases.append(dict(dollars=r["dollars"], deadline_minutes=r["deadline_seconds"]//60,
                              program_id=r["program_id"], policy=r["policy"], depth=depth,
                              half_life_s=half_life, completed=r["completed"], children=r["filled_children"],
                              extra_cost_bp_per_coefficient=loading, max_coefficient_under_cash=finite_or_none(cash_cap(r, loading))))

    tier = next(iter(tapes))[0]
    start_ids = sorted({k[2] for k in tapes})
    assert len(start_ids) == 53
    for cutoff, policy, depth, tau in product(CUTOFFS, POLICIES, modes, TAUS):
        p = {pid: tapes[tier, cutoff, pid, policy][0] for pid in start_ids}
        f = {pid: tapes[tier, cutoff, pid, BENCH][0] for pid in start_ids}
        p_s = {pid: slopes[tier, cutoff, pid, policy][depth, tau] for pid in start_ids}
        f_s = {pid: slopes[tier, cutoff, pid, BENCH][depth, tau] for pid in start_ids}
        cap = {pid: min(cash_cap(p[pid], p_s[pid]), cash_cap(f[pid], f_s[pid])) for pid in start_ids}
        done = [pid for pid in start_ids if p[pid]["completed"] and f[pid]["completed"]]
        identity = dict(dollars=tier, deadline_minutes=cutoff//60, policy=policy, reference=BENCH,
                        depth=depth, half_life_s=tau)
        limit = min(cap[pid] for pid in done) if done else 0.
        weights, days = equal_dates([p[pid] for pid in done])
        ds = np.array([p[pid]["executed_bp"] - f[pid]["executed_bp"] for pid in done])
        ls = np.array([p_s[pid] - f_s[pid] for pid in done])
        baseline = float(weights @ ds) if done else None
        slope = float(weights @ ls) if done else None
        root, status = mean_crossover(baseline, -slope, limit) if done else (None, "no_joint_completions")
        lower, upper = cheaper_interval(baseline, slope, limit) if done else (None, None)
        pb = np.array([p[pid]["executed_bp"] for pid in done])
        fb = np.array([f[pid]["executed_bp"] for pid in done])
        pl = np.array([p_s[pid] for pid in done])
        fl = np.array([f_s[pid] for pid in done])
        same_count = sum(p[r]["completed"] for r in start_ids)
        fastest_count = sum(f[r]["completed"] for r in start_ids)
        paired.append(dict(**identity, paired_completions=len(done), paired_dates=len(set(days)),
                           compared_policy_completed=same_count, fastest_completed=fastest_count,
                           baseline_cost_delta_bp=baseline, pressure_delta_bp_per_coefficient=slope,
                           paced_cheaper_start_coefficient=root, crossing_status=status,
                           cheaper_interval_start_under_cash=lower,
                           cheaper_interval_end_under_cash=finite_or_none(upper) if upper is not None else None,
                           at_crossing_extra_paced_bp=(float(weights @ pl) * root) if root is not None else None,
                           at_crossing_extra_fastest_bp=(float(weights @ fl) * root) if root is not None else None,
                           max_coefficient_under_cash=finite_or_none(limit), base_paired_p=paired_test(ds, days, weights)))
        for pressure in GRID:
            valid = pressure <= limit and bool(done)
            sensitivity.append(dict(**identity, outcome="matched_completed", coefficient_bp=pressure,
                                    starts=len(done), dates=len(set(days)), cash_valid_entire_cohort=valid,
                                    affordable_pairs=sum(pressure <= cap[pid] for pid in done),
                                    paced_original_completions_still_affordable=sum(p[pid]["completed"] and pressure <= cash_cap(p[pid], p_s[pid]) for pid in start_ids),
                                    fastest_original_completions_still_affordable=sum(f[pid]["completed"] and pressure <= cash_cap(f[pid], f_s[pid]) for pid in start_ids),
                                    paced_mean_bp=float(weights @ (pb + pressure * pl)) if valid else None,
                                    fastest_mean_bp=float(weights @ (fb + pressure * fl)) if valid else None,
                                    mean_delta_bp=float(weights @ (ds + pressure * ls)) if valid else None,
                                    paced_var95_bp=None, fastest_var95_bp=None, paced_cvar95_bp=None,
                                    fastest_cvar95_bp=None, cvar_delta_bp=None,
                                    paired_mean_p=paired_test(ds + pressure * ls, days, weights) if valid else None))
        pc = np.array([p_s[pid] for pid in common])
        fc = np.array([f_s[pid] for pid in common])
        limit = min(cap[pid] for pid in common)
        # A fully unexposed cohort has constant CVaR, so one finite interval
        # suffices to display its rank over the stress grid.
        ceiling = limit if np.isfinite(limit) else max(GRID)
        w, dates = equal_dates([p[pid] for pid in common])
        for mark in MARKS:
            mark_t = cutoff if mark == "own_deadline" else 1800
            p0 = np.array([marked_base(p[pid], mark_t, marks) for pid in common])
            f0 = np.array([marked_base(f[pid], mark_t, marks) for pid in common])
            if mark == "own_deadline":
                assert all(match(x, p[pid]["marked_loss_bp"]) for x, pid in zip(p0, common, strict=True))
                assert all(match(x, f[pid]["marked_loss_bp"]) for x, pid in zip(f0, common, strict=True))
            intervals = cvar_intervals(p0, pc, f0, fc, w, ceiling) if ceiling > 0 else []
            p_base, f_base = weighted_risk(p0, w), weighted_risk(f0, w)
            mean_root, mean_status = mean_crossover(float(w @ (p0-f0)), float(w @ (fc-pc)), limit)
            mean_low, mean_high = cheaper_interval(float(w @ (p0-f0)), float(w @ (pc-fc)), limit)
            tails.append(dict(**identity, mark=mark, common_starts=len(common), dates=len(set(dates)),
                              baseline_cvar_delta_bp=p_base[2]-f_base[2],
                              mean_crossing_coefficient=mean_root, mean_crossing_status=mean_status,
                              mean_cheaper_interval_start_under_cash=mean_low,
                              mean_cheaper_interval_end_under_cash=finite_or_none(mean_high) if mean_high is not None else None,
                              cvar_first_cheaper_coefficient=intervals[0][0] if intervals else None,
                              cvar_cheaper_intervals=json.dumps(intervals),
                              max_coefficient_under_cash=finite_or_none(limit), evaluated_through_coefficient=ceiling))
            for pressure in GRID:
                valid = pressure <= limit
                pval, fval = p0 + pressure * pc, f0 + pressure * fc
                prisk = weighted_risk(pval, w) if valid else (None, None, None)
                frisk = weighted_risk(fval, w) if valid else (None, None, None)
                sensitivity.append(dict(**identity, outcome=mark, coefficient_bp=pressure, starts=len(common),
                                        dates=len(set(dates)), cash_valid_entire_cohort=valid,
                                        affordable_pairs=sum(pressure <= cap[pid] for pid in common),
                                        paced_original_completions_still_affordable=sum(p[pid]["completed"] and pressure <= cash_cap(p[pid], p_s[pid]) for pid in start_ids),
                                        fastest_original_completions_still_affordable=sum(f[pid]["completed"] and pressure <= cash_cap(f[pid], f_s[pid]) for pid in start_ids),
                                        paced_mean_bp=prisk[0], fastest_mean_bp=frisk[0],
                                        mean_delta_bp=prisk[0]-frisk[0] if valid else None,
                                        paced_var95_bp=prisk[1], fastest_var95_bp=frisk[1],
                                        paced_cvar95_bp=prisk[2], fastest_cvar95_bp=frisk[2],
                                        cvar_delta_bp=prisk[2]-frisk[2] if valid else None,
                                        paired_mean_p=paired_test(pval-fval, dates, w) if valid else None))


def adjust(rows):
    adjusted = holm_adjust([r["paired_mean_p"] if r["paired_mean_p"] is not None else np.nan for r in rows])
    for row, value in zip(rows, adjusted, strict=True):
        row["paired_mean_holm_p"] = finite_or_none(float(value))


def main():
    parser = ArgumentParser()
    parser.add_argument("--tiers", nargs="+", type=int, choices=TIERS, default=TIERS)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    marks = json.loads((BASE / "dollar_terminal_marks.json").read_text())
    common = sorted(pid for pid, values in marks.items() if all(values[str(t)] is not None for t in CUTOFFS))
    assert len(common) == 39 and len(marks) == 53
    assert digest(BASE / "dollar_terminal_marks.json") == "bc86db0feff3423706f9a9f2a36bc7111d9b1d93faf046831ed64e9940535b21"
    excluded = STUDY / "replay-outcomes-10000000.jsonl"
    seal = json.loads((STUDY / "comparison/comparison_manifest.json").read_text())
    assert digest(excluded) == seal["comparison_inputs"][excluded.name]
    excluded_rows = [json.loads(line) for line in excluded.read_text().splitlines()]
    assert len(excluded_rows) == 53 * 4 * 8 and not any(r["admissible"] for r in excluded_rows)
    depths, depth_hash = load_depths()
    assert depths, "The matched top-10-depth sensitivity requires qualified depth data"
    paired, tails, sensitivity, cases = [], [], [], []
    tape_hashes = {}
    for tier in args.tiers:
        tapes, tape_hashes[tier] = load_tier(tier)
        analyze(tapes, depths, marks, common, (paired, tails, sensitivity, cases))
    adjust(sensitivity)
    assert len(paired) == len(args.tiers) * len(CUTOFFS) * len(POLICIES) * len(TAUS) * 2
    assert len(tails) == len(paired) * len(MARKS)
    assert len(sensitivity) == (len(paired) + len(tails)) * len(GRID)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in zip(("matched_completed_crossovers.csv", "marked_crossovers.csv", "sensitivity_grid.csv",
                           "case_pressure_loadings.csv"), (paired, tails, sensitivity, cases), strict=True):
        write_csv(args.output / name, data)
    (args.output / "manifest.json").write_text(json.dumps(dict(
        target_tiers=list(args.tiers), depth_modes=["top3", "top10"] if depths else ["top3"],
        deadlines_seconds=CUTOFFS, half_lives_seconds=TAUS, grid_coefficients_bp=GRID,
        tape_sha256=tape_hashes, depth10_sha256=depth_hash,
        baseline_marks_sha256=digest(BASE / "dollar_terminal_marks.json"), common_marked_starts=len(common),
        analysis_script_sha256=digest(Path(__file__)), risk_script_sha256=digest(ROOT / "risk.py"),
        excluded_target=dict(dollars=10000000, original_starts=53, eligible_starts=0, original_replay_sha256=digest(excluded)),
        case_loading_rows=len(cases), sensitivity_rows=len(sensitivity),
        onset="pressure enters the next buy; observed terminal marks do not include modeled pressure",
        policy="reprice unchanged original fill tapes; report only if all compared paths still fit original cash budget",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()






