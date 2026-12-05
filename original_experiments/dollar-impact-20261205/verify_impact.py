"""Independent checks on price-pressure recurrences and ranking crossings."""

from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import random

import numpy as np


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "dollar-size-stress-20261205"
RNG = random.Random(485462)
RESULTS = ROOT / "results"


def compressed_rows(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def csv_rows(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def key(r):
    return int(r["dollars"]), int(r["deadline_minutes"]), r["policy"], r["program_id"]


def load_tapes(tiers):
    indexed = {}
    for tier in tiers:
        for r in compressed_rows(ROOT / f"fill-tapes-{tier}.jsonl.gz"):
            ident = tier, r["deadline_seconds"] // 60, r["policy"], r["program_id"]
            assert ident not in indexed
            indexed[ident] = r
    return indexed


def independently_calculate_depth_loadings(case, observed):
    # Direct lagged-pair sum, independent of the production recurrence.
    tape = case["fills"]
    exact = {}
    if not tape:
        return {(depth, tau): 0. for depth in ("top3", "top10") for tau in (5, 30, 120)}
    times, quantities, depth3, cash, sessions = zip(*tape)
    lag = np.subtract.outer(times, times)
    depths = {
        "top3": np.asarray(depth3),
        "top10": np.asarray([observed[(case["program_id"], t, s)] for t, s in zip(times, sessions)]),
    }
    for tau in (5, 30, 120):
        kernel = np.where(lag > 0, 2.0 ** (-np.maximum(lag, 0) / tau), 0.)
        for mode, depth in depths.items():
            rate = 100 * np.asarray(quantities) / depth
            exact[mode, tau] = float(np.dot(cash, kernel @ rate) / case["arrival_notional"])
    return exact


def cvar_rockafellar(losses, weights, alpha=.95):
    # If x is a weighted VaR, this equals the standard upper-tail mean.
    # Minimizing over all atoms finds the same CVaR without sorting.
    exceedance = np.maximum(np.subtract.outer(losses, losses), 0)
    return np.min(losses + weights @ exceedance / (1 - alpha))


def compare_tail_all(tails, indexed, loadings, common, marks):
    compared = 0
    dates = Counter(pid.split(":")[0] for pid in common)
    weights = np.array([1 / (len(dates) * dates[pid.split(":")[0]]) for pid in common])
    for row in tails:
        tier, minutes = int(row["dollars"]), int(row["deadline_minutes"])
        mark = str(1800 if row["mark"] == "common_30_minute" else minutes * 60)
        depth, tau = row["depth"], int(row["half_life_s"])
        policies = row["policy"], row["reference"]
        budget_ceiling = float(row["evaluated_through_coefficient"])
        intervals = json.loads(row["cvar_cheaper_intervals"])
        costs = np.array([
            [indexed[tier, minutes, policy, p]["executed_bp"]
             + (1 - indexed[tier, minutes, policy, p]["completion_fraction"])
             * 10_000 * (marks[p][mark] / indexed[tier, minutes, policy, p]["arrival_midpoint"] - 1)
             for p in common] for policy in policies])
        slopes = np.array([
            [loadings[(tier, minutes, policy, p), depth, tau] for p in common]
            for policy in policies])
        for point in (0., budget_ceiling * 0.59, budget_ceiling * 0.83):
            paced, fast = map(lambda x: cvar_rockafellar(x, weights), costs + point * slopes)
            if abs(paced - fast) > 1e-9:
                assert (paced < fast) == any(lo <= point <= hi for lo, hi in intervals), row
            compared += 1
        for lo, hi in intervals:
            for root in (lo, hi):
                if 0 < root < budget_ceiling:
                    paced, fast = map(lambda x: cvar_rockafellar(x, weights), costs + root * slopes)
                    assert math.isclose(paced, fast, abs_tol=1e-8), (root, row)
                    compared += 1
    return compared


def main():
    marks = json.loads((BASELINE / "dollar_terminal_marks.json").read_text())
    common = sorted(pid for pid, t in marks.items() if all(x is not None for x in t.values()))
    assert len(common) == 39
    observed = {(r["program_id"], t, sid): d10
                for r in compressed_rows(ROOT / "qualified-observed-depth.jsonl.gz")
                for t, sid, d10, d3 in r["depths"]}
    raw_loadings = csv_rows("case_pressure_loadings.csv")
    loadings = {(key(r), r["depth"], int(r["half_life_s"])): float(r["extra_cost_bp_per_coefficient"])
                for r in raw_loadings}
    assert len(loadings) == len(raw_loadings)
    tails = csv_rows("marked_crossovers.csv")
    tiers = sorted({int(r["dollars"]) for r in tails})
    indexed = load_tapes(tiers)
    checked = 0
    for tier in tiers:
        for policy in ("twap", "fastest_feasible", "power_slope_changes", "flex_no_slopes"):
            candidates = [k for k in indexed if k[0] == tier and k[2] == policy]
            for k in RNG.sample(candidates, k=5):
                truth = independently_calculate_depth_loadings(indexed[k], observed)
                for (depth, tau), loading in truth.items():
                    assert math.isclose(loading, loadings[k, depth, tau], abs_tol=1e-9), k
                    checked += 1
    tail_checks = compare_tail_all(tails, indexed, loadings, common, marks)
    report = dict(status="passed", checked_loadings=checked,
                  crossing_and_tail_points=tail_checks, marked_comparisons=len(tails),
                  common_starts=39, tiers=tiers,
                  independent_tail_method="finite Rockafellar-Uryasev minimization over loss atoms")
    print(json.dumps(report))


if __name__ == "__main__":
    main()


