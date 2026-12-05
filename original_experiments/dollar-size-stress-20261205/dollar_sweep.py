"""Conditional dollar-sized static SPY/BATS sweep on sealed historical books."""
from csv import DictReader
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

RESEARCH = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "research/liquidity_aware_hedging"))
from orderbook.daily_gap_data import DailyMatrixDataset
from orderbook.minute_source import minute_point_qualified
from orderbook.portfolio_acquisition import parse_ask_ladder

DATA = RESEARCH / "daily-snapshot-matrix-20261115/exports"
MANIFEST = "6087d1fd1ce0d12b329c26ad496c15afe273347f712e8a01825869ff5ace04f3"
PROGRAMS = RESEARCH / "minute-deadline-purchasing-20261115/simulations/Q200/programs.csv"
OUT = Path(__file__).resolve().parent
TARGETS = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
SHARES_PER_UNIT = 1

def load():
    dataset = DailyMatrixDataset(DATA, expected_manifest_sha256=MANIFEST)
    with PROGRAMS.open(newline="") as stream:
        anchor_ids = {r["start_grid_id"] for r in DictReader(stream)}
    assert len(anchor_ids) == 53
    items = []
    for day, frame in dataset.iter_days():
        for row in frame.to_dict("records"):
            if not minute_point_qualified(row):
                continue
            ladder = parse_ask_ladder(row["ask_ladder_json"])
            if len(ladder) != 10:
                raise ValueError("Qualified book lacks ten preserved prices")
            mid = Decimal(str(row["midpoint"]))
            if mid <= 0 or mid >= ladder[0][0]:
                raise ValueError("Invalid midpoint for the observed asks")
            items.append((day, str(row["grid_id"]), mid, ladder))
    assert anchor_ids.issubset({item[1] for item in items})
    return anchor_ids, items

def sweep(mid, ladder, target):
    # Target notional valued at the contemporaneous midpoint. Fractional shares
    # model quantity sensitivity for precise alignment, not exchange routing.
    q = Decimal(target) / mid
    left, attained, paid, levels, last = q, Decimal(0), Decimal(0), 0, None
    touch = ladder[0][0]
    total_depth = sum(size * SHARES_PER_UNIT for _, size in ladder)
    for ask, size in ladder:
        take = min(left, size * SHARES_PER_UNIT)
        if take > 0:
            attained += take
            paid += ask * take
            left -= take
            levels += 1
            last = ask
        if not left:
            break
    full = left == 0
    cost = paid - attained * mid
    walking = max(Decimal(0), paid - attained * touch)
    return {
        "arrival_price": float(mid),
        "conditional_target_shares": float(q),
        "displayed_depth_notional": float(total_depth * mid),
        "covered_pct": float(100 * attained / q),
        "full_visible_sweep": full,
        "levels_consumed_within_archive": levels,
        "average_concession_bp": float(cost / (attained * mid) * 10000) if full else None,
        "walking_bp_above_best_ask": float(walking / (attained * mid) * 10000) if full else None,
        "last_level_bp_above_best_ask": float((last - touch) / mid * 10000) if full else None,
        "concession_dollars": float(cost) if full else None,
    }

def weighted_quantile(values, weights, q):
    idx = np.argsort(values)
    end = np.searchsorted(np.cumsum(weights[idx]), q * weights.sum())
    return values[idx[min(end, len(idx)-1)]]

def weighted_tail(values, weights, alpha=0.95):
    idx = np.argsort(values)[::-1]
    w = weights[idx] / weights.sum()
    used = np.minimum(w, np.maximum(0., 1 - alpha - (np.cumsum(w) - w)))
    return float(np.dot(used, values[idx]) / (1 - alpha)), int(np.count_nonzero(used > 1e-12))

def summarize(frame):
    rows = []
    for (sample, target), group in frame.groupby(["sample", "target_usd"], sort=False):
        full = group[group.full_visible_sweep]
        w = 1 / group.groupby("day").day.transform("size").to_numpy()
        v = full.average_concession_bp.to_numpy()
        ww = 1 / full.groupby("day").day.transform("size").to_numpy()
        cv, count = weighted_tail(v, ww) if len(full) else (None, None)
        rows.append({
            "sample": sample, "target_usd": target, "starts": len(group),
            "dates": group.day.nunique(), "median_conditional_shares": group.conditional_target_shares.median(),
            "full_book_count": len(full), "full_book_dates": full.day.nunique(),
            "full_book_pct_raw": 100 * len(full) / len(group),
            "full_book_pct_equal_date": 100 * np.average(group.full_visible_sweep, weights=w),
            "median_displayed_coverage_pct_equal_date": weighted_quantile(group.covered_pct.to_numpy(), w, .5),
            "median_depth_notional_equal_date": weighted_quantile(group.displayed_depth_notional.to_numpy(), w, .5),
            "median_concession_bp_when_full": weighted_quantile(v, ww, .5) if len(v) else None,
            "cvar95_concession_bp_when_full": cv, "cvar95_tail_observation_count": count,
            "median_walking_bp_when_full": weighted_quantile(full.walking_bp_above_best_ask.to_numpy(), ww, .5) if len(v) else None,
            "median_terminal_ask_move_bp_when_full": weighted_quantile(full.last_level_bp_above_best_ask.to_numpy(), ww, .5) if len(v) else None,
            "pct_full_walked_multiple_levels": 100 * np.average(full.levels_consumed_within_archive > 1, weights=ww) if len(v) else None,
            "median_dollar_concession_when_full": weighted_quantile(full.concession_dollars.to_numpy(), ww, .5) if len(v) else None,
        })
    return pd.DataFrame(rows)

def main():
    ids, items = load()
    records, anchors = [], []
    for day, gid, mid, ladder in items:
        for target in TARGETS:
            evidence = {"day": day, "target_usd": target, **sweep(mid, ladder, target)}
            records.append({"sample": "qualified_snapshots", **evidence})
            if gid in ids:
                anchors.append({"sample": "original_53_starts", **evidence})
    data = pd.DataFrame(anchors + records)
    summary = summarize(data)
    summary.to_csv(OUT / "dollar_sweep_summary.csv", index=False, float_format="%.9f")
    summarize(pd.DataFrame(anchors)).to_csv(OUT / "dollar_sweep_53_starts.csv", index=False, float_format="%.9f")
    (OUT / "dollar_sweep_manifest.json").write_text(json.dumps({
        "source_manifest_sha256": MANIFEST, "original_start_grid_sha256": hashlib.sha256(PROGRAMS.read_bytes()).hexdigest(),
        "shares_per_reported_unit_assumed": SHARES_PER_UNIT,
        "research_notional_reference": "target at each snapshot midpoint; hypothetical fractional quantity",
        "spans": sorted({x[0] for x in items}), "original_starts": len(ids), "qualified_snapshots": len(items),
        "tail": "Static quote concession, conditional on full displayed coverage; equal date weight within eligible costs",
        "own_market_response": "not observed"
    }, indent=2) + "\n")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()

