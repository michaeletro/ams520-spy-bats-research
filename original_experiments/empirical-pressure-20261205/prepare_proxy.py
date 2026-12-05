"""Export the original-clock quote inputs for a historical pressure study."""
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "minute-deadline-purchasing-20261115"))

from minute_study_support import source_cohort


HORIZONS = (0, 1, 2, 5, 10, 15, 30, 60, 120)
LAGS = (1, 5, 10)
SECOND_NS = 1_000_000_000
GATES = ("valid", "static_usable", "snapshot_rth_eligible", "clock_qualified",
         "raw_watermarks_match", "timing_eligible")
IDENTITY = {"source": "ibkr_tws", "symbol": "SPY", "venue": "BATS", "contract_id": "756733",
            "quality": "two_sided_unverified"}
COLUMNS = [f"{side}_{kind}_{i:02d}" for side in ("bid", "ask")
           for kind, levels in (("price", (1,)), ("size", range(1, 4))) for i in levels]


def mask(series):
    assert not series.isna().any()
    return series.to_numpy(dtype=bool)


def int_clocks(frame, keys):
    return [frame[k].map(int).to_numpy(dtype=np.int64) for k in keys]


def bp(new, old):
    return (new / old - 1) * 10000


def build_events(day):
    """Keep all strict event edges and independently gate each response path."""
    n = len(day)
    points = np.logical_and.reduce([mask(day[c]) for c in GATES])
    for col, value in IDENTITY.items():
        points &= day[col].astype(str).eq(value).to_numpy()
    if n < 2:
        return pd.DataFrame(), int(points.sum())

    ns, us = int_clocks(day, ("decision_ns", "decision_us"))
    grid = day.grid_id.astype(str).to_numpy()
    prior_grid = day.source_previous_grid_id.fillna("").astype(str).to_numpy()
    keys = day[["session_id", "run_id", "epoch", "generation", "episode_id"]].fillna("").astype(str)
    points &= keys.ne("").all(axis=1).to_numpy()
    same_context = np.all(keys.iloc[1:].to_numpy() == keys.iloc[:-1].to_numpy(), axis=1)
    edge = np.r_[False, (
        points[1:] & points[:-1] & same_context & (prior_grid[1:] == grid[:-1])
        & mask(day.source_continuous_from_previous_row)[1:]
        & (np.diff(ns) == SECOND_NS) & (np.diff(us) > 0)
    )]
    block = np.cumsum(~edge)
    event = np.flatnonzero(edge)
    prev = event - 1
    if not len(event):
        return pd.DataFrame(), int(points.sum())
    book = {c: pd.to_numeric(day[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            for c in COLUMNS}
    if not all(np.isfinite(v[points]).all() and np.all(v[points] > 0) for v in book.values()):
        raise ValueError("A qualified snapshot lacks positive finite source levels.")
    ask, bid = book["ask_price_01"], book["bid_price_01"]
    mid = (ask + bid) / 2
    source_mid = pd.to_numeric(day.midpoint, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    assert np.allclose(mid[points], source_mid[points], atol=1e-10, rtol=0)
    assert np.all(ask[points] > bid[points])
    at3 = sum(book[f"ask_size_{i:02d}"] for i in (1, 2, 3))
    bt3 = sum(book[f"bid_size_{i:02d}"] for i in (1, 2, 3))
    result = day.iloc[event][["day", "session_id", "run_id", "episode_id", "epoch", "generation",
                             "grid_id"]].reset_index(drop=True).copy()
    result["decision_ns"] = ns[event]
    result["decision_us"] = us[event]
    result["pre_decision_us"] = us[prev]
    result["pre_grid_id"] = grid[prev]
    result["pre_mid"] = mid[prev]
    result["post_mid"] = mid[event]
    result["strict_path_id"] = day.iloc[event]["day"].astype(str).to_numpy() + ":strict:" + block[event].astype(str)
    result["pre_spread_bp"] = (ask[prev] - bid[prev]) / mid[prev] * 10000
    result["pre_ask_depth3"] = at3[prev]
    result["pre_bid_depth3"] = bt3[prev]
    result["pre_imbalance3"] = (bt3[prev] - at3[prev]) / (bt3[prev] + at3[prev])
    for side, price, depth in (("ask", ask, at3), ("bid", bid, bt3)):
        size = book[f"{side}_size_01"]
        unchanged = price[event] == price[prev]
        change = size[event] - size[prev]
        result[f"{side}_same_price"] = unchanged
        result[f"{side}_price_change_bp"] = bp(price[event], price[prev])
        result[f"{side}_remove_qty"] = np.where(unchanged, np.maximum(-change, 0), 0.)
        result[f"{side}_add_qty"] = np.where(unchanged, np.maximum(change, 0), 0.)
        result[f"{side}_remove_pct"] = result[f"{side}_remove_qty"] * 100 / depth[prev]
        result[f"{side}_add_pct"] = result[f"{side}_add_qty"] * 100 / depth[prev]
    result["same_both_prices"] = result["ask_same_price"] & result["bid_same_price"]
    time_index = pd.to_datetime(us[event], unit="us", utc=True).tz_convert("America/New_York")
    result["minute_ny"] = time_index.hour * 60 + time_index.minute
    for lag in LAGS:
        earlier = np.maximum(0, prev - lag)
        keep = ((prev >= lag) & (block[earlier] == block[prev])
                & (ns[prev] - ns[earlier] == lag * SECOND_NS)
                & (abs((us[prev] - us[earlier]) * 1000 - (ns[prev] - ns[earlier])) <= SECOND_NS))
        result[f"lag_return_bp_{lag}"] = np.where(keep, bp(mid[prev], mid[earlier]), np.nan)
    for horizon in HORIZONS:
        future = np.minimum(n - 1, event + horizon)
        keep = ((event + horizon < n) & (block[future] == block[prev])
                & (ns[future] - ns[event] == horizon * SECOND_NS)
                & (abs((us[future] - us[prev]) * 1000 - (ns[future] - ns[prev])) <= SECOND_NS))
        result[f"mid_bp_pre_h{horizon}"] = np.where(keep, bp(mid[future], mid[prev]), np.nan)
        result[f"mid_bp_post_h{horizon}"] = np.where(keep, bp(mid[future], mid[event]), np.nan)
        result[f"end_us_h{horizon}"] = pd.array(us[future], dtype="Int64")
        result.loc[~keep, f"end_us_h{horizon}"] = pd.NA
        result[f"end_ns_h{horizon}"] = pd.array(ns[future], dtype="Int64")
        result.loc[~keep, f"end_ns_h{horizon}"] = pd.NA
    result["matched_h120"] = result[[f"end_us_h{h}" for h in HORIZONS]].notna().all(axis=1)
    return result, int(points.sum())


def main():
    started = monotonic()
    source, cohort = source_cohort()
    routes = pd.DataFrame(cohort["capture_route"])
    accepted = routes.loc[routes.route_kept & routes.whole_clock_raw_qualified, "session_id"]
    original = source["daily_frames"]
    kept = original[original.session_id.astype(str).isin(accepted)]
    output, coverage = [], []
    for date, day in kept.groupby("day", sort=True):
        events, points = build_events(day.reset_index(drop=True))
        if events.empty:
            continue
        output.append(events)
        for horizon in HORIZONS:
            qualified = events[f"end_us_h{horizon}"].notna()
            scopes = {
                "all_strict_edges": qualified,
                "constant_both_touches": qualified & events["same_both_prices"],
                "constant_both_touches_common_h120": events["matched_h120"] & events["same_both_prices"],
            }
            for scope, group in scopes.items():
                rows = events[group]
                coverage.append(dict(day=str(date), horizon_s=horizon, scope=scope,
                     route_rows=len(day), qualified_points=points, rows=len(rows),
                     sessions=int(rows.session_id.nunique()), disjoint_paths=int(rows.strict_path_id.nunique()),
                     positive_ask_remove_rows=int(rows.ask_remove_pct.gt(0).sum()),
                     positive_bid_remove_rows=int(rows.bid_remove_pct.gt(0).sum()),
                     with_1s_5s_return_history=int(rows[["lag_return_bp_1", "lag_return_bp_5"]].notna().all(axis=1).sum())))
    events = pd.concat(output, ignore_index=True)
    assert events.grid_id.is_unique and events.decision_us.is_unique
    assert len(events.day.unique()) == 8
    assert events[["day", "decision_us"]].sort_values(["day", "decision_us"]).index.equals(events.index)
    assert events.loc[events.same_both_prices, "mid_bp_pre_h0"].eq(0).all()
    assert events["mid_bp_post_h0"].eq(0).all()
    assert events["ask_remove_pct"].between(0, 100).all() and events["bid_remove_pct"].between(0, 100).all()
    events_file = HERE / "proxy_events.csv.gz"
    temp = events_file.with_name(".proxy_events.csv.gz.part")
    events.to_csv(temp, index=False, compression={"method": "gzip", "compresslevel": 3, "mtime": 0})
    temp.replace(events_file)
    coverage_file = HERE / "proxy_coverage.csv"
    pd.DataFrame(coverage).to_csv(coverage_file, index=False)
    manifest = dict(
        status="verified", source=source["source_identity"]["manifest_sha256"],
        canonical_route=cohort["parameters"]["capture_route_id"],
        file=events_file.name, events=len(events), dates=events.day.astype(str).unique().tolist(),
        source_rows=len(original), horizons_s=HORIZONS, lags_s=LAGS, wall_native_anchor_limit_s=1,
        event_measure="net decrease in displayed best size at unchanged price / pre-event same-side top-three displayed depth, in percentage points",
        response_measure="simple return in bp using observed midpoint at exact original native offset from post-event state",
        units="feed-reported depth; no prints or trade side identified; no market orders",
        edge_and_path="exact original next native second, unchanged session/run/epoch/generation/episode and matching strict original predecessor; no bridging",
        included_actual_quote_prints=False, imputation=False,
        outputs={p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                 for p in (events_file, coverage_file, Path(__file__))},
        elapsed_s=monotonic() - started,
    )
    (HERE / "proxy_source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("status", "events", "dates", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()

