"""Discrete endpoint sensitivity with explicit intervening native barriers."""
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from prepare_proxy import GATES, HERE, HORIZONS, IDENTITY, LAGS, SECOND_NS, bp, int_clocks, mask, source_cohort


def endpoint_rows(day, strict, ids):
    if strict.empty:
        return strict
    day = day.reset_index(drop=True)
    day_ids = pd.Index(day.grid_id.astype(str))
    event = day_ids.get_indexer(strict.grid_id.astype(str))
    assert len(event) and np.all(event >= 1)
    pre = event - 1
    assert np.array_equal(day_ids[pre], strict.pre_grid_id.astype(str))
    n = len(day)
    good = np.logical_and.reduce([mask(day[c]) for c in GATES])
    for col, value in IDENTITY.items():
        good &= day[col].astype(str).eq(value).to_numpy()

    ns, us = int_clocks(day, ("decision_ns", "decision_us"))
    epochs = ["session_id", "run_id", "epoch", "clock_epoch", "clock_generation", "request_generation"]
    keys = day[[k for k in epochs if k in day.columns]].fillna("").astype(str)
    for k in ("session_id", "run_id", "epoch"):
        good &= keys[k].ne("").to_numpy()
    epoch_match = np.all(keys.iloc[1:].to_numpy() == keys.iloc[:-1].to_numpy(), axis=1)
    link = (
        good[1:] & good[:-1] & epoch_match & (np.diff(ns) == SECOND_NS) & (np.diff(us) > 0)
    )

    raw_generation = day.generation.fillna("").astype(str).to_numpy()
    raw_episode = day.episode_id.fillna("").astype(str).to_numpy()
    gen_break = np.r_[False, raw_generation[1:] != raw_generation[:-1]]
    epi_break = np.r_[False, raw_episode[1:] != raw_episode[:-1]]
    prior_grid = day.source_previous_grid_id.fillna("").astype(str).to_numpy()
    strict_edge = np.r_[False, (
        link & ~gen_break[1:] & ~epi_break[1:] & mask(day.source_continuous_from_previous_row)[1:]
        & (prior_grid[1:] == day_ids[:-1])
    )]
    # A discontinuity with unchanged generation is outside the original
    # discrete_snapshot history contract and is excluded from this variant as well.
    allowed_link = link & (~epi_break[1:] | gen_break[1:]) & (strict_edge[1:] | gen_break[1:])
    block = np.cumsum(np.r_[True, ~allowed_link])
    gen_total, epi_total, not_strict = map(np.cumsum, (gen_break, epi_break, ~strict_edge))
    assert strict_edge[event].all()
    mid = pd.to_numeric(day.midpoint, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    assert np.isfinite(mid[good]).all()

    result = strict.loc[:, ids].copy()
    result["discrete_path_id"] = strict.day.astype(str).to_numpy() + ":discrete:" + block[event].astype(str)
    for lag in LAGS:
        earlier = np.maximum(0, pre - lag)
        keep = ((pre >= lag) & (block[earlier] == block[pre])
                & (ns[pre] - ns[earlier] == lag * SECOND_NS)
                & (abs((us[pre] - us[earlier]) * 1000 - (ns[pre] - ns[earlier])) <= SECOND_NS))
        result[f"lag_discrete_return_bp_{lag}"] = np.where(keep, bp(mid[pre], mid[earlier]), np.nan)
        result[f"lag_discrete_generation_breaks_{lag}"] = pd.array(gen_total[pre] - gen_total[earlier], dtype="Int64")
        result.loc[~keep, f"lag_discrete_generation_breaks_{lag}"] = pd.NA
    for h in HORIZONS:
        future = np.minimum(n - 1, event + h)
        keep = ((event + h < n) & (block[future] == block[pre])
                & (ns[future] - ns[event] == h * SECOND_NS)
                & (abs((us[future] - us[pre]) * 1000 - (ns[future] - ns[pre])) <= SECOND_NS))
        result[f"mid_bp_pre_h{h}"] = np.where(keep, bp(mid[future], mid[pre]), np.nan)
        result[f"mid_bp_post_h{h}"] = np.where(keep, bp(mid[future], mid[event]), np.nan)
        for col, arr in (("end_us", us[future]), ("end_ns", ns[future]),
                         ("generation_breaks", gen_total[future] - gen_total[event]),
                         ("episode_breaks", epi_total[future] - epi_total[event]),
                         ("non_strict_edges", not_strict[future] - not_strict[event])):
            out = f"{col}_h{h}"
            result[out] = pd.array(arr, dtype="Int64")
            result.loc[~keep, out] = pd.NA
        original = strict[f"end_us_h{h}"].notna()
        assert result.loc[original, f"non_strict_edges_h{h}"].eq(0).all()
        assert result.loc[original, f"end_us_h{h}"].eq(strict.loc[original, f"end_us_h{h}"]).all()
    result["matched_h120"] = result[[f"end_us_h{h}" for h in HORIZONS]].notna().all(axis=1)
    return result


def main():
    started = monotonic()
    strict = pd.read_csv(HERE / "proxy_events.csv.gz", dtype={"grid_id": str, "pre_grid_id": str})
    ids = [c for c in strict.columns if not c.startswith(("mid_bp_", "end_")) and c != "matched_h120"]
    source, cohort = source_cohort()
    routes = pd.DataFrame(cohort["capture_route"])
    accepted = routes.loc[routes.route_kept & routes.whole_clock_raw_qualified, "session_id"]
    original = source["daily_frames"]
    kept = original[original.session_id.astype(str).isin(accepted)]
    results = []
    for date, day in kept.groupby("day", sort=True):
        events = strict[strict.day.eq(date)].reset_index(drop=True)
        if not events.empty:
            results.append(endpoint_rows(day, events, ids))
    results = pd.concat(results, ignore_index=True)
    assert len(results) == len(strict) and results.grid_id.eq(strict.grid_id).all()
    stats = []
    for date, day in results.groupby("day", sort=True):
        for h in HORIZONS:
            qualified = day[f"end_us_h{h}"].notna()
            scopes = {
                "all_discrete_edges": qualified,
                "constant_both_touches": qualified & day["same_both_prices"],
                "constant_both_touches_common_h120": day["matched_h120"] & day["same_both_prices"],
            }
            for scope, use in scopes.items():
                rows = day[use]
                br = rows[f"non_strict_edges_h{h}"]
                stats.append(dict(day=str(date), horizon_s=h, scope=scope, rows=len(rows),
                                  sessions=int(rows.session_id.nunique()), disjoint_paths=int(rows.discrete_path_id.nunique()),
                                  positive_ask_remove_rows=int(rows.ask_remove_pct.gt(0).sum()),
                                  positive_bid_remove_rows=int(rows.bid_remove_pct.gt(0).sum()),
                                  strict_endpoint_rows=int(br.eq(0).sum()), with_native_barriers=int(br.gt(0).sum()),
                                  max_native_barriers=int(br.max()) if len(rows) else 0,
                                  with_strict_1s_5s_lag=int(rows[["lag_return_bp_1", "lag_return_bp_5"]].notna().all(axis=1).sum()),
                                  with_discrete_1s_5s_lag=int(rows[["lag_discrete_return_bp_1", "lag_discrete_return_bp_5"]].notna().all(axis=1).sum())))
    events_file = HERE / "proxy_discrete_endpoints.csv.gz"
    temp = events_file.with_name(".proxy_discrete_endpoints.part")
    results.to_csv(temp, index=False, compression={"method": "gzip", "compresslevel": 3, "mtime": 0})
    temp.replace(events_file)
    coverage_file = HERE / "proxy_discrete_coverage.csv"
    pd.DataFrame(stats).to_csv(coverage_file, index=False)
    manifest = dict(
        status="verified", source=source["source_identity"]["manifest_sha256"],
        canonical_route=cohort["parameters"]["capture_route_id"], file=events_file.name,
        events=len(results), dates=results.day.astype(str).unique().tolist(),
        horizons_s=HORIZONS, same_strict_qualified_event_edges_as_primary=True,
        discrete_contract="Same capture, raw clock epoch, run, and available clock/request generations, "
                          "all original quality-qualified observations at exact native seconds and <1 second wall divergence; "
                          "within this scope an original strict-edge/episode break is allowed only when native generation changes.",
        original_strict_execution_allowed_on_discrete_barriers=False,
        imputation=False,
        interpretation="Exact discrete endpoints, with every generation/episode/strict-edge barrier counted. "
                       "No continuous-book qualification is claimed across these barriers.",
        output={p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                for p in (events_file, coverage_file, Path(__file__))},
        elapsed_s=monotonic() - started,
    )
    (HERE / "proxy_discrete_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("status", "events", "dates", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()

