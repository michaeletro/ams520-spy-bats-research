"""Score sealed Q200 predictors on qualified executable-size fresh-book sweeps."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ANALYSIS = Path(os.environ.get("SPY_BATS_PRIVATE_STUDIES", Path.home() / "orderbook-analysis"))
REPO = Path(__file__).resolve().parents[3] / "research/liquidity_aware_hedging"
sys.path.insert(0, str(REPO))
from orderbook import daily_gap_models as daily
from orderbook import long_deadline_forecasts as gate
from orderbook.daily_gap_data import load_gap_daily_source
from orderbook.zero_price_purchasing import FEATURE_ARMS, predict_zero_cost_surfaces

ORIGINAL = ANALYSIS / "gap-aware-purchasing-20261115"
SOURCE_MANIFEST = "6087d1fd1ce0d12b329c26ad496c15afe273347f712e8a01825869ff5ace04f3"
PREPARED_HASH = "fff4c5674c50c5f2aba7dfbeea8a83e1df994fe17334cbb4d9714c8c53f77307"
FIT_MANIFEST_HASH = "2d730241baa0ae9e20989c2dc3ee727e95e1f6e9a19fff77f12456477e6caf1b"
NOV17_HASH = "35c61cd4eeb536fa26b03d7b77bba02a2b03900b988fd37708349fc25f8eafba"
HORIZONS = (1, 2, 5, 10)
SIZES = ("5", "10", "15", "20", "25", "max_original", "100_stress")
MODELS = ("current_book_persistence",) + tuple(
    family + "_" + arm for arm in FEATURE_ARMS for family in ("power", "flex")
)
EPS = 1e-12
PARENT = 200.


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path, expected):
    if hash_file(path) != expected:
        raise ValueError(f"Archived artifact changed: {path.name}")


def load_archives():
    prepare = ORIGINAL / "prepared/Q200.joblib"
    fit_folder = ORIGINAL / "fits/Q200"
    manifest = fit_folder / "manifest.json"
    verify_file(prepare, PREPARED_HASH)
    verify_file(manifest, FIT_MANIFEST_HASH)
    meta = json.loads(manifest.read_text())
    if meta["daily_export_manifest_sha256"] != SOURCE_MANIFEST or meta["quantity"] != int(PARENT):
        raise ValueError("Original training source or target changed")
    fit = fit_folder / "all_fitted.joblib"
    verify_file(fit, meta["artifacts"]["all_fitted.joblib"]["sha256"])
    return joblib.load(prepare), joblib.load(fit)


def release_labels(features, synced_releases, data, track, previous_date=False):
    """Vectorized form of the original per-origin full-history release gate."""
    history = features.feature_start_us.map(int).to_numpy(dtype=np.int64)
    decision = features.decision_us.map(int).to_numpy(dtype=np.int64)
    origin_days = features.day.to_numpy(str)
    labels = np.full(len(features), -1, dtype=np.int16)
    for index, fitted in enumerate(synced_releases):
        meta = fitted["metadata"]
        availability = int(meta["availability_label_us"])
        finish = int(meta["virtual_fit_finished_us"])
        release = int(meta["release_decision_us"])
        if not np.isfinite([availability, finish, release]).all() or meta["track"] != track:
            raise ValueError("Invalid archived release")
        eligible = (decision >= release) & (history > availability) & (history > finish)
        if previous_date:
            eligible &= origin_days > meta["release_day"]
        labels[eligible] = index
    for j in np.unique(np.r_[np.linspace(0, len(labels)-1, min(30, len(labels)), dtype=int),
                              np.flatnonzero(np.diff(labels))]):
        gid = features.iloc[j].grid_id
        check_releases = [fit for fit in synced_releases if not previous_date or
                          fit["metadata"]["release_day"] < origin_days[j]]
        model, _, result = gate.release_gate(data, check_releases, data["_rows"][gid],
                                               track=track, quantity=PARENT)
        expected = synced_releases[labels[j]]["metadata"]["release_id"] if labels[j] >= 0 else ""
        if (model is not None) != (labels[j] >= 0) or (expected and result["release_id"] != expected):
            raise ValueError("Vectorized release selection disagrees with original release gate")
    return labels


def raw_books(data):
    valid = data["frame"].loc[data["frame"]["_valid"] & data["frame"]["_selected"], "grid_id"]
    valid_ids = set(valid.astype(str))

    @lru_cache(maxsize=None)
    def book(gid):
        row = data["_rows"][gid]
        levels = daily.base.parse_ask_ladder(row["ask_ladder_json"])
        prices = np.asarray([float(price) for price, _ in levels])
        depth = np.asarray([float(size) for _, size in levels])
        if len(depth) != 10:
            raise ValueError("Qualified ladder has changed")
        midpoint = float(row["midpoint"])
        return prices, depth, midpoint

    return valid_ids, book


def paths(features, data, track, valid, book):
    """Use every exact native edge up to the horizon and preserve track boundaries."""
    found = np.full((len(features), len(HORIZONS)), "", dtype=object)
    strict_path = np.zeros(found.shape, dtype=bool)
    records, native = data["_rows"], data["_native_rows"]
    strict_hist = features.strict_history_eligible.to_numpy(bool)
    for i, gid in enumerate(features.grid_id):
        origin = records[gid]
        origin_id = daily._identity(origin, track)
        now = int(origin["_ns"])
        session = str(origin["session_id"])
        after = origin
        strict = strict_hist[i]
        for h in range(1, HORIZONS[-1]+1):
            row = native.get((session, now + h * daily.strategy.NS))
            if row is None or row["grid_id"] not in valid or daily._identity(row, track) != origin_id:
                break
            if track == "discrete_snapshot" and (
                    str(row["episode_id"]) != str(after["episode_id"])
                    and str(row["generation"]) == str(after["generation"])):
                break
            if book(row["grid_id"])[1].sum() < PARENT:
                break
            strict &= daily._identity(row, "strict_history") == daily._identity(origin, "strict_history")
            if h in HORIZONS:
                hidx = HORIZONS.index(h)
                found[i, hidx] = row["grid_id"]
                strict_path[i, hidx] = strict
            after = row
    expected = set(data["_origins"].index)
    if set(features.loc[found[:, -1] != "", "grid_id"]) != expected.intersection(features.grid_id):
        raise ValueError("Published 10-second full-window gates did not reconcile")
    return found, strict_path


def cost_book(gids, book):
    parsed = [book(gid) for gid in gids]
    return tuple(np.asarray([row[i] for row in parsed]) for i in range(3))


def excess(prices, levels, units, mid):
    """Walk the raw, fresh observed ask book. Preserve origin-midpoint units."""
    taken = np.clip(units[:, None] - (levels.cumsum(axis=1) - levels), 0, levels)
    if not np.allclose(taken.sum(axis=1), units, rtol=0, atol=1e-8):
        raise ValueError("Child quantity exceeds the displayed book")
    return np.sum((prices - prices[:, :1]) * taken, axis=1) * 10_000 / (mid * units)


def predict(day_features, labels, releases, fit_indices):
    values = np.full((len(day_features), len(HORIZONS), len(MODELS) - 1, 21), np.nan)
    for index in fit_indices:
        which = np.flatnonzero(labels == index)
        for beginning in range(0, len(which), 512):
            group = which[beginning:beginning + 512]
            fitted = releases[index]
            projected = predict_zero_cost_surfaces(fitted, day_features.iloc[group], horizons=list(HORIZONS))
            if not np.array_equal(projected["u"], np.linspace(0, 1, 21)):
                raise ValueError("Original 21-node parent quantity grid changed")
            for ai, arm in enumerate(FEATURE_ARMS):
                for ki, kind in enumerate(("powerE", "flexE")):
                    values[group, :, 2 * ai + ki, :] = projected["arms"][arm][kind]
    return values


def forecast_at_size(surfaces, units):
    """Same linear grid interpolation as the planner, anchored at zero acquisition."""
    position = units * (20. / PARENT)
    lower = np.floor(position).astype(int)
    fraction = (position - lower)[:, None]
    lo = np.take_along_axis(surfaces, lower[:, None, None], axis=2)[:, :, 0]
    hi = np.take_along_axis(surfaces, (lower + 1)[:, None, None], axis=2)[:, :, 0]
    return (lo + (hi - lo) * fraction) * (PARENT / units[:, None])


def metric_rows(option, truth, predictions, **context):
    baseline = predictions[:, 0] - truth
    persist_absolute = np.abs(baseline)
    persist_squared = baseline ** 2
    for col, policy in enumerate(MODELS):
        deviation = predictions[:, col] - truth
        absdev = np.abs(deviation)
        square = deviation ** 2
        yield dict(**context, target=option, policy=policy,
            n=len(truth), mean_actual=truth.mean(), mean_prediction=predictions[:, col].mean(),
            walking_truth_positive=int(context["positive_truth"]), bias=deviation.mean(),
            mae=absdev.mean(), rmse=np.sqrt(square.mean()), mse=square.mean(),
            delta_mae_vs_persistence=(absdev - persist_absolute).mean(),
            delta_mse_vs_persistence=(square - persist_squared).mean(),
            predictive_cost_positive=int(np.sum(predictions[:, col] > EPS)),
            policy_walking_positive=int(np.sum(
                predictions[:, col] - context["current_half_spread"] > EPS)),
        )


def run_track(data, releases, source_name, previous_date=False):
    track = data["track"]
    releases = gate._releases(releases)
    features = data["features"].reset_index(drop=True)
    outcomes = []
    coverage = []
    scope_days = data["coverage"].copy()
    days = sorted(set(features.day) | set(scope_days.day))
    if features.empty:
        for day in days:
            n = int(scope_days.loc[scope_days.day.eq(day), "individually_valid_rth_rows"].sum())
            for h in HORIZONS:
                coverage.append(dict(source=source_name, track=track, day=day, horizon_seconds=h,
                                     rth_rows=n, history=0, qualified_path=0, released_and_qualified=0,
                                     released_strict_future=0, prior_release_day_only=0))
        return outcomes, coverage
    assigned = release_labels(features, releases, data, track, previous_date)
    valid, book = raw_books(data)
    path, strict = paths(features, data, track, valid, book)

    for day in days:
        day_mask = features.day.eq(day).to_numpy()
        rth = int(scope_days.loc[scope_days.day.eq(day), "individually_valid_rth_rows"].sum())
        picked = np.flatnonzero(day_mask & (assigned >= 0) & (path != "").any(axis=1))
        day_features = features.iloc[picked].reset_index(drop=True)
        day_predictions = predict(day_features, assigned[picked], releases,
                                  np.unique(assigned[picked])) if len(picked) else None
        complete_path = path[picked, -1] != ""
        fixed_depth = np.full(len(picked), np.nan)
        for loc in np.flatnonzero(complete_path):
            fixed_depth[loc] = min(book(day_features.grid_id.iloc[loc])[1].sum(),
                                   *(book(gid)[1].sum() for gid in path[picked[loc]]))
        for hidx, horizon in enumerate(HORIZONS):
            supported = path[picked, hidx] != ""
            release_day = np.array(
                [releases[index]["metadata"]["release_day"] for index in assigned[picked[supported]]],
                dtype=str,
            )
            coverage.append(dict(source=source_name, track=track, day=day, horizon_seconds=horizon,
                rth_rows=rth, history=int(day_mask.sum()),
                qualified_path=int((day_mask & (path[:, hidx] != "")).sum()),
                released_and_qualified=int(supported.sum()),
                released_strict_future=int((supported & strict[picked, hidx]).sum()),
                prior_release_day_only=int((release_day < day).sum()),
            ))
            if not supported.any():
                continue
            origins = day_features.loc[supported, "grid_id"]
            op, oq, mid = cost_book(origins, book)
            fp, fq, mid_future = cost_book(path[picked[supported], hidx], book)
            raw_cap = .05 * np.minimum(oq.sum(axis=1), fq.sum(axis=1))
            orig_cap = np.minimum(25., raw_cap)
            cap_q = np.floor(orig_cap / 5.) * 5.
            half_now = (op[:, 0] / mid - 1) * 10_000
            half_future = (fp[:, 0] - mid_future) / mid * 10_000
            all_price_move = (fp[:, 0] / mid - 1) * 10_000
            surface = day_predictions[supported, hidx]
            for size in SIZES:
                units = cap_q if size == "max_original" else np.full(len(op), float(size.split("_")[0]))
                cap = raw_cap if size == "100_stress" else orig_cap
                qmask = (units > 0) & (units <= cap + 1e-10)
                fixed_cap = .05 * fixed_depth[supported]
                if size != "100_stress": fixed_cap = np.minimum(25., fixed_cap)
                fixed_units = np.nan_to_num(np.floor(fixed_cap / 5.) * 5.) if size == "max_original" else units
                cohorts = {"horizon_matched": (units, qmask),
                           "all_four_horizons": (fixed_units, (fixed_units > 0) & (fixed_units <= fixed_cap + 1e-10))}
                if size == "100_stress":
                    cohorts["origin_walks_stress"] = (units, qmask & (units > oq[:, 0]))
                for cohort, (chosen_units, mask) in cohorts.items():
                    if not mask.any():
                        continue
                    q = chosen_units[mask]
                    actual_walk = excess(fp[mask], fq[mask], q, mid[mask])
                    base = excess(op[mask], oq[mask], q, mid[mask])
                    preds = np.column_stack((base, forecast_at_size(surface[mask], q)))
                    if not np.isfinite(preds).all() or np.min(preds) < -EPS:
                        raise ValueError("Nonphysical published predictions")
                    spread = half_now[mask]
                    for target, future_add in (("walking", np.zeros(len(q))),
                        ("liquidity_ex_timing", half_future[mask]),
                        ("realized_all_in", all_price_move[mask])):
                        truth = actual_walk + future_add
                        underlying_spread = np.zeros(len(q)) if target == "walking" else spread
                        pieces = metric_rows(target, truth, preds + underlying_spread[:, None],
                            source=source_name, track=track, day=day, horizon_seconds=horizon,
                            evaluation_cohort=cohort, size=size, mean_child_units=q.mean(),
                            n_origin_walking=int((q > oq[mask, 0]).sum()),
                            n_strict_path=int(strict[picked[supported], hidx][mask].sum()),
                            n_prior_day_release=int((release_day[mask] < day).sum()),
                            positive_truth=int((actual_walk > EPS).sum()),
                            current_half_spread=underlying_spread[:, None][:, 0],
                        )
                        for item in pieces:
                            del item["current_half_spread"]
                            del item["positive_truth"]
                            outcomes.append(item)
        print(source_name, track, day, int(len(picked)), flush=True)
    return outcomes, coverage



def save_outputs(outcomes, coverage, output):
    agg = pd.DataFrame(outcomes)
    agg.to_csv(output / "metrics_by_date.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage_by_date.csv", index=False)
    aggregate = []
    columns = ["source", "track", "horizon_seconds", "evaluation_cohort", "size", "target", "policy"]
    means = ["mean_child_units", "mean_actual", "mean_prediction", "bias", "mae",
             "mse", "delta_mae_vs_persistence", "delta_mse_vs_persistence"]
    totals = ["n", "n_origin_walking", "n_strict_path", "n_prior_day_release", "walking_truth_positive",
              "predictive_cost_positive", "policy_walking_positive"]
    for identity, group in agg.groupby(columns, sort=True):
        item = dict(zip(columns, identity))
        item.update({name: group[name].mean() for name in means})
        item.update({name: group[name].sum() for name in totals})
        item["dates"] = group.day.nunique()
        item["rmse"] = np.sqrt(item["mse"])
        item["days_mae_lower_vs_persistence"] = group.delta_mae_vs_persistence.lt(-EPS).sum()
        item["days_mse_lower_vs_persistence"] = group.delta_mse_vs_persistence.lt(-EPS).sum()
        aggregate.append(item)
    pd.DataFrame(aggregate).to_csv(output / "metrics_equal_date.csv", index=False)
    main = agg[agg.evaluation_cohort.eq("all_four_horizons")]
    matching_cols = ["source", "track", "day", "size", "target", "policy"]
    for _, group in main.groupby(matching_cols, sort=False):
        if len(group) != len(HORIZONS) or group.n.nunique() != 1:
            raise ValueError("Common four-horizon support changed")
    by_policy = agg.groupby(columns[:-1] + ["day"], sort=False)
    if not (by_policy.n.nunique().eq(1) & by_policy.policy.nunique().eq(len(MODELS))).all():
        raise ValueError("Policy comparison does not use identical counts")
    return len(agg), len(aggregate)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--include-nov17", action="store_true")
    parser.add_argument("--previous-date", action="store_true", help="Only releases from an earlier calendar date")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    prepared, fits = load_archives()
    rows, coverage = [], []
    for track in daily.TRACKS:
        result, support = run_track(prepared[track], fits[track], "frozen_eight_date_primary", args.previous_date)
        rows.extend(result)
        coverage.extend(support)
        del prepared[track]
    if args.include_nov17:
        extra = ANALYSIS / "walk-depth-test-20261118/new_date_daily_matrix"
        source = load_gap_daily_source(extra, expected_manifest_sha256=NOV17_HASH)
        for track in daily.TRACKS:
            data = daily.prepare_track_data(source["frames"], track,
                      config=daily.base.AcquisitionConfig(quantity=PARENT), sessions=source["sessions"])
            result, support = run_track(data, fits[track], "nov17_later_out_of_sample", args.previous_date)
            rows.extend(result)
            coverage.extend(support)
    counts = save_outputs(rows, coverage, args.output)
    description = {
        "primary_source_manifest_sha256": SOURCE_MANIFEST,
        "sealed_prepared_sha256": PREPARED_HASH,
        "sealed_model_manifest_sha256": FIT_MANIFEST_HASH,
        "nov17_separate_holdout_source_sha256": NOV17_HASH if args.include_nov17 else None,
        "parent_target_units": PARENT,
        "horizons_seconds": HORIZONS,
        "child_units": SIZES,
        "all_training_and_validation_models_unchanged": True,
        "previous_calendar_date_releases_only": args.previous_date,
        "origin_selection": "Every chronological release-eligible origin. Features and path unchanged, with separate horizon-specific and fixed-all-four comparisons. Every row meets the original parent inventory capacity, age and quality gates. Origins overlap and are not independent.",
        "chronology": "Newest release decision no later than origin. Last available label and archived virtual fit-finish timestamps must each strictly precede the entire origin feature history. Prior release-date support also counted; later variants use identical origins.",
        "feasibility": "Fresh-book single buy with zero previous hypothetical fills and sufficient parent 1% budget for a child up to 100 units. Each quantity obeys the 5% displayed-depth cap at the origin and observed compared endpoints. Primary sizes are 5–25 units and the largest feasible 5-unit step under the original 25-unit cap; this coarsened cap proxy does not simulate fractional residuals or path-dependent depletion. 100-unit stress lifts only the absolute cap, and is separate.",
        "strict_history": "Every native history and forward step is present with the original strict continuity identity. The discrete-snapshot track labels use its documented generation-boundary exception; labels using that exception do not qualify as a fill path. Strict-path counts use strict identity across history and future.",
        "targets": {
            "walking": "Recorded future cost above future touch per child unit in origin-midpoint bp.",
            "liquidity_ex_timing": "Future half-spread plus walking expressed in origin-midpoint bp; projections hold the origin half-spread fixed.",
            "realized_all_in": "Future sweep cost vs origin midpoint, includes the actual intervening price move; projected price move is zero.",
        },
        "loss_weighting": "Mean within date then equal date; RMSE is the square root of equal-date MSE. Paired mean loss deltas use matched origins. No row-level inference under overlapping horizons.",
        "per_date_rows": counts[0], "pooled_rows": counts[1],
    }
    description["artifacts"] = {
        path.name: {"sha256": hash_file(path), "bytes": path.stat().st_size}
        for path in sorted(args.output.glob("*.csv"))
    }
    (args.output / "manifest.json").write_text(json.dumps(description, indent=2) + "\n")
    print(json.dumps({"status": "complete", "per_date_rows": counts[0], "pooled_rows": counts[1]}))


if __name__ == "__main__":
    main()

