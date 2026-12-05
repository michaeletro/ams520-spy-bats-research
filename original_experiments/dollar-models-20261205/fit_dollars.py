"""Causal dollar-target refit and batched callback for the original replay gate."""
from collections import defaultdict
from decimal import Decimal, ROUND_FLOOR, localcontext
from functools import lru_cache
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "minute-deadline-purchasing-20261115"))
from minute_study_support import EXPORT_SHA, save
from orderbook import daily_gap_models as models
from orderbook import zero_price_purchasing as zero
from orderbook.daily_gap_purchasing import _point
from orderbook.slope_strategy import NS
from orderbook.python_data import DataError

D = Decimal
TRACK = "discrete_snapshot"
DENOM = D("1e-12")
FEATURE_ARMS = {arm: (*names, "log_parent_quantity") for arm, names in zero.FEATURE_ARMS.items()}
TIERS = (1000, 10000, 100000, 1000000)
COLUMNS = (*FEATURE_ARMS["slope_changes"], "zero_price_L_bps")
FREQUENCY = 10
VERSION = "dollar-parent-normalized-cost-refit-v1"


def target_quantity(tier, midpoint):
    with localcontext() as arithmetic:
        arithmetic.prec = 80
        return (D(tier) / D(str(midpoint))).quantize(DENOM, rounding=ROUND_FLOOR)


def build_common(source):
    rows, native = source["_rows"], source["_native_rows"]
    geometry = {}
    by_gid = {}
    history = {}
    for run in models._track_runs(source["frame"].to_dict("records"), TRACK,
                                  set(gid for gid, row in rows.items() if row["_valid"] and row["_selected"]),
                                  {gid: D(1) for gid in rows}, D(1)):
        depth = []
        ids = []
        for row in run:
            gid = row["grid_id"]
            asks = models.base.parse_ask_ladder(row["ask_ladder_json"])
            if len(asks) != 10:
                raise DataError("A valid source book lost its ten ask prices")
            exact_depth = sum((size for _, size in asks), D(0))
            prices = np.fromiter((float(price) for price, _ in asks), dtype=float, count=10)
            sizes = np.fromiter((float(size) for _, size in asks), dtype=float, count=10)
            geometry[gid] = (exact_depth, prices, sizes, np.cumsum(sizes) - sizes)
            depth.append(exact_depth)
            ids.append(gid)
        for k, gid in enumerate(ids):
            if k >= FREQUENCY:
                history[gid] = min(depth[k-FREQUENCY:k+1])
            if k >= FREQUENCY and k + FREQUENCY < len(ids):
                by_gid[gid] = min(depth[k-FREQUENCY:k+FREQUENCY+1])
    if not set(source["_features"].index).issubset(history) or not set(source["_origins"].index).issubset(by_gid):
        raise DataError("Original data paths must survive the dollar preparation")
    current = source["features"].copy()
    current["midpoint_exact"] = [str(rows[gid]["midpoint"]) for gid in current.grid_id]
    current["min_history_depth"] = [history[gid] for gid in current.grid_id]
    return current.set_index("grid_id", drop=False), by_gid, geometry, native


def with_quantity(values, q, g):
    _, p, size, left = g
    take = np.clip(q - left, 0.0, size)
    mid = float(values["midpoint"])
    vwap = float(p @ take / q)
    values.update(log_parent_quantity=math.log(q), current_buy_vwap=vwap,
                  current_target_bps=10000 * (vwap / mid - 1.0),
                  quantity_to_ask_depth=q / float(values["ask_depth"]))
    return values


def qualify(source, current, future_capacity, geometry, tier):
    features, origins = [], []
    quantities = {}
    for feature in current.to_dict("records"):
        gid = feature["grid_id"]
        q = target_quantity(tier, feature["midpoint_exact"])
        if feature["min_history_depth"] < q:
            continue
        quantities[gid] = q
        features.append(with_quantity(feature, float(q), geometry[gid]))
        if gid in source["_origins"].index and future_capacity[gid] >= q:
            origins.append(gid)
    table = pd.DataFrame(features, columns=[*current.columns, "log_parent_quantity"])
    if not table.empty and not np.isfinite(table[list(COLUMNS)].to_numpy(dtype=float)).all():
        raise DataError("Dollar predictors must remain finite without imputation")
    origin_table = source["_origins"].loc[origins].copy()
    data = dict(source, features=table, origin_candidates=origin_table.reset_index(drop=True), origins=origin_table.reset_index(drop=True),
        _features=table.set_index("grid_id", drop=False), _origins=origin_table, quantities=quantities)
    coverage = []
    for day in source["coverage"].day.astype(str):
        n_source_f = int(current.day.eq(day).sum())
        n_source_o = int(source["origins"].day.eq(day).sum())
        n_tier_f = int(table.day.eq(day).sum())
        n_tier_o = int(origin_table.day.eq(day).sum())
        coverage.append(dict(tier=tier, day=day, source_feature_rows=n_source_f,
            source_label_origins=n_source_o, tier_feature_rows=n_tier_f, tier_label_origins=n_tier_o,
            feature_rows_excluded_by_exact_history_capacity=n_source_f-n_tier_f,
            full_label_origins_excluded_by_exact_path_capacity=n_source_o-n_tier_o))
    return data, coverage


def surface_data(data, roles, geometry, native):
    u = data["u"]
    if sum(map(len, roles.values())) * FREQUENCY * len(u) > 1_000_000:
        raise DataError("Dollar fit would exceed the original materialization bound")
    features = data["_features"]
    label_table, origin_table, inputs, true_l, excess, frozen_l = [], [], [], [], [], []
    for role, ids in roles.items():
        for gid in ids:
            origin = data["_origins"].loc[gid].to_dict()
            origin["partition"] = role
            origin_table.append(origin)
            feature = features.loc[gid]
            q_exact = data["quantities"][gid]
            q, mid = float(q_exact), float(feature.midpoint)
            row_features = {k: feature[k] for k in FEATURE_ARMS["slope_changes"]}
            for h in range(1, FREQUENCY + 1):
                row = native[(str(origin["session_id"]), int(origin["decision_ns"]) + h * NS)]
                cap, price, size, left = geometry[row["grid_id"]]
                if cap < q_exact:
                    raise DataError("Dollar label lost exact future capacity")
                take = np.clip(q * u[None, :] - left[:, None], 0.0, size[:, None])
                excess.append((price - price[0]) @ take / (mid * q) * 10000)
                true_l.append(10000 * (price[0] / mid - 1.0))
                frozen_l.append(feature.zero_price_L_bps)
                inputs.append({**row_features, "horizon_seconds": h, "zero_price_L_bps": feature.zero_price_L_bps})
                label_table.append(dict(origin_grid_id=gid, day=origin["day"],
                    horizon_seconds=h, label_us=row["decision_us"], partition=role))
    E = np.asarray(excess).reshape(-1, len(u))
    if len(E):
        models.base._physical(E, u, np.zeros(len(E)))
    return dict(config=data["config"], label_rows=pd.DataFrame(label_table), u=u,
                forecast_inputs=pd.DataFrame(inputs), L=np.asarray(true_l), E=E,
                zero_price_L=np.asarray(frozen_l), origins=pd.DataFrame(origin_table),
                splits={key: tuple(values) for key, values in roles.items()})


def score(fitted, dataset, data, ids, tier, day, partition):
    """MAE in displayed cost, both full-sweep price and walking component."""
    chosen = dataset["label_rows"].partition.eq(partition).to_numpy()
    labels = dataset["label_rows"][chosen]
    observed_l = dataset["L"][chosen]
    observed_e = dataset["E"][chosen]
    current_l = dataset["zero_price_L"][chosen]
    u = fitted["u"]
    predicted = zero.predict_zero_cost_surfaces(fitted, data["_features"].loc[ids])
    result = []
    for arm in FEATURE_ARMS:
        for family in ("power", "flex"):
            pred = predicted["arms"][arm][family+"E"].reshape(observed_e.shape)
            full = models.base._forecast_score(labels, observed_l, observed_e, current_l, pred, u)
            walking_only = models.base._forecast_score(labels, current_l, observed_e, current_l, pred, u)
            result.append(dict(tier=tier, day=day, validation_arm=family+"_"+arm,
                validation_origins=len(ids), full_sweep_mae_bp=full["mae"],
                walking_mae_bp=walking_only["mae"], full_sweep_mse_bp2=full["mse"],
                walking_mse_bp2=walking_only["mse"],
                quantity_outside_train_min=float(data["_features"].loc[ids].log_parent_quantity.min())
                    < float(fitted["arms"][arm]["training_feature_min"][-2]),
                quantity_outside_train_max=float(data["_features"].loc[ids].log_parent_quantity.max())
                    > float(fitted["arms"][arm]["training_feature_max"][-2])))
    return result


def setup_tier(tier, source, common):
    current, future_capacity, geometry, native = common
    started = time.monotonic()
    data, coverage = qualify(source, current, future_capacity, geometry, tier)
    pd.DataFrame(coverage).to_csv(OUT / f"fit_{tier}_coverage.csv", index=False)
    schedule = models.choose_release_schedule(data)
    pd.DataFrame(schedule["audit"]).to_csv(OUT / f"fit_{tier}_release_schedule.csv", index=False)
    print(f"{tier}: {len(data['features'])} features, {len(data['origins'])} labels, "
          f"{len(schedule['releases'])} releases after {time.monotonic()-started:.1f}s", flush=True)
    return data, schedule['releases']


def fit_one(tier, data, release):
    geometry, native = COMMON_GEOMETRY
    model_code = hashlib.sha256(Path(__file__).with_name("fit_dollars_parallel.py").read_bytes()).hexdigest()
    clock = time.perf_counter()
    train_ids, val_ids = release["train_origin_ids"], release["validation_origin_ids"]
    if set(train_ids) & set(val_ids):
        raise DataError("Dollar TRAIN and VAL overlap")
    selected = set(release["selected_origin_ids"])
    if not set(train_ids+val_ids).issubset(selected) or data["_origins"].loc[list(selected)].groupby("day").size().gt(200).any():
        raise DataError("The original per-date calibration cap was exceeded")
    prepared = surface_data(data, {"train": train_ids, "validation": val_ids}, geometry, native)
    fitted = models.fit_train_validation_only(prepared, data["config"], data["model_config"])
    regime = data["_features"].loc[train_ids].ask_slope_quantity_bps_per_1000.to_numpy(float)
    low, high = np.quantile(regime, [1/3, 2/3])
    elapsed = time.perf_counter() - clock
    cutoff = int(release["availability_label_us"])
    if cutoff != int(fitted["metadata"]["availability_label_us"]) or cutoff >= int(release["release_feature_start_us"]):
        raise DataError("Dollar label cutoff must precede current history")
    finish = cutoff + math.ceil(elapsed * 1_000_000)
    day = release["day"]
    new_name = f"{TRACK}|USD{tier}|{day}"
    fitted["metadata"].update(release_id=new_name, version=VERSION, release_day=day,
        release_decision_us=release["release_decision_us"],
        release_feature_start_us=release["release_feature_start_us"],
        virtual_fit_finished_us=str(finish), fit_elapsed_seconds=elapsed,
        tier=tier, track=TRACK, data_manifest_sha256=EXPORT_SHA, model_script_sha256=model_code,
        feature_manifest={"arms": FEATURE_ARMS}, quantity_specific_fit=False,
        parent_quantity_rule="Training origin USD tier divided by its origin mid, rounded down to 12 decimals; replay uses arrival-fixed quantity and no rebasing.",
        future_capacity_check="Fixed origin quantity required at every book from t-10 through t+10.",
        slope_regime_calibration=dict(status="qualified" if low < high else "unclassified",
                                      low_cut=float(low), high_cut=float(high)))
    diagnostics = dict(tier=tier, day=day, release_id=new_name, train_origins=len(train_ids),
        validation_origins=len(val_ids), available_label_us=cutoff, virtual_fit_finished_us=finish,
        release_decision_us=release["release_decision_us"], fit_elapsed_seconds=elapsed,
        training_min_shares=float(min(data["quantities"][gid] for gid in train_ids)),
        training_max_shares=float(max(data["quantities"][gid] for gid in train_ids)),
        power_exponent=fitted["metadata"]["selected_settings"]["power"]["exponent"],
        selected_power_grid=str(fitted["metadata"]["selected_settings"]["power"]["boosting"]),
        selected_flex_grid=str(fitted["metadata"]["selected_settings"]["flex"]["boosting"]))
    scores = score(fitted, prepared, data, val_ids, tier, day, 'validation')
    atomic_dump(OUT / f'fit_release_{tier}_{day}.joblib', fitted)
    fitted['candidate_scores'].to_csv(OUT / f'fit_release_{tier}_{day}_candidates.csv', index=False)
    print(f'{tier}: {day} finished in {elapsed:.1f}s ({len(train_ids)} TRAIN, {len(val_ids)} VAL)', flush=True)
    return diagnostics, scores


COMMON_GEOMETRY = None
FIT_INPUTS = {}


def fit_task(task):
    tier, index = task
    data, releases = FIT_INPUTS[tier]
    return fit_one(tier, data, releases[index])


def atomic_dump(path, payload):
    temp = path.with_suffix(".part")
    joblib.dump(payload, temp, compress=3)
    os.replace(temp, path)


@lru_cache(maxsize=1)
def load_points():
    """Lightweight quantity-invariant, source-verified predictors."""
    return joblib.load(OUT / "fit_points.joblib")


@lru_cache(maxsize=len(TIERS))
def load_fit(tier):
    return joblib.load(OUT / f"fit_{int(tier)}.joblib")


def provider(tier, program=None, *, releases=None):
    """Use actual fixed arrival shares, and predict all six arms together."""
    fits = load_fit(tier) if releases is None else releases
    features = load_points()
    cache = {}

    def unavailable(why, candidates, feature=False):
        return dict(available=False, model_available=bool(candidates), feature_available=feature,
            evaluation_role="model_available_feature_fallback" if candidates else "pre_model_warmup",
            release_id=candidates[-1]["metadata"]["release_id"] if candidates else "", reason=why)

    def prepare_rows(rows, quantity):
        groups = defaultdict(list)
        q = D(str(quantity))
        for row in rows:
            gid = str(row["grid_id"])
            if (gid, quantity) in cache:
                continue
            decision = int(row["decision_us"])
            candidates = [fit for fit in fits if int(fit["metadata"]["release_decision_us"]) <= decision
                          and int(fit["metadata"]["virtual_fit_finished_us"]) < decision]
            if gid not in features.index:
                cache[gid, quantity] = unavailable("required_history_unavailable", candidates)
                continue
            feature = features.loc[gid].to_dict()
            if str(feature["session_id"]) != str(row["session_id"]) or int(feature["decision_us"]) != decision:
                raise DataError("Dollar forecast feature disagrees with original source")
            if q > feature["min_history_depth"]:
                cache[gid, quantity] = unavailable("insufficient_parent_capacity_in_history", candidates)
                continue
            history = int(feature["feature_start_us"])
            eligible = [fit for fit in candidates if int(fit["metadata"]["availability_label_us"]) < history
                        and int(fit["metadata"]["virtual_fit_finished_us"]) < history]
            if not eligible:
                cache[gid, quantity] = unavailable("model_not_available_before_entire_history", candidates, feature=True)
                continue
            fitted = eligible[-1]
            asks = models.base.parse_ask_ladder(row["ask_ladder_json"])
            if len(asks) != 10 or sum((size for _, size in asks), D(0)) < q:
                raise DataError("Current replay book lost original exact dollar full capacity")
            prices = np.array([float(price) for price, _ in asks])
            sizes = np.array([float(size) for _, size in asks])
            item = with_quantity(feature, quantity, (None, prices, sizes, np.cumsum(sizes)-sizes))
            groups[fitted["metadata"]["release_id"]].append((item, fitted))
        for entries in groups.values():
            fitted = entries[0][1]
            meta = fitted["metadata"]
            cal = meta["slope_regime_calibration"]
            for pos in range(0, len(entries), 1000):
                batch = [item for item, _ in entries[pos:pos+1000]]
                pred = zero.predict_zero_cost_surfaces(fitted, pd.DataFrame(batch))
                pred["u"].setflags(write=False)
                for values in pred["arms"].values():
                    for name in ("powerE", "flexE"):
                        values[name].setflags(write=False)
                for i, feature in enumerate(batch):
                    slope = float(feature["ask_slope_quantity_bps_per_1000"])
                    regime = ("low" if slope <= cal["low_cut"] else "high" if slope >= cal["high_cut"] else "middle") \
                        if cal["status"] == "qualified" else "unclassified"
                    gid = str(feature["grid_id"])
                    arms = {arm: {family: pred["arms"][arm][family][i] for family in ("powerE","flexE")}
                            for arm in FEATURE_ARMS}
                    min_q = fitted["arms"]["no_slopes"]["training_feature_min"][-2]
                    max_q = fitted["arms"]["no_slopes"]["training_feature_max"][-2]
                    cache[gid, quantity] = dict(available=True, model_available=True, feature_available=True,
                        reason="qualified_current_features_and_released_common_models",
                        evaluation_role="common_qualified_model", u=pred["u"], arms=arms, track=TRACK,
                        quantity=quantity, feature_start_us=str(feature["feature_start_us"]),
                        release_id=meta["release_id"], availability_label_us=meta["availability_label_us"],
                        virtual_fit_finished_us=meta["virtual_fit_finished_us"], release_decision_us=meta["release_decision_us"],
                        strict_history_eligible=bool(feature["strict_history_eligible"]), slope_regime=regime,
                        parent_quantity_outside_train_range=not min_q <= math.log(quantity) <= max_q)

    def get(row, *, track, quantity):
        if track != TRACK:
            raise DataError("No dollar fit exists for the alternative source history track")
        gid = str(row["grid_id"])
        if (gid, quantity) not in cache:
            prepare_rows([row], quantity)
        return cache[gid, quantity]

    def gate(row, *, track, quantity):
        entry = get(row, track=track, quantity=quantity)
        return {k: v for k, v in entry.items() if k not in ("u", "arms")}

    get.gate = gate
    if program is not None:
        quantity = float(target_quantity(tier, program["rows"][0]["midpoint"]))
        prepare_rows((row for row in program["rows"] if _point(row)), quantity)
    return get


def main():
    global COMMON_GEOMETRY
    parser = argparse.ArgumentParser()
    parser.add_argument("tiers", nargs="*", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    tiers = args.tiers or TIERS
    if not set(tiers).issubset(TIERS):
        raise DataError("Unknown supported dollar tier")
    source = joblib.load(OUT / "fit_source.joblib")
    common = build_common(source)
    points = common[0][[*zero.FEATURE_ARMS["slope_changes"], "zero_price_L_bps", "grid_id", "session_id", "day",
                       "decision_us", "feature_start_us", "strict_history_eligible", "min_history_depth", "midpoint", "ask_depth"]].copy()
    atomic_dump(OUT / "fit_points.joblib", points)
    print(f"Prepared {len(points)} causal replay states", flush=True)
    models.FEATURE_ARMS = FEATURE_ARMS
    COMMON_GEOMETRY = common[2:]
    prior, diagnostics, scores, pending = {}, {}, {}, {}
    for tier in tiers:
        FIT_INPUTS[tier] = setup_tier(tier, source, common)
        dpath = OUT / f"fit_{tier}_releases.csv"
        spath = OUT / f"fit_{tier}_validation.csv"
        diagnostics[tier] = pd.read_csv(dpath).to_dict("records") if args.resume and dpath.exists() else []
        scores[tier] = pd.read_csv(spath).to_dict("records") if args.resume and spath.exists() else []
        prior[tier] = {row["day"] for row in diagnostics[tier]}
        if len(scores[tier]) != len(prior[tier]) * 6:
            raise DataError("A resumed tier has an incomplete validation audit")
        pending[tier] = sum(release["day"] not in prior[tier] for release in FIT_INPUTS[tier][1])

    def finish(tier):
        releases = FIT_INPUTS[tier][1]
        fits = [joblib.load(OUT / f"fit_release_{tier}_{r['day']}.joblib") for r in releases]
        atomic_dump(OUT / f"fit_{tier}.joblib", fits)
        print(f"{tier}: sealed {len(fits)} trained releases", flush=True)

    jobs = [(tier, i) for tier in tiers for i, release in enumerate(FIT_INPUTS[tier][1])
            if release["day"] not in prior[tier]]
    # Launch the shorter jobs first so initial complete tiers become available
    # to the independent replay workers while larger fits finish.
    priority = {tier: index for index, tier in enumerate(tiers)}
    jobs.sort(key=lambda item: (priority[item[0]] // 2, -item[1], priority[item[0]]))
    import multiprocessing as mp
    for tier, count in pending.items():
        if count == 0:
            finish(tier)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for diagnostic, validation in pool.imap_unordered(fit_task, jobs):
            tier = diagnostic["tier"]
            diagnostics[tier].append(diagnostic)
            scores[tier].extend(validation)
            pd.DataFrame(diagnostics[tier]).sort_values("day").to_csv(OUT / f"fit_{tier}_releases.csv", index=False)
            pd.DataFrame(scores[tier]).sort_values(["day","validation_arm"]).to_csv(OUT / f"fit_{tier}_validation.csv", index=False)
            pending[tier] -= 1
            if pending[tier] == 0:
                finish(tier)


if __name__ == "__main__":
    main()
