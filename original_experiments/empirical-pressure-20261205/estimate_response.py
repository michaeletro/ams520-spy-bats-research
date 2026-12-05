"""Walk-forward local projections of quote-book removal and later SPY midpoint moves."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[2]))/'research/liquidity_aware_hedging'))
from orderbook.purchasing_inference import exact_cluster_signflip, holm_adjust

HORIZONS = (1, 2, 5, 10, 15, 30, 60, 120)
REPLAY_LAGS = (*HORIZONS, 180, 240, 300, 450, 600, 900, 1200, 1800)
RAW = ROOT / "proxy_events.csv.gz"
RETURNS = [f"mid_bp_post_h{h}" for h in HORIZONS]
LAGS = ["lag_return_bp_1"]
FLOW = ("ask_remove_pct", "bid_remove_pct", "ask_add_pct", "bid_add_pct")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def design(df):
    minute = df.minute_ny.to_numpy(float)
    clock = (minute - 570.) / 390.
    spread = df.pre_spread_bp.to_numpy(float)
    log_depth = np.log(df[["pre_ask_depth3", "pre_bid_depth3"]].to_numpy(float))
    imbalance = df.pre_imbalance3.to_numpy(float)
    ask, bid, ask_add, bid_add = df[list(FLOW)].to_numpy(float).T
    lag = df[LAGS].to_numpy(float)
    controls = np.column_stack([clock, clock**2, clock**3, spread, log_depth, imbalance,
                                lag, np.abs(lag), ask_add, bid_add, bid, ask])
    assert np.isfinite(controls).all()
    return controls


def weights(dates):
    unique, inv, counts = np.unique(dates, return_inverse=True, return_counts=True)
    return 1. / (len(unique) * counts[inv])


def fit(x, y, days, xtest=None):
    w = weights(days)
    mu = w @ x
    scale = np.sqrt(w @ ((x - mu) ** 2))
    scale = np.where(scale > 1e-10, scale, 1.)
    xx = np.column_stack([np.ones(len(x)), (x - mu) / scale])
    sw = np.sqrt(w)[:, None]
    beta, _, rank, _ = np.linalg.lstsq(xx*sw, y*sw, rcond=1e-9)
    pred = None
    if xtest is not None:
        pred = np.column_stack([np.ones(len(xtest)), (xtest - mu)/scale]) @ beta
    return beta[1:] / scale[:, None], pred, rank


def exp_fit(response, h):
    # Nonnegative, declining projection for cash repricing. Bound half-life
    # below by 1s and above by the maximum observed response horizon.
    response = np.asarray(response, float)
    def solve(tau):
        x = np.exp2(-h / tau)
        a = max(0., float(x @ response / (x @ x)))
        return a, float(np.mean((response - a*x)**2))
    result = optimize.minimize_scalar(lambda t: solve(t)[1], bounds=(.25, float(h[-1])), method="bounded")
    tau = min((.25, float(h[-1]), float(result.x)), key=lambda candidate: solve(candidate)[1])
    amp, mse = solve(tau)
    return amp, tau, mse


def read(raw_file):
    raw = pd.read_csv(raw_file, low_memory=False)
    orig = len(raw)
    valid = raw[raw.same_both_prices].dropna(subset=RETURNS + LAGS).copy()
    # A regression by date is not reported for effectively empty date cells.
    groups = valid.groupby("day").ask_remove_pct.agg(["size", lambda s: (s > 0).sum()])
    supported = groups[(groups["size"] >= 40) & (groups["<lambda_0>"] >= 10)].index
    valid["supported_day"] = valid.day.isin(supported)
    assert valid.grid_id.is_unique
    assert len(valid) > 300 and valid.day.nunique() >= 4
    assert len(raw) >= len(valid)
    assert np.allclose(valid.pre_mid, valid.post_mid, rtol=0, atol=1e-8)
    for h in HORIZONS:
        assert ((valid[f"end_ns_h{h}"].astype("int64") - valid.decision_ns.astype("int64")) == h*1_000_000_000).all()
        assert (valid[f"end_us_h{h}"] > valid.decision_us).all()
    assert (valid.pre_decision_us < valid.decision_us).all()
    depth = valid[["pre_ask_depth3", "pre_bid_depth3"]].to_numpy(float)
    assert (depth > 0).all()
    assert (valid[list(FLOW)].to_numpy(float) >= 0).all()
    valid = valid.sort_values(["day", "decision_us", "grid_id"]).reset_index(drop=True)
    return raw, valid, orig


def estimate(raw, data, prefix):
    X = design(data)
    y = data[RETURNS].to_numpy(float)
    day = data.day.to_numpy(str)
    h = np.asarray(HORIZONS)
    qualified = data.supported_day.to_numpy(bool)
    days = sorted(raw.day.unique())
    coverage, fold, metrics, proxy_rows, kernel, diagnostics = [], [], [], [], [], []
    for d in sorted(raw.day.unique()):
        rr = raw[raw.day == d]
        dd = data[data.day == d]
        coverage.append(dict(day=d, strict_pre_event_edges=len(rr),
                             unchanged_best_prices=int(rr.same_both_prices.sum()),
                             matched_complete_with_lags=len(dd), supported_date_for_regression=bool(dd.supported_day.any()),
                             positive_ask_removals=int((dd.ask_remove_pct > 0).sum()),
                             positive_bid_removals=int((dd.bid_remove_pct > 0).sum())))

    for i, d in enumerate(days):
        tt = (day == d) & qualified
        # Training only uses dates with independently supported estimation cells.
        tr = (day < d) & qualified
        if tt.any():
            by_day_beta, _, _ = fit(X[tt], y[tt], day[tt])
            for j, lag in enumerate(h):
                proxy_rows.append(dict(day=d, horizon_seconds=lag,
                                       ask_bp_per_1pct_top3=by_day_beta[-1,j],
                                       bid_bp_per_1pct_top3=by_day_beta[-2,j],
                                       observations=int(tt.sum())))
        if int(tr.sum()) < 100 or int((data.loc[tr, "ask_remove_pct"] > 0).sum()) < 25:
            for scenario in (prefix+"_projected_exponential", prefix+"_positive_lag_response"):
                for lag in HORIZONS:
                    kernel.append(dict(scenario=scenario,test_day=d,fit_through_day="",
                                       lag_seconds=lag,pressure_bp_per_1pct_top3=None,fit_status="unavailable"))
            continue
        cutoff = int(data.loc[tr, f"end_us_h{HORIZONS[-1]}"].max())
        next_origin = int(raw.loc[raw.day == d, "pre_decision_us"].min())
        fit_through = str(max(day[tr]))
        assert cutoff < next_origin and fit_through < d
        _, base, brank = fit(X[tr, :-1], y[tr], day[tr], X[tt, :-1] if tt.any() else None)
        aug_beta, aug, arank = fit(X[tr], y[tr], day[tr], X[tt] if tt.any() else None)
        response = aug_beta[-1]
        a, tau, mse = exp_fit(response, h)
        if tt.any():
            direct_mse = np.mean((y[tt] - aug)**2, axis=0)
            base_mse = np.mean((y[tt] - base)**2, axis=0)
            direct_mae = np.mean(np.abs(y[tt] - aug), axis=0)
            base_mae = np.mean(np.abs(y[tt] - base), axis=0)
            for j, lag in enumerate(h):
                fold.append(dict(test_day=d,fit_through_day=fit_through,horizon_seconds=lag,
                                 train_origins=int(tr.sum()),test_origins=int(tt.sum()),
                                 train_ask_coefficient_bp=response[j],test_day_ask_coefficient_bp=by_day_beta[-1,j],
                                 train_bid_coefficient_bp=aug_beta[-2,j],
                                 base_rmse_bp=np.sqrt(base_mse[j]),plus_ask_rmse_bp=np.sqrt(direct_mse[j]),
                                 base_mae_bp=base_mae[j],plus_ask_mae_bp=direct_mae[j],
                                 plus_ask_minus_base_mse_bp2=direct_mse[j]-base_mse[j]))
        diagnostics.append(dict(test_day=d,fit_through_day=fit_through, train_dates=len(set(day[tr])),
                                train_origins=int(tr.sum()), test_origins=int(tt.sum()),
                                latest_train_end_us=cutoff, earliest_test_pre_event_us=next_origin,
                                amplitude_bp_per_1pct_top3=a, projected_half_life_seconds=tau if a else None,
                                projection_rmse_bp=np.sqrt(mse), base_rank=brank, plus_ask_rank=arank))
        identity = dict(test_day=d,fit_through_day=fit_through,fit_status="available")
        # Both shapes use only earlier dates, with no repricing beyond
        # the longest supported horizon in this declared sensitivity.
        for lag in h:
            kernel.append(dict(**identity,scenario=prefix+"_projected_exponential",lag_seconds=int(lag),
                               pressure_bp_per_1pct_top3=a * np.exp2(-lag/tau)))
        for lag, bp in zip(h, response, strict=True):
            kernel.append(dict(**identity,scenario=prefix+"_positive_lag_response",lag_seconds=int(lag),
                               pressure_bp_per_1pct_top3=max(0., float(bp))))

    daily = pd.DataFrame(proxy_rows)
    oos = pd.DataFrame(fold)
    for lag, subset in daily.groupby("horizon_seconds", sort=True):
        result = oos[oos.horizon_seconds == lag]
        effects = subset.ask_bp_per_1pct_top3.to_numpy(float)
        bid = subset.bid_bp_per_1pct_top3.to_numpy(float)
        dates = subset.day.to_list()
        se = effects.std(ddof=1)/np.sqrt(len(effects))
        bound = stats.t.ppf(.975, len(effects)-1) * se
        mse_delta = result.plus_ask_minus_base_mse_bp2.to_numpy(float)
        test = exact_cluster_signflip(mse_delta, result.test_day)
        persistence_test = exact_cluster_signflip(effects, dates)
        metrics.append(dict(horizon_seconds=lag,dates=len(effects),walk_forward_test_dates=len(mse_delta),
                            equal_date_ask_beta_bp_per_1pct=effects.mean(),
                            approximate_ci_low=effects.mean()-bound,approximate_ci_high=effects.mean()+bound,
                            date_count_positive=int((effects > 0).sum()),
                            date_count_bid_negative=int((bid < 0).sum()),
                            equal_date_bid_beta_bp_per_1pct=bid.mean(),
                            mean_test_mse_delta=mse_delta.mean(),
                            test_days_helped=int((mse_delta < 0).sum()),
                            brmse_bp=np.sqrt(np.mean(result.base_rmse_bp**2)),
                            armse_bp=np.sqrt(np.mean(result.plus_ask_rmse_bp**2)),
                            effect_exploratory_p=persistence_test["conditional_p_value"],
                            oos_exploratory_p=test["conditional_p_value"]))
    m = pd.DataFrame(metrics)
    m["effect_holm_p"] = holm_adjust(m.effect_exploratory_p)
    m["oos_holm_p"] = holm_adjust(m.oos_exploratory_p)
    return (pd.DataFrame(coverage), daily, oos, m, pd.DataFrame(diagnostics), pd.DataFrame(kernel))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--horizons", nargs="+", type=int, default=[1,2,5])
    parser.add_argument("--prefix", default="strict")
    args = parser.parse_args()
    global HORIZONS, RETURNS
    HORIZONS = tuple(args.horizons)
    assert len(HORIZONS) >= 3 and HORIZONS == tuple(sorted(set(HORIZONS)))
    RETURNS = [f"mid_bp_post_h{h}" for h in HORIZONS]
    raw, data, size = read(args.input)
    reports = estimate(raw, data, args.prefix)
    names = ("estimation_coverage.csv", "daily_response.csv", "out_of_sample.csv",
             "response_summary.csv", "fold_decay_projection.csv", "empirical_kernel.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, report in zip(names, reports, strict=True):
        report.to_csv(args.output / name, index=False)
    manifest = dict(status="complete", raw_events=size, estimation_rows=len(data),
                    dates=sorted(data.day.unique().tolist()), horizon_seconds=HORIZONS,
                    fit_contract="constant best bid and ask on original event, common full horizon, controls include exact pre-event 1-second return", cohort=args.prefix,
                    zero_pressure_feedback_calibration="not possible: net book withdrawal proxy, no signed executions",
                    kernel="positive response clipped by lag and nonnegative exponential projection; conditional offline stress only",
                    source_sha256=sha(args.input), script_sha256=sha(Path(__file__)),
                    exports={name:sha(args.output/name) for name in names})
    (args.output / "estimation_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(reports[0].to_string(index=False))
    print(reports[3].to_string(index=False))
    print(reports[4].to_string(index=False))


if __name__ == "__main__":
    main()

