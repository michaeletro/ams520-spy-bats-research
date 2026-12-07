"""Load sealed Q200 models and build causal features for a separate holdout."""

from __future__ import annotations

from argparse import ArgumentParser
from functools import partial
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

CHECKOUT = Path(__file__).resolve().parents[3]
RESEARCH = CHECKOUT / "research/liquidity_aware_hedging"
sys.path.insert(0, str(RESEARCH))

from orderbook import daily_gap_models as models
from orderbook.book_shape import spatial_statistics
from orderbook.daily_gap_data import load_gap_daily_source
from orderbook.long_deadline_forecasts import release_gate
from orderbook.minute_source import minute_point_qualified
from orderbook.zero_price_purchasing import FEATURE_ARMS

ARCHIVE = Path(os.environ.get("SPY_BATS_PRIVATE_STUDIES", Path.home() / "orderbook-analysis"))
MODEL_DIR = ARCHIVE / "gap-aware-purchasing-20261115/fits/Q200"
MANIFEST_SHA256 = "2d730241baa0ae9e20989c2dc3ee727e95e1f6e9a19fff77f12456477e6caf1b"
MODELS_SHA256 = "b47edc7b9edcc0b1f1d2164954c77db010f4e92025e2d423d4a00181d0a5280b"
PROTOCOL_SHA256 = "a18a62027279836aa93b8e64eb54e371ee386bebab16bcff2812b2d90318c47d"
THRESHOLD_FILE = ARCHIVE / "spy-child-cap-results-20261205/regime_summary/thresholds_by_date.csv"
THRESHOLD_SHA256 = "583d3f349b734e7f4c80aacda60b6ded246b3124450432585e4f4475148c0f9b"
UPPER_TERCILE = 0.7291981230289103
PARENT = 200.
DEVELOPMENT_CUTOFF = "2026-11-09"
EARLIER_EXTERNAL_CHECK = "2026-11-17"
LATEST_MODEL_DAY = {"strict_history": "2026-10-27", "discrete_snapshot": "2026-11-09"}
TRANSFER_SOURCE_SHA256 = {
    "long_deadline_forecasts.py": "9f533db79a90323e9054ea9f5bf98e80b8fc6c0961f808b84c7d702e1cc8bb72",
    "book_shape.py": "4bc6fe9a0926680eba1b632870e3a53a68db8858a63dbc45858097c08546970d",
    "minute_source.py": "aaadd3321d71c0657b450c1ada2deeab5e8b45e9cae9e5e546f649687b227ad4",
}


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify(path, sha256):
    if digest(path) != sha256.lower():
        raise ValueError(f"Archived artifact or source changed: {Path(path).name}")


def read_threshold():
    """Independent static threshold previously published for the November 9 fold."""
    verify(THRESHOLD_FILE, THRESHOLD_SHA256)
    row = pd.read_csv(THRESHOLD_FILE, float_precision="round_trip").set_index("date").loc[DEVELOPMENT_CUTOFF]
    if (row.threshold_source != "published_static_train_partition"
            or row.upper_tercile != UPPER_TERCILE or row.train_observations != 63862):
        raise ValueError("Published static threshold disagrees with pre-specified holdout cutoff")
    return {
        "field": "ask_slope_quantity_bps_per_1000",
        "unit": "bp per 1000 reported ask units",
        "upper_tercile": UPPER_TERCILE,
        "comparison": "strictly_greater",
        "training_dates": row.train_dates.split("|"),
        "training_observations": int(row.train_observations),
        "sha256": THRESHOLD_SHA256,
    }


def load_frozen_models():
    """Use the latest archived fit per track, with exact model and source checks."""
    manifest_path = MODEL_DIR / "manifest.json"
    verify(manifest_path, MANIFEST_SHA256)
    manifest = json.loads(manifest_path.read_text())
    if (manifest["quantity"] != int(PARENT)
            or manifest["frozen_protocol_sha256"] != PROTOCOL_SHA256):
        raise ValueError("Original sealed forecast model target or protocol changed")
    model_path = MODEL_DIR / "all_fitted.joblib"
    if MODELS_SHA256 != manifest["artifacts"][model_path.name]["sha256"]:
        raise ValueError("Sealed model manifest no longer matches the expected model")
    verify(model_path, MODELS_SHA256)
    fit_checks = MODEL_DIR / "code_sha256.json"
    verify(fit_checks, manifest["artifacts"][fit_checks.name]["sha256"])
    for original, sha256 in json.loads(fit_checks.read_text()).items():
        if Path(original).parent.name == "orderbook":
            verify(RESEARCH / "orderbook" / Path(original).name, sha256)
    for name, sha256 in TRANSFER_SOURCE_SHA256.items():
        verify(RESEARCH / "orderbook" / name, sha256)
    fitted = joblib.load(model_path)
    if set(fitted) != set(models.TRACKS):
        raise ValueError("Archived fit lacks one of the research tracks")
    releases = {}
    metadata = {}
    for track, release_set in fitted.items():
        last = max(release_set, key=lambda model: int(model["metadata"]["release_decision_us"]))
        details = last["metadata"]
        if (details["release_day"] != LATEST_MODEL_DAY[track]
                or details["frozen_protocol_sha256"] != PROTOCOL_SHA256
                or details["track"] != track or last["quantity"] != PARENT or last["forecast_seconds"] != 10
                or not np.array_equal(last["u"], np.linspace(0., 1., 21))
                or set(last["arms"]) != set(FEATURE_ARMS)):
            raise ValueError(f"Frozen forecast scope changed: {track}")
        expected_versions = {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
        if details["versions"] != expected_versions:
            raise ValueError("Run in the original NumPy, pandas and sklearn environment")
        for arm, names in FEATURE_ARMS.items():
            fit = last["arms"][arm]
            if tuple(fit["feature_names"]) != tuple(names) or set(fit["E_models"]) != {"power", "flex"}:
                raise ValueError(f"Archived predictor columns or family changed: {arm}")
        release_clock = int(details["release_decision_us"])
        train_clock = int(details["availability_label_us"])
        finish_clock = int(details["virtual_fit_finished_us"])
        if not train_clock <= finish_clock < release_clock:
            raise ValueError("Latest frozen model had not finished at its release")
        releases[track] = [last]
        metadata[track] = {
            "release_date": details["release_day"],
            "latest_label_date_ny": pd.Timestamp(train_clock, unit="us", tz="UTC").tz_convert("America/New_York").date().isoformat(),
            "train_origins": len(details["train_origin_ids"]),
            "validation_origins": len(details["validation_origin_ids"]),
            "forecast_seconds": last["forecast_seconds"],
            "nodes": len(last["u"]),
            "predictor_counts": {arm: len(last["arms"][arm]["feature_names"]) for arm in FEATURE_ARMS},
        }
    return releases, metadata


def current_ask_slope(row):
    """Rebuild the original current-snapshot slope from qualified top-ten ladders."""
    from orderbook.future_price_forecast import exact_midpoint
    from orderbook.cost_curve_data import _ladder

    if not minute_point_qualified(row):
        raise ValueError("Arrival is not a qualified current book")
    midpoint = float(exact_midpoint(row))
    prices, amounts, _ = _ladder(row["ask_ladder_json"], 10)
    _ladder(row["bid_ladder_json"], 10, bid=True)
    top_asks = list(zip(prices, amounts))
    statistics, distances, weights = spatial_statistics(top_asks, midpoint, False, 5.)
    cumulative = []
    total = 0.
    for weight in weights:
        total += float(weight)
        cumulative.append(total)
    xs, ys = cumulative, [float(value) for value in distances]
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    variance = sum((x-mx)**2 for x in xs)
    if math.sqrt(variance/len(xs)) <= 1e-10:
        raise ValueError("Arrival slope regressor lacks supported depth variation")
    beta = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / variance
    answer = beta / statistics["depth"] * 1000
    saved = float(row["ask_slope_quantity_bps_per_1000"])
    if not math.isclose(answer, saved, abs_tol=1e-9, rel_tol=1e-8):
        raise ValueError("Rebuilt current slope disagrees with the archived source")
    # Use original saved precision for the strict > boundary.
    return saved


def ask_is_steep(row):
    return current_ask_slope(row) > UPPER_TERCILE


def _handshake_dates(source, *, validation_only):
    days = source["source_identity"]["catalog_dates"]
    if not days or any(day <= DEVELOPMENT_CUTOFF for day in days):
        raise ValueError("Load only later daily exports for this holdout")
    if any(day == EARLIER_EXTERNAL_CHECK for day in days) and not validation_only:
        raise ValueError("November 17 is previously examined and excluded from the fresh holdout")
    if validation_only and days != [EARLIER_EXTERNAL_CHECK]:
        raise ValueError("Only the known November 17 matrix is allowed for an adapter smoke test")
    return days


def load_holdout(matrix, *, expected_manifest_sha256, validation_only=False):
    """Return verified original source, both track states, forecast callable and safe summary."""
    threshold = read_threshold()
    releases, release_summary = load_frozen_models()
    source = load_gap_daily_source(matrix, expected_manifest_sha256=expected_manifest_sha256)
    days = _handshake_dates(source, validation_only=validation_only)
    qualified = source["daily_frames"].loc[source["daily_frames"].snapshot_rth_eligible]
    slopes = qualified.apply(current_ask_slope, axis=1) if len(qualified) else pd.Series(dtype=float)
    coverage = {}
    data = {}
    cfg = models.base.AcquisitionConfig(quantity=PARENT)
    for track in models.TRACKS:
        state = models.prepare_track_data(source["frames"], track, config=cfg, sessions=source["sessions"])
        data[track] = state
        model = releases[track][0]
        available = 0
        features = state["features"]
        for day, rows in features.groupby("day"):
            if day <= model["metadata"]["release_day"]:
                raise ValueError("Eligible test dates must follow the frozen release dates")
            for grid in (rows.grid_id.iloc[0], rows.grid_id.iloc[-1]):
                selected, _, response = release_gate(state, [model], state["_rows"][grid], track=track, quantity=PARENT)
                if selected is not model or not response["available"]:
                    raise ValueError("Frozen release must mature before the whole test feature history")
            available += len(rows)
        coverage[track] = {
            "qualified_current_features": available,
            "all_ten_second_future_label_origins": len(state["origins"]),
        }
    provider = models.forecast_provider({(track, PARENT): state for track, state in data.items()},
                                        {(track, PARENT): fits for track, fits in releases.items()})
    summary = {
        "purpose": "adapter_smoke_test_only" if validation_only else "fresh_holdout_no_fit",
        "dates": days,
        "source_manifest_sha256": source["source_identity"]["manifest_sha256"],
        "frozen_model_manifest_sha256": MANIFEST_SHA256,
        "frozen_model_sha256": MODELS_SHA256,
        "release": release_summary,
        "threshold": threshold,
        "all_saved_snapshot_rows": len(source["frames"]),
        "qualified_rth_snapshots": len(qualified),
        "steep_current_books": int(slopes.gt(UPPER_TERCILE).sum()),
        "forecast_coverage": coverage,
        "fitted_new_models": 0,
    }
    return source, data, provider, summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--smoke-known-nov17", action="store_true")
    args = parser.parse_args()
    if args.matrix:
        if not args.manifest_sha256:
            parser.error("--matrix requires --manifest-sha256")
        _, data, provider, result = load_holdout(args.matrix, expected_manifest_sha256=args.manifest_sha256,
                                                  validation_only=args.smoke_known_nov17)
        for track, state in data.items():
            f = state["features"]
            if len(f):
                response = provider(state["_rows"][f.grid_id.iloc[len(f)//2]], track=track, quantity=PARENT)
                if not response["available"] or len(response["arms"]) != 3:
                    raise ValueError("Frozen archived forecast did not supply all six curves")
    else:
        _, releases = load_frozen_models()
        result = {"release": releases, "threshold": read_threshold(), "fitted_new_models": 0}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

