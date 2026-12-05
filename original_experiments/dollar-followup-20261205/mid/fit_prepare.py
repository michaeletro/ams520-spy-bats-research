"""Rebuild the original causal source gate and state from the pinned archive."""
from pathlib import Path
import os
import sys
import time
import joblib

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ANALYSIS = OUT.parent.parent
sys.path.insert(0, str(ANALYSIS / "minute-deadline-purchasing-20261115"))
from minute_study_support import EXPORT, EXPORT_SHA, protocol
from orderbook import daily_gap_models as models
from orderbook.daily_gap_data import load_gap_daily_source


def main():
    start = time.monotonic()
    protocol()
    source = load_gap_daily_source(EXPORT, expected_manifest_sha256=EXPORT_SHA)
    assert len(source["frames"]) == 104477 and len(source["sessions"]) == 117
    # A 1-share minimum only supplies quantity-invariant source state here.
    # The tier fit gates below independently require its exact parent capacity
    # at every past and future row before calibrating any label.
    config = models.base.AcquisitionConfig(quantity=1.0, quantity_quantum=1.0)
    prepared = models.prepare_track_data(source["frames"], "discrete_snapshot", config=config,
                                         sessions=source["sessions"])
    path = OUT / "fit_source.joblib.part"
    joblib.dump(prepared, path, compress=3)
    os.replace(path, OUT / "fit_source.joblib")
    prepared["coverage"].to_csv(OUT / "fit_source_coverage.csv", index=False)
    print("Original source gates prepared", len(prepared["features"]), len(prepared["origins"]),
          round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
