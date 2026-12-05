"""Refit archived time-causal models at new parent targets without changing gates."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

WORK = Path(__file__).resolve().parent
BASE = WORK.parents[1] / "dollar-models-20261205"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
import fit_dollars as fit


def main():
    ap = ArgumentParser()
    ap.add_argument("sizes", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = ap.parse_args()
    assert all(s in (1_250_000, 5_000_000) for s in args.sizes), args.sizes
    fit.OUT = WORK
    fit.TIERS = tuple(args.sizes)
    fit.models.FEATURE_ARMS = fit.FEATURE_ARMS

    source = fit.joblib.load(BASE / "fit_source.joblib")
    common = fit.build_common(source)
    fit.COMMON_GEOMETRY = common[2:]
    # Identical recorded grid-state predictors, verified by the historical qualification.
    source_points = WORK / "fit_points.joblib"
    if not source_points.exists():
        source_points.symlink_to(BASE / "fit_points.joblib")
    jobs, per, support = [], {}, []
    for size in args.sizes:
        data, schedule = fit.setup_tier(size, source, common)
        fit.FIT_INPUTS[size] = (data, schedule)
        jobs.extend((size, i) for i in range(len(schedule)))
        per[size] = ([], [])
        support.append({
            "dollars": size, "feature_origins": len(data["features"]), "full_label_origins": len(data["origins"]),
            "release_count": len(schedule), "days": [r["day"] for r in schedule],
        })
    (WORK / "fit_support.json").write_text(json.dumps(support, indent=2) + "\n")
    print(json.dumps(support), flush=True)
    fit.OUT = WORK
    import multiprocessing as mp
    with mp.get_context("fork").Pool(args.workers) as p:
        for diag, scores in p.imap_unordered(fit.fit_task, jobs):
            pieces = per[diag["tier"]]
            pieces[0].append(diag)
            pieces[1].extend(scores)
    for size, (diags, scores) in per.items():
        releases = fit.FIT_INPUTS[size][1]
        if not releases:
            continue
        fit.pd.DataFrame(diags).sort_values("day").to_csv(WORK / f"fit_{size}_releases.csv", index=False)
        fit.pd.DataFrame(scores).sort_values(["day", "validation_arm"]).to_csv(WORK / f"fit_{size}_validation.csv", index=False)
        model = [fit.joblib.load(WORK / f"fit_release_{size}_{r['day']}.joblib") for r in releases]
        fit.atomic_dump(WORK / f"fit_{size}.joblib", model)


if __name__ == "__main__":
    main()
