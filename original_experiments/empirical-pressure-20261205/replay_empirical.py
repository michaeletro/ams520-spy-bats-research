"""Reprice verified SPY/BATS replay fills with walk-forward quote-response kernels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import itertools
import json
from math import isclose, isfinite
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PRESSURE = ROOT.parent / "dollar-impact-20261205"
sys.path.insert(0, str(PRESSURE))
from impact_analysis import BASE, BENCH, CUTOFFS, MARKS, POLICIES, STUDY, TIERS
from impact_analysis import cash_cap, digest, equal_dates, load_depths, load_tier, marked_base, paired_test
from risk import cvar_intervals, weighted_risk
from orderbook.purchasing_inference import holm_adjust

ARMS = (BENCH, *POLICIES)
USD_EXCLUSION_SHA = "dad993a2136a30f4967f6ed53f802b27c91a0dd603c558d8bd8848386c570d81"
MARKS_SHA = "bc86db0feff3423706f9a9f2a36bc7111d9b1d93faf046831ed64e9940535b21"
VALID_FIT_STATUS = {"unavailable", "no_prior_data", "insufficient_history"}
DEADLINE_MAX = max(CUTOFFS)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def datestr(value):
    return date.fromisoformat(value).isoformat()


def safe_float(value):
    ans = float(value)
    if not isfinite(ans):
        raise ValueError("Expected finite pressure coefficients")
    return ans


def read_kernel(path):
    """Validate chronology, distinguish missing days from genuine zero fits, and interpolate lags."""
    required = {"scenario", "test_day", "fit_through_day", "lag_seconds",
                "pressure_bp_per_1pct_top3", "fit_status"}
    groups = defaultdict(list)
    for r in read_csv(path):
        if not required.issubset(r):
            raise ValueError(f"Kernel CSV requires: {sorted(required)}")
        scenario, test_day = r["scenario"].strip(), datestr(r["test_day"])
        if not scenario:
            raise ValueError("A scenario name is required")
        groups[scenario, test_day].append(r)
    provenance = {}
    per_scenario = defaultdict(dict)
    for (scenario, test_day), rows in sorted(groups.items()):
        states = {r["fit_status"].strip() for r in rows}
        cutoffs = {r["fit_through_day"].strip() for r in rows}
        if len(states) != 1 or len(cutoffs) != 1:
            raise ValueError(f"Inconsistent fit metadata: {scenario} {test_day}")
        fit_status, cutoff = states.pop(), cutoffs.pop()
        if cutoff and datestr(cutoff) >= test_day:
            raise ValueError(f"Kernel uses same-day or later information: {scenario} {test_day}")
        meta = dict(fit_status=fit_status, fit_through_day=cutoff or None)
        provenance[scenario, test_day] = meta
        has_values = any(r["pressure_bp_per_1pct_top3"].strip() for r in rows)
        if not has_values:
            if fit_status not in VALID_FIT_STATUS:
                raise ValueError(f"Missing fit strength needs unavailable status: {scenario} {test_day}")
            per_scenario[scenario].setdefault(test_day, None)
            continue
        if not cutoff or fit_status in VALID_FIT_STATUS or not fit_status:
            raise ValueError(f"A numeric kernel requires prior fit date and available status: {scenario} {test_day}")
        knots = {}
        for r in rows:
            lag_float = safe_float(r["lag_seconds"])
            lag, response = int(lag_float), safe_float(r["pressure_bp_per_1pct_top3"])
            if lag_float != lag or not 0 <= lag <= DEADLINE_MAX or response < 0 or lag in knots:
                raise ValueError(f"Invalid or duplicate lag/value: {scenario} {test_day}")
            knots[lag] = response
        times = np.array(sorted(knots))
        if times.min() > 1 or not np.any(times > 0):
            raise ValueError(f"Expected lags to start at zero or one second and cover lag 1: {scenario} {test_day}")
        response = np.interp(np.arange(DEADLINE_MAX + 1), times, [knots[t] for t in times], right=0.)
        response[0] = 0.  # Own-child execution already prices the immediately crossed ask ladder.
        per_scenario[scenario][test_day] = response
        meta.update(max_input_lag=int(times.max()), nonzero=bool(np.any(response)),
                    assumed_zero_after_last_input_knot=True)
    if not per_scenario:
        raise ValueError("At least one empirical kernel scenario is required")
    return dict(per_scenario), provenance


def pressure_cost(fills, arrival, response):
    """Arrival-notional bp paid because of pressure from earlier positive fills."""
    if len(fills) <= 1 or not np.any(response):
        return 0.
    rows = np.asarray([r[:4] for r in fills], dtype=float)
    raw_times, qty, depth, cash = rows.T
    times = raw_times.astype(np.intp)
    if (not np.array_equal(times, raw_times) or np.any(np.diff(times) <= 0)
            or times[0] <= 0 or times[-1] > DEADLINE_MAX
            or min(qty.min(), depth.min(), cash.min()) <= 0 or arrival <= 0):
        raise ValueError("Invalid certified fill timing, size, depth, or cash")
    size_by_second = np.zeros(times[-1] + 1)
    size_by_second[times] = 100 * qty / depth
    lag_limit = min(times[-1], len(response) - 1)
    impact = np.convolve(size_by_second, response[:lag_limit + 1])
    return float(np.dot(impact[times], cash / arrival))


def eligible_bp_delta(baseline, overlay):
    if baseline is None or overlay is None:
        return None
    return overlay - baseline


def averages(rows, values):
    if not rows:
        return None
    w, _ = equal_dates(rows)
    return float(w @ np.asarray(values))


def finite_limit(value):
    return value if isfinite(value) else None


def same_numbers(left, right):
    return isclose(left, right, abs_tol=1e-8, rel_tol=1e-9)


def tag(value):
    return "cheaper" if value < -1e-9 else "costlier" if value > 1e-9 else "equal"


def baseline_parity(path_rows, marks, comparisons):
    """Check original 53-start completion, announced marked sample, and paired mean."""
    count = Counter()
    common = [i for i, vals in marks.items() if all(vals[str(s)] is not None for s in CUTOFFS)]
    assert len(common) == 39 and len(marks) == 53
    parsed = dict(completion={}, risk={}, pairs={})
    for r in read_csv(comparisons / "completion.csv"):
        parsed["completion"][int(r["target_usd"]), int(r["deadline_min"])*60, r["policy"]] = r
    for r in read_csv(comparisons / "marked_risk.csv"):
        parsed["risk"][int(r["target_usd"]), int(r["deadline_min"])*60, r["policy"], r["mark"]] = r
    for r in read_csv(comparisons / "paired_completed_cost.csv"):
        if r["reference"] == BENCH:
            parsed["pairs"][int(r["target_usd"]), int(r["deadline_min"])*60, r["policy"]] = r
    for tier, deadline, policy in itertools.product(TIERS, CUTOFFS, ARMS):
        rows = [path_rows[tier, deadline, pid, policy] for pid in marks]
        assert len(rows) == 53
        assert sum(r["completed"] for r in rows) == int(parsed["completion"][tier, deadline, policy]["complete_count"])
        count["completion_rows"] += 1
        marked = [path_rows[tier, deadline, pid, policy] for pid in common]
        w, days = equal_dates(marked)
        assert len(set(days)) == 6
        for mark in MARKS:
            key = deadline if mark == "own_deadline" else 1800
            values = [marked_base(r, key, marks) for r in marked]
            if mark == "own_deadline":
                assert all(same_numbers(v, r["marked_loss_bp"]) for r, v in zip(marked, values, strict=True))
            risk = weighted_risk(values, w)
            ref = parsed["risk"][tier, deadline, policy, mark]
            assert all(same_numbers(v, float(ref[n])) for n, v in zip(("mean_bp", "var95_bp", "cvar95_bp"), risk, strict=True))
            count["marked_risk_rows"] += 1
        if policy == BENCH:
            continue
        matched = [(r, path_rows[tier, deadline, r["program_id"], BENCH]) for r in rows if r["completed"]]
        matched = [(r, f) for r, f in matched if f["completed"]]
        ref = parsed["pairs"][tier, deadline, policy]
        assert len(matched) == int(ref["paired_completed"])
        assert len({r["day"] for r, _ in matched}) == int(ref["paired_days"])
        delta = averages([r for r, _ in matched], [r["executed_bp"] - f["executed_bp"] for r, f in matched])
        assert same_numbers(delta, float(ref["delta_executed_bp"]))
        count["paired_completed_rows"] += 1
    return common, dict(count)


def base_stats(rows, marked, mark_time, marks, loaded):
    if not rows:
        return (None, None, None), (None, None, None)
    w, _ = equal_dates(rows)
    if marked:
        base = [marked_base(r, mark_time, marks) for r in rows]
    else:
        base = [r["executed_bp"] for r in rows]
    base = np.asarray(base)
    load = np.asarray([loaded[r["case_key"]] for r in rows])
    if marked:
        rb = weighted_risk(base, w)
        rs = weighted_risk(base + load, w)
    else:
        rb = (float(w @ base), None, None)
        rs = (float(w @ (base + load)), None, None)
    return rb, rs


def crossovers(mean_base_delta, mean_delta_per_multiplier, limit):
    """Open interval interior (ties at finite crossing endpoints) and first onset."""
    eps = 1e-12
    if abs(mean_delta_per_multiplier) < eps:
        return (0., finite_limit(limit)) if mean_base_delta < -eps else (None, None)
    root = -mean_base_delta / mean_delta_per_multiplier
    if mean_delta_per_multiplier < 0 and max(0., root) < limit:
        return max(0., root), finite_limit(limit)
    if mean_delta_per_multiplier > 0 and mean_base_delta < -eps:
        return 0., min(root, limit)
    return None, None


def assert_depth_checks(tier_tapes, depths):
    for ident, (r, fills) in tier_tapes.items():
        assert r["expected_price_change_bps"] == 0
        assert bool(r["qualified_deadline_mark"]) == (r["marked_loss_bp"] is not None)
        assert not fills or fills[-1][0] <= r["deadline_seconds"]
        for seconds, qty, top3, cash, session in fills:
            depth10, ref_top3 = depths[r["program_id"], seconds, session]
            assert same_numbers(ref_top3, top3) and qty <= min(25, .05 * depth10) + 1e-9
            assert seconds > 0 and qty > 0 and cash > 0


def score_scenario(name, kernels, tapes, cases, marks, common, budget, case_rows, metrics, paired):
    eligible_ids = sorted(pid for pid in marks if kernels.get(pid.split(":")[0]) is not None)
    common_fit = sorted(set(common).intersection(eligible_ids))
    loading = {}
    for ident, (row, fills) in tapes.items():
        kernel = kernels.get(row["day"])
        cost = pressure_cost(fills, row["arrival_notional"], kernel) if kernel is not None else None
        cap = cash_cap(row, cost) if cost is not None else None
        loading[ident] = cost
        budget[ident] = cap
        fits = cost is not None
        case_rows.append(dict(scenario=name, dollars=row["dollars"], deadline_minutes=row["deadline_seconds"]//60,
                              program_id=row["program_id"], day=row["day"], policy=row["policy"],
                              pressure_fit_available=fits, original_full_completion=row["completed"],
                              original_executed_bp=row["executed_bp"], original_marked_bp=row["marked_loss_bp"],
                              added_pressure_bp=cost, scenario_executed_bp=row["executed_bp"] + cost if fits and cap >= 1. else None,
                              scenario_marked_bp=(row["marked_loss_bp"] + cost) if fits and cap >= 1. and row["qualified_deadline_mark"] else None,
                              remains_affordable_at_scale_1=cap >= 1. if fits else None,
                              max_affordable_kernel_multiplier=finite_limit(cap) if fits else None))
    for tier, deadline in itertools.product(TIERS, CUTOFFS):
        group = {policy: {pid: cases[tier, deadline, pid, policy] for pid in marks} for policy in ARMS}
        for policy in ARMS:
            r = group[policy]
            identity = dict(scenario=name, dollars=tier, deadline_minutes=deadline//60, policy=policy)
            covered = [r[pid] for pid in eligible_ids]
            affordable = sum(budget[v["case_key"]] >= 1 for v in covered)
            affordable_complete = sum(v["completed"] and budget[v["case_key"]] >= 1 for v in covered)
            for mark in MARKS:
                marked = [r[pid] for pid in common_fit]
                all_affordable = all(budget[v["case_key"]] >= 1 for v in marked) and bool(marked)
                mark_t = deadline if mark == "own_deadline" else 1800
                base, stress = base_stats(marked, True, mark_t, marks, loading)
                if not all_affordable:
                    stress = (None, None, None)
                full_baseline = [r[pid] for pid in common]
                wb, _ = equal_dates(full_baseline)
                risk = weighted_risk([marked_base(r, mark_t, marks) for r in full_baseline], wb)
                metrics.append(dict(**identity, mark=mark, original_starts=len(marks),
                                    covered_starts=len(covered), original_completed=sum(v["completed"] for v in r.values()),
                                    covered_original_completed=sum(v["completed"] for v in covered),
                                    covered_paths_affordable=affordable, covered_completions_affordable=affordable_complete,
                                    original_marked_starts=len(common), covered_marked_starts=len(marked),
                                    covered_marked_dates=len({v["day"] for v in marked}),
                                    covered_marked_all_affordable=all_affordable,
                                    original_cohort_zero_pressure_mean_bp=risk[0], original_cohort_zero_pressure_var95_bp=risk[1],
                                    original_cohort_zero_pressure_cvar95_bp=risk[2],
                                    same_cohort_zero_pressure_mean_bp=base[0], same_cohort_zero_pressure_var95_bp=base[1],
                                    same_cohort_zero_pressure_cvar95_bp=base[2],
                                    proxy_mean_bp=stress[0], proxy_var95_bp=stress[1], proxy_cvar95_bp=stress[2],
                                    proxy_minus_identical_cohort_baseline_cvar95_bp=eligible_bp_delta(base[2], stress[2])))
            if policy == BENCH:
                continue
            f = group[BENCH]
            original_done = [pid for pid in marks if r[pid]["completed"] and f[pid]["completed"]]
            eligible_done = sorted(set(original_done).intersection(eligible_ids))
            for mark in ("matched_completed", *MARKS):
                if mark == "matched_completed":
                    ids = eligible_done
                    left, right = [r[p]["executed_bp"] for p in ids], [f[p]["executed_bp"] for p in ids]
                else:
                    ids = common_fit
                    mark_t = deadline if mark == "own_deadline" else 1800
                    left = [marked_base(r[p], mark_t, marks) for p in ids]
                    right = [marked_base(f[p], mark_t, marks) for p in ids]
                paffordable = [min(budget[r[p]["case_key"]], budget[f[p]["case_key"]]) for p in ids]
                limit = min(paffordable) if ids else 0
                base = np.asarray(left) - np.asarray(right)
                rl = np.array([loading[r[p]["case_key"]] for p in ids])
                fl = np.array([loading[f[p]["case_key"]] for p in ids])
                load_delta = rl - fl
                w, days = equal_dates([r[p] for p in ids])
                base_mean = float(w @ base) if ids else None
                mean_effect = float(w @ load_delta) if ids else None
                stressed_mean = base_mean + mean_effect if ids and limit >= 1 else None
                start, end = crossovers(base_mean, mean_effect, limit) if ids else (None, None)
                before, after, tail_start, tail_intervals = None, None, None, ""
                if ids and mark != "matched_completed":
                    before = weighted_risk(left, w)[2] - weighted_risk(right, w)[2]
                    if limit >= 1:
                        after = weighted_risk(left + rl, w)[2] - weighted_risk(right + fl, w)[2]
                    domain = limit if isfinite(limit) else 1.
                    intervals = cvar_intervals(left, rl, right, fl, w, domain)
                    tail_start = intervals[0][0] if intervals else None
                    tail_intervals = json.dumps(intervals)
                paired.append(dict(**identity, reference=BENCH, cohort=mark,
                                   original_pair_count=len(original_done) if mark == "matched_completed" else len(common),
                                   covered_pair_count=len(ids), covered_pair_dates=len(set(days)),
                                   affordable_pairs_at_scale_1=sum(cap >= 1 for cap in paffordable),
                                   identical_cohort_baseline_mean_delta_bp=base_mean,
                                   mean_delta_due_to_pressure_bp=mean_effect, scale_1_mean_delta_bp=stressed_mean,
                                   original_full_cohort_mean_delta_bp=averages(
                                       [r[p] for p in (original_done if mark == "matched_completed" else common)],
                                       [r[p]["executed_bp"] - f[p]["executed_bp"] for p in original_done] if mark == "matched_completed"
                                       else [marked_base(r[p], mark_t, marks) - marked_base(f[p], mark_t, marks) for p in common]),
                                   scale_1_mean_costlier_or_cheaper=tag(stressed_mean) if stressed_mean is not None else "",
                                   mean_cheaper_from_kernel_multiplier=start, mean_cheaper_through_kernel_multiplier=end,
                                   same_cohort_baseline_cvar95_delta_bp=before, scale_1_cvar95_delta_bp=after,
                                   scale_1_cvar_costlier_or_cheaper=tag(after) if after is not None else "",
                                   cvar_first_cheaper_kernel_multiplier=tail_start, cvar_cheaper_multiplier_intervals=tail_intervals,
                                   cohort_max_affordable_kernel_multiplier=finite_limit(limit),
                                   scale_1_mean_pair_signflip_p=paired_test(base + load_delta, days, w)
                                   if stressed_mean is not None else None))
    return dict(eligible_starts=len(eligible_ids), common_mark_starts=len(common_fit),
                missing_days=sorted({pid.split(":")[0] for pid in marks if pid not in eligible_ids}),
                eligible_days=sorted({pid.split(":")[0] for pid in eligible_ids}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kernel", type=Path)
    cli.add_argument("--output", type=Path, default=ROOT / "replay")
    args = cli.parse_args()
    kernels, provenance = read_kernel(args.kernel)
    tapes = {}
    seal = json.loads((PRESSURE / "fill_tape_manifest.json").read_text())
    independent = json.loads((PRESSURE / "fill_tape_independent_validation.json").read_text())
    assert seal["status"] == "complete" and independent["status"] == "passed"
    for tier in TIERS:
        paths, digest_tape = load_tier(tier)
        assert digest_tape == seal["tier_audits"][str(tier)]["sha256"]
        assert digest_tape == next(r["fills_sha256"] for r in independent["checks"] if r["tier"] == tier)
        tapes.update(paths)
    depths, depths_sha = load_depths()
    assert depths_sha == independent["depth_sha256"]
    assert_depth_checks(tapes, depths)
    marks_path = BASE / "dollar_terminal_marks.json"
    assert digest(marks_path) == MARKS_SHA
    marks = json.loads(marks_path.read_text())
    excluded = STUDY / "replay-outcomes-10000000.jsonl"
    assert digest(excluded) == USD_EXCLUSION_SHA
    excluded_rows = [json.loads(line) for line in excluded.read_text().splitlines()]
    assert len(excluded_rows) == 53 * 4 * 8 and not any(r["admissible"] for r in excluded_rows)
    cases = {key: {**r, "case_key": key} for key, (r, _) in tapes.items()}
    common, controls = baseline_parity(cases, marks, STUDY / "comparison")
    case_rows, metrics, paired, summaries = [], [], [], {}
    for name, dated in kernels.items():
        if set(dated) - {r["day"] for r in cases.values()}:
            raise ValueError("Kernel has a test date outside the original replay dates")
        summaries[name] = score_scenario(name, dated, tapes, cases, marks, common, {},
                                         case_rows, metrics, paired)
    pvalues = [np.nan if r["scale_1_mean_pair_signflip_p"] is None else r["scale_1_mean_pair_signflip_p"]
               for r in paired]
    for row, adjusted in zip(paired, holm_adjust(pvalues), strict=True):
        row["scale_1_mean_pair_holm_p"] = finite_limit(adjusted)
    args.output.mkdir(exist_ok=True, parents=True)
    write_csv(args.output / "empirical_replay_cases.csv", case_rows)
    write_csv(args.output / "empirical_replay_policies.csv", metrics)
    write_csv(args.output / "empirical_replay_pairs.csv", paired)
    manifest = dict(status="complete", pressure_scope="nonnegative lagged quote-response proxy, fixed fills, no causal market-impact identification",
                    base_programs=len(marks), baseline_common_marked_starts=len(common),
                    original_positive_fills=sum(len(fills) for _, fills in tapes.values()),
                    reference_paths=len(tapes), excluded_target_usd=10000000, excluded_target_starts=53,
                    preserved_baseline_rows_verified=controls, tape_manifest_sha256=digest(PRESSURE / "fill_tape_manifest.json"),
                    baseline_mark_sha256=MARKS_SHA, depth_sha256=depths_sha, verified_eligibility_hash=USD_EXCLUSION_SHA,
                    kernel_sha256=digest(args.kernel), scenarios=summaries,
                    pairing_inference="date sign flips across adjusted eligible comparisons, rank changes are exploratory",
                    lag_handling="own-child lag zero excluded; linear interpolation between empirical points; assumed zero after each final knot",
                    fit_provenance={f"{name}|{day}": summary for (name, day), summary in provenance.items()},
                    scenario_context="one fitted proxy kernel unit; no recourse when payment would exceed original cash; residual marked on observed midpoint",
                    per_case_output=len(case_rows), per_policy_output=len(metrics), paired_output=len(paired))
    (args.output / "empirical_replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(scenarios=summaries, controls=controls, case_rows=len(case_rows), metrics=len(metrics), paired=len(paired))))


if __name__ == "__main__":
    main()

