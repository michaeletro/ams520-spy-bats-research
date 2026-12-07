"""Summarize common-start replay results across child caps without modifying the input."""

import argparse
import gzip
from collections import defaultdict
from fractions import Fraction
from hashlib import file_digest, sha256
from itertools import product
import json
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
CAPS = (25, 50, 100)
DEADLINES = (300, 600, 900, 1800)
TRACKS = ("discrete_snapshot", "strict_history")
MODES = ("segment_resume_same_run_epoch", "strict_stop")
POLICIES = ("fastest_feasible", "twap", "current_book_persistence",
            "power_no_slopes", "power_slopes", "power_slope_changes",
            "flex_no_slopes", "flex_slopes", "flex_slope_changes")
CONTRASTS = (
    ("power", "levels_minus_base", "power_no_slopes", "power_slopes"),
    ("power", "changes_minus_levels", "power_slopes", "power_slope_changes"),
    ("power", "changes_minus_base", "power_no_slopes", "power_slope_changes"),
    ("flex", "levels_minus_base", "flex_no_slopes", "flex_slopes"),
    ("flex", "changes_minus_levels", "flex_slopes", "flex_slope_changes"),
    ("flex", "changes_minus_base", "flex_no_slopes", "flex_slope_changes"),
)
KEY = ["track", "operational_mode", "deadline_seconds", "cap", "policy", "program_id"]
IDENTITY = [
    "day", "start_grid_id", "start_ns", "start_us", "deadline_ns", "deadline_us",
    "arrival_midpoint", "target_quantity_exact", "research_cash_budget", "terminal_mark_grid_id",
    "terminal_mark_ns", "terminal_mark_us", "terminal_midpoint", "terminal_mark_available",
    "qualified_terminal_quote_available",
]
FILL_COUNTERS = (
    "positive_fills", "walking_fills", "fill_attempts", "fills_above_25", "fills_above_50",
    "requests_above_25", "requests_above_50", "decision_cap_above_25", "decision_cap_above_50",
)


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def atomic_csv(frame, path):
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)


def atomic_json(record, path):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def date_mean(outcomes, dates):
    if not len(outcomes):
        return np.nan
    values = pd.Series(np.asarray(outcomes, dtype=float), index=np.asarray(dates, dtype=str))
    return float(values.groupby(level=0).mean().mean())


def empirical_risk(losses, dates):
    """Exact date-balanced empirical 95th quantile and fractional upper-tail mean."""
    if not len(losses):
        return dict(mean_marked_bp=np.nan, var95_bp=np.nan, cvar95_bp=np.nan,
                    tail_starts=0, tail_dates=0)
    labels = np.asarray(dates, dtype=str)
    values = np.asarray(losses, dtype=float)
    if np.any(~np.isfinite(values)) or len(values) != len(labels):
        raise ValueError("Marked losses and date labels must be valid")
    unique, counts = np.unique(labels, return_counts=True)
    date_mass = lcm(*(int(count) for count in counts))
    unit = {day: date_mass // int(n) for day, n in zip(unique, counts)}
    weights = [unit[day] for day in labels]
    order = np.argsort(values, kind="stable")
    total_mass = date_mass * len(unique)
    quantile_num = 19 * total_mass
    cutoff = None
    cumulative = 0
    for i in order:
        cumulative += weights[i]
        if 20 * cumulative >= quantile_num:
            cutoff = values[i]
            break
    heavier = values > cutoff
    ties = values == cutoff
    weight_heavier = sum(w for w, hit in zip(weights, heavier) if hit)
    remaining = Fraction(total_mass, 20) - weight_heavier
    if remaining < 0 or remaining > sum(w for w, tie in zip(weights, ties) if tie):
        raise ValueError("Empirical CVaR tail did not reconcile")
    numerator = sum(float(values[i]) * weights[i] for i in np.flatnonzero(heavier))
    numerator += float(remaining) * cutoff
    contributors = heavier | ties if remaining > 0 else heavier
    return dict(mean_marked_bp=date_mean(values, labels), var95_bp=float(cutoff),
                cvar95_bp=float(numerator / (total_mass / 20)),
                tail_starts=int(contributors.sum()), tail_dates=int(len(set(labels[contributors]))))


def sign_flip(daily):
    """Exploratory two-sided whole-date sign flip against symmetry around zero."""
    daily = np.asarray(daily, dtype=float)
    if len(daily) < 5:
        return np.nan
    signs = np.asarray(list(product((-1.0, 1.0), repeat=len(daily))))
    return float(np.mean(np.abs(signs @ daily) >= abs(daily.sum()) - 1e-12))


def bool_column(frame, column):
    flags = frame[column].astype(str).str.lower().map({"true": True, "false": False})
    if flags.isna().any():
        raise ValueError(f"Replay contains an ambiguous {column}")
    return flags.astype(bool)


def load_cases(paths):
    numeric_strings = [*IDENTITY, "program_id", "executed_quantity_exact", "remaining_quantity_exact"]
    frames = []
    json_rows = []
    fill_sizes = defaultdict(list)
    hashes = {}
    for path in paths:
        if path.name.endswith(".json.gz"):
            raw = path.read_bytes()
            batch = json.loads(gzip.decompress(raw))
            meta = batch["meta"]
            batch_outcomes = batch["outcomes"]
            if len(batch_outcomes) != len(POLICIES) or {row["policy"] for row in batch_outcomes} != set(POLICIES):
                raise ValueError("Incomplete cap replay case batch")
            if any(row[k] != meta[k] for row in batch_outcomes for k in meta):
                raise ValueError("Case batch file and recorded identity disagree")
            json_rows.extend(batch_outcomes)
            base_key = (meta["track"], meta["operational_mode"], meta["deadline_seconds"], meta["child_cap"])
            for fill in batch["fills"]:
                if any(fill[k] != meta[k] for k in meta if k != "case_index"):
                    raise ValueError("Child fill grouped under the wrong case identity")
                q = float(fill["filled_quantity_exact"])
                if not 0 < q <= meta["child_cap"]:
                    raise ValueError("Child fill exceeds the replay cap")
                fill_sizes[(*base_key, fill["policy"])].append(q)
            resolved = path.resolve()
            source_key = resolved.relative_to(BASE) if resolved.is_relative_to(BASE) else resolved
            hashes[source_key.as_posix()] = sha256(raw).hexdigest()
        else:
            frame = pd.read_csv(path, dtype={column: "string" for column in numeric_strings},
                                float_precision="round_trip")
            frames.append(frame)
            hashes[path.name] = digest(path)
    if json_rows:
        frames.append(pd.DataFrame.from_records(json_rows))
    cases = pd.concat(frames, ignore_index=True)
    for source in ("child_cap", "child_cap_units", "child_max_units", "max_child_units", "max_child_quantity"):
        if "cap" not in cases and source in cases:
            cases = cases.rename(columns={source: "cap"})
    if "cap" not in cases:
        raise ValueError("Input is missing its explicit child-cap value")
    cases["cap"] = pd.to_numeric(cases["cap"]).astype(int)
    cases["deadline_seconds"] = pd.to_numeric(cases["deadline_seconds"]).astype(int)
    for field in ("completed", "terminal_mark_available", "qualified_terminal_quote_available"):
        if field in cases:
            cases[field] = bool_column(cases, field)
    for field in ("marked_shortfall_bps", "executed_shortfall_bps", "executed_quantity_exact",
                  "remaining_quantity_exact", "research_cash_spent", "research_cash_budget",
                  "expected_price_change_bps", "target_quantity_exact"):
        cases[field] = pd.to_numeric(cases[field])
    if (cases.duplicated(KEY).any() or not cases.cap.isin(CAPS).all()
            or not cases.policy.isin(POLICIES).all()):
        raise ValueError("Unexpected replay keys, cap or policy")
    if not cases.target_quantity_exact.eq(200).all() or not cases.expected_price_change_bps.eq(0).all():
        raise ValueError("Every case must have the same 200-unit target and zero price forecast")
    if not np.allclose(cases.executed_quantity_exact + cases.remaining_quantity_exact, 200,
                       rtol=0.0, atol=1e-10):
        raise ValueError("An executed quantity and residual do not reconcile to the target")
    if not cases.completed.eq(cases.remaining_quantity_exact.eq(0)).all():
        raise ValueError("The completion flag disagrees with remaining quantity")
    if not cases.research_cash_spent.le(cases.research_cash_budget + 1e-9).all():
        raise ValueError("A case exceeded its cash limit")
    if not cases.marked_shortfall_bps.notna().eq(cases.terminal_mark_available).all():
        raise ValueError("Marked shortfalls and mark availability disagree")
    return cases, fill_sizes, hashes


def validate_setting(rows, expected_start_count):
    splits = {(cap, policy): group.set_index("program_id", verify_integrity=True).sort_index()
              for (cap, policy), group in rows.groupby(["cap", "policy"], sort=True)}
    keys = set(product(CAPS, POLICIES))
    if set(splits) != keys or any(len(frame) != expected_start_count for frame in splits.values()):
        return None
    base = splits[(25, "fastest_feasible")]
    fields = [name for name in IDENTITY if name in base]
    for frame in splits.values():
        pd.testing.assert_frame_equal(base[fields], frame[fields], check_exact=True)
    return splits, base.index[base.terminal_mark_available]


def case_counts(frame, fill_sizes=None):
    outcome = {
        "mean_executed_units": float(frame.executed_quantity_exact.mean()),
        "mean_remaining_units": float(frame.remaining_quantity_exact.mean()),
    }
    for field in FILL_COUNTERS:
        if field in frame and frame[field].notna().all():
            outcome[field] = int(pd.to_numeric(frame[field]).sum())
    if "positive_fills" in outcome and "walking_fills" in outcome:
        positive = outcome["positive_fills"]
        walked = outcome["walking_fills"]
        if not 0 <= walked <= positive:
            raise ValueError("Walking child count cannot exceed positive child count")
        if positive:
            outcome["walking_fill_share"] = walked / positive
            outcome["mean_positive_fill_units"] = float(frame.executed_quantity_exact.sum()) / positive
    if fill_sizes:
        if len(fill_sizes) != outcome["positive_fills"] or not np.isclose(
                sum(fill_sizes), frame.executed_quantity_exact.sum(), rtol=0.0, atol=1e-8):
            raise ValueError("Child ledger does not reconcile to the recorded fill and unit count")
        outcome["median_positive_fill_units"] = float(np.median(fill_sizes))
        outcome["p95_positive_fill_units"] = float(np.quantile(fill_sizes, .95, method="inverted_cdf"))
        outcome["max_positive_fill_units"] = float(max(fill_sizes))
    return outcome


def compare(earlier, later, common_marks):
    """Paired loss changes; negative marked or executed deltas favor later policy."""
    day = earlier.day
    finished = earlier.completed & later.completed
    completed_delta = later.completed.astype(int) - earlier.completed.astype(int)
    mark0, mark1 = earlier.loc[common_marks], later.loc[common_marks]
    pair_delta = mark1.marked_shortfall_bps - mark0.marked_shortfall_bps
    daily_delta = pair_delta.groupby(mark0.day).mean()
    cv0 = empirical_risk(mark0.marked_shortfall_bps, mark0.day)["cvar95_bp"]
    cv1 = empirical_risk(mark1.marked_shortfall_bps, mark1.day)["cvar95_bp"]
    date_omissions = [
        empirical_risk(mark1.loc[mark1.day.ne(label), "marked_shortfall_bps"],
                       mark1.loc[mark1.day.ne(label), "day"])["cvar95_bp"]
        - empirical_risk(mark0.loc[mark0.day.ne(label), "marked_shortfall_bps"],
                         mark0.loc[mark0.day.ne(label), "day"])["cvar95_bp"]
        for label in daily_delta.index
    ] if len(daily_delta) > 1 else []
    return dict(
        starts=len(day), dates=day.nunique(), common_marked_starts=len(common_marks),
        marked_dates=daily_delta.size, completion_delta=int(completed_delta.sum()),
        date_balanced_completion_pct_delta=100 * date_mean(completed_delta, day),
        mean_marked_delta_bp=float(daily_delta.mean()),
        cvar95_delta_bp=cv1 - cv0,
        cvar95_omit_date_min_bp=min(date_omissions, default=np.nan),
        cvar95_omit_date_max_bp=max(date_omissions, default=np.nan),
        paired_date_signflip_p=sign_flip(daily_delta),
        common_completed_starts=int(finished.sum()), common_completed_dates=day[finished].nunique(),
        mean_executed_delta_common_complete_bp=date_mean(
            (later.executed_shortfall_bps - earlier.executed_shortfall_bps)[finished], day[finished]
        ),
    )


def differences(a0, b0, a1, b1, marked, base_effect, cap_effect):
    complete = a0.completed & b0.completed & a1.completed & b1.completed
    daily_loss = (
        b1.marked_shortfall_bps - a1.marked_shortfall_bps
        - b0.marked_shortfall_bps + a0.marked_shortfall_bps
    ).loc[marked].groupby(a0.loc[marked, "day"]).mean()
    marked_group = [group.loc[marked] for group in (a0, b0, a1, b1)]
    omitted = []
    for omitted_day in daily_loss.index if len(daily_loss) > 1 else ():
        tail = []
        for group in marked_group:
            sample = group.loc[group.day.ne(omitted_day)]
            tail.append(empirical_risk(sample.marked_shortfall_bps, sample.day)["cvar95_bp"])
        omitted.append((tail[3] - tail[2]) - (tail[1] - tail[0]))
    executed_at_cap = b1.executed_shortfall_bps - a1.executed_shortfall_bps
    executed_at_25 = b0.executed_shortfall_bps - a0.executed_shortfall_bps
    return {
        "starts": len(a0), "dates": a0.day.nunique(),
        "common_marked_starts": len(marked), "marked_dates": len(daily_loss),
        "completion_effect_change_count": cap_effect["completion_delta"] - base_effect["completion_delta"],
        "completion_effect_change_date_pct": (cap_effect["date_balanced_completion_pct_delta"]
                                             - base_effect["date_balanced_completion_pct_delta"]),
        "mean_marked_effect_change_bp": float(daily_loss.mean()),
        "cvar95_effect_change_bp": cap_effect["cvar95_delta_bp"] - base_effect["cvar95_delta_bp"],
        "mean_marked_effect_change_signflip_p": sign_flip(daily_loss),
        "cvar95_effect_change_omit_date_min_bp": min(omitted, default=np.nan),
        "cvar95_effect_change_omit_date_max_bp": max(omitted, default=np.nan),
        "common_completed_all_four": int(complete.sum()),
        "common_completed_dates": a0.day[complete].nunique(),
        "mean_executed_effect_change_common_complete_bp": date_mean(
            (executed_at_cap - executed_at_25)[complete], a0.day[complete]
        ),
    }


def summarize(cases, fill_sizes, expected_start_count, require_complete):
    settings = {}
    names = ["track", "operational_mode", "deadline_seconds"]
    for key, frame in cases.groupby(names, sort=True):
        valid = validate_setting(frame, expected_start_count)
        if valid is not None:
            settings[key] = valid
    expected_settings = len(TRACKS) * len(MODES) * len(DEADLINES)
    if not settings or (require_complete and set(settings) != {
            (track, mode, deadline) for track, mode, deadline in product(TRACKS, MODES, DEADLINES)
    }):
        raise ValueError(f"Expected {expected_settings} full matched settings, found {len(settings)}")
    support_by_track_mode = defaultdict(list)
    starts_by_track_mode = {}
    start_identity = ["day", "start_grid_id", "start_ns", "start_us", "arrival_midpoint"]
    for (track, mode, _), (splits, marked) in settings.items():
        start_keys = splits[(25, "fastest_feasible")][start_identity]
        prior = starts_by_track_mode.setdefault((track, mode), start_keys)
        pd.testing.assert_frame_equal(start_keys, prior, check_exact=True)
        support_by_track_mode[(track, mode)].append(set(marked))
    by_policy, contrasts, fixed_contrasts, changes, caps, support = [], [], [], [], [], []
    for key, (splits, marked) in settings.items():
        track, mode, deadline = key
        base = splits[(25, "fastest_feasible")]
        cutoffs = support_by_track_mode[(track, mode)]
        all_cutoff_ids = set.intersection(*cutoffs) if len(cutoffs) == len(DEADLINES) else set()
        all_cutoff = base.index[base.index.isin(all_cutoff_ids)]
        context = dict(zip(names, key))
        support.append({**context, "all_starts": len(base), "dates": base.day.nunique(),
                        "common_marked_starts": len(marked), "marked_dates": base.loc[marked, "day"].nunique(),
                        "all_deadline_marks": len(all_cutoff) if len(cutoffs) == len(DEADLINES) else None,
                        "all_deadline_marked_dates": base.loc[all_cutoff, "day"].nunique()
                        if len(cutoffs) == len(DEADLINES) else None})
        effects = {}
        for cap, policy in product(CAPS, POLICIES):
            group = splits[(cap, policy)]
            eligible = group.loc[marked]
            results = empirical_risk(eligible.marked_shortfall_bps, eligible.day)
            accrued = group.loc[all_cutoff]
            alternate = empirical_risk(accrued.marked_shortfall_bps, accrued.day)
            by_policy.append({
                **context, "cap": cap, "policy": policy, "starts": len(group), "dates": group.day.nunique(),
                "completed": int(group.completed.sum()),
                "date_balanced_completion_pct": 100 * date_mean(group.completed, group.day),
                "common_marked_starts": len(eligible), "marked_dates": eligible.day.nunique(),
                "completed_on_common_marked": int(eligible.completed.sum()),
                **results, "all_deadline_marked_starts": len(accrued),
                "all_deadline_marked_dates": accrued.day.nunique(),
                "all_deadline_mean_bp": alternate["mean_marked_bp"],
                "all_deadline_var95_bp": alternate["var95_bp"],
                "all_deadline_cvar95_bp": alternate["cvar95_bp"],
                "all_deadline_tail_starts": alternate["tail_starts"],
                "all_deadline_tail_dates": alternate["tail_dates"],
                **case_counts(group, fill_sizes.get((*key, cap, policy))),
            })
            if cap != 25:
                caps.append({**context, "cap": cap, "reference_cap": 25, "policy": policy,
                             **compare(splits[(25, policy)], group, marked)})
        for cap in CAPS:
            for family, effect, earlier, later in CONTRASTS:
                a, b = splits[(cap, earlier)], splits[(cap, later)]
                result = compare(a, b, marked)
                effects[(cap, family, effect)] = result
                detail = {**context, "cap": cap, "family": family, "contrast": effect,
                          "reference_policy": earlier, "policy": later}
                contrasts.append({**detail, **result})
                if len(cutoffs) == len(DEADLINES):
                    fixed_contrasts.append({**detail, **compare(a, b, all_cutoff)})
                if cap == 25:
                    continue
                changes.append({
                    **detail, "reference_cap": 25,
                    **differences(splits[(25, earlier)], splits[(25, later)], a, b, marked,
                                  effects[(25, family, effect)], result),
                })
    return {
        "summary_by_policy.csv": pd.DataFrame(by_policy),
        "paired_policy_contrasts.csv": pd.DataFrame(contrasts),
        "fixed_deadline_mark_contrasts.csv": pd.DataFrame(fixed_contrasts),
        "contrast_vs_cap25.csv": pd.DataFrame(changes),
        "policy_vs_cap25.csv": pd.DataFrame(caps),
        "matched_support.csv": pd.DataFrame(support),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="Replay JSON gzip batches or CSV")
    parser.add_argument("--batches", type=Path, default=BASE / "batches")
    parser.add_argument("--output", type=Path, default=BASE / "summary")
    parser.add_argument("--starts", type=int, default=53)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Emit only settings with all caps, policies and expected starts")
    options = parser.parse_args()
    paths = options.inputs or sorted(options.batches.rglob("*.json.gz"))
    if not paths:
        parser.error("No finalized replay batches found")
    cases, fill_sizes, hashes = load_cases(paths)
    results = summarize(cases, fill_sizes, options.starts, not options.allow_partial)
    options.output.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        atomic_csv(frame, options.output / name)
    ordered = sorted(hashes)
    sealed_hash = sha256("".join(hashes[key] + "\n" for key in ordered).encode("utf-8")).hexdigest()
    atomic_json({
        "finalized_batches": len(ordered),
        "finalized_batch_sha256_tree": sealed_hash,
        "complete_settings": len(results["matched_support.csv"]),
        "cost_orientation": "Positive is worse. The signed contrast is later policy minus reference.",
        "mark_intersection": "The mark flags and identities agree across all caps and policies "
        "within a track, continuity rule and deadline. Across-deadline estimates use the intersection.",
        "cvar": "Mean of the highest 5% of equal-date probability mass, including only the needed "
        "fraction of the cutoff. Tail counts include every observation with positive tie-adjusted mass.",
        "paired_tests": "Exploratory two-sided whole-date sign flips for marked mean changes. "
        "Values rely on symmetric date-level paired effects. Small date counts limit resolution. "
        "No p-values for fewer than five marked dates.",
        "conditional_completers": "Sensitivity only. Conditioning on completed cases omits "
        "starts for which one or more policies failed to complete.",
    }, options.output / "summary_provenance.json")


if __name__ == "__main__":
    main()
