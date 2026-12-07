"""Attribute marked shortfall and tail loss on the primary replay's fixed marks."""

import csv
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODE = "segment_resume_same_run_epoch"
TRACK = "discrete_snapshot"
CAPS = (25, 50, 100)
DEADLINES = (300, 600, 900, 1800)
COMPONENTS = ("timing", "spread", "walking", "adverse", "fees", "unfinished_mark")
FAMILIES = ("power", "flex")
ARMS = ("no_slopes", "slopes", "slope_changes")
FIELD = "marked_shortfall_bps"


def interval_summary(rows, component_attribution=False):
    values = np.array([row[FIELD] for row in rows])
    dates = np.array([row["day"] for row in rows])
    unique_dates, inverse, counts = np.unique(
        dates, return_inverse=True, return_counts=True
    )
    weights = 1 / (len(unique_dates) * counts[inverse])
    order = np.argsort(values, kind="stable")
    index = np.searchsorted(np.cumsum(weights[order]) + 1e-14, 0.95)
    cutoff = values[order[index]]
    tail = np.where(values > cutoff, weights, 0)
    at_cutoff = values == cutoff
    tail[at_cutoff] = (
        max(0.0, 0.05 - tail.sum())
        * weights[at_cutoff]
        / weights[at_cutoff].sum()
    )
    np.testing.assert_allclose(tail.sum(), 0.05, atol=1e-13, rtol=0)
    tail /= tail.sum()
    summary = {
        "mean_shortfall_bps": weights @ values,
        "cvar_bps": tail @ values,
        "tail_cases": np.count_nonzero(tail > 0),
        "tail_dates": len(set(dates[tail > 0])),
    }
    if component_attribution:
        components = np.array([[row[key + "_bps"] for key in COMPONENTS] for row in rows])
        np.testing.assert_allclose(components.sum(axis=1), values, atol=1e-10, rtol=0)
        means = weights @ components
        tails = tail @ components
        summary.update({f"mean_{key}_bps": avg for key, avg in zip(COMPONENTS, means)})
        summary.update({f"cvar_{key}_bps": avg for key, avg in zip(COMPONENTS, tails)})
    return summary


def load_batches():
    rows = {}
    fills = {}
    expected_policies = {
        f"{family}_{arm}" for family, arm in product(FAMILIES, ARMS)
    } | {"fastest_feasible", "twap", "current_book_persistence"}
    for cap, deadline in product(CAPS, DEADLINES):
        folder = ROOT / "batches" / str(cap) / str(deadline) / MODE / TRACK
        paths = sorted(folder.glob("*.json.gz"))
        if len(paths) != 53:
            raise RuntimeError(f"Waiting for {cap}/{deadline}. Found {len(paths)}/53 batches.")
        for path in paths:
            with gzip.open(path, "rt") as stream:
                batch = json.load(stream)
            outcomes = batch["outcomes"]
            assert len(outcomes) == 9
            assert {row["policy"] for row in outcomes} == expected_policies
            for fill in batch["fills"]:
                key = (cap, deadline, fill["policy"])
                mechanism = fills.setdefault(key, [])
                mechanism.append(fill)
            for row in outcomes:
                key = (cap, deadline, row["policy"])
                by_start = rows.setdefault(key, {})
                assert row["program_id"] not in by_start
                by_start[row["program_id"]] = row
    return rows, fills


def export(path, summaries):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def main():
    all_rows, all_fills = load_batches()
    start_ids = {frozenset(group) for group in all_rows.values()}
    assert len(start_ids) == 1 and len(next(iter(start_ids))) == 53
    mark_sets = {
        key: {pid for pid, row in group.items() if row["terminal_mark_available"]}
        for key, group in all_rows.items()
    }
    for deadline in DEADLINES:
        for key, marks in mark_sets.items():
            if key[1] == deadline:
                assert marks == mark_sets[25, deadline, "fastest_feasible"]
    fixed = sorted(set.intersection(*mark_sets.values()))
    assert len(fixed) == 39
    dates = sorted({all_rows[25, 300, "fastest_feasible"][pid]["day"] for pid in fixed})
    assert len(dates) == 6
    decompositions = []
    sensitivity = []
    child_usage = []
    for (cap, deadline, policy), group in sorted(all_rows.items()):
        material = [group[pid] for pid in fixed]
        fills = all_fills.get((cap, deadline, policy), [])
        assert len(fills) == sum(row["positive_fills"] for row in group.values())
        for name, filter_ids in (("all_starts", group.keys()), ("all_deadline_marks", set(fixed))):
            case_outcomes = [group[pid] for pid in filter_ids]
            case_fills = [fill for fill in fills if fill["program_id"] in filter_ids]
            sizes = [row["filled_quantity"] for row in case_fills]
            walking_fills = sum(fill["walking_notional"] > 1e-12 for fill in case_fills)
            assert walking_fills == sum(row["walking_fills"] for row in case_outcomes)
            child_usage.append(
                dict(
                    cap=cap, deadline_seconds=deadline, policy=policy, cohort=name,
                    starts=len(case_outcomes), decisions=sum(row["total_decisions"] for row in case_outcomes),
                    decision_cap_above_25=sum(row["decision_cap_above_25"] for row in case_outcomes),
                    requests_above_25=sum(row["requests_above_25"] for row in case_outcomes),
                    requests_above_50=sum(row["requests_above_50"] for row in case_outcomes),
                    positive_fills=len(sizes), fills_above_25=sum(q > 25 for q in sizes),
                    fills_above_50=sum(q > 50 for q in sizes), walking_fills=walking_fills,
                    walking_fills_above_25=sum(fill["walking_notional"] > 1e-12 and fill["filled_quantity"] > 25 for fill in case_fills),
                    positive_model_active_fills=sum(fill["decision_model_active"] for fill in case_fills),
                    model_active_fills_above_25=sum(fill["decision_model_active"] and fill["filled_quantity"] > 25 for fill in case_fills),
                    model_active_walking_fills=sum(fill["decision_model_active"] and fill["walking_notional"] > 1e-12 for fill in case_fills),
                    median_filled_units=np.median(sizes) if sizes else None,
                    p95_filled_units=np.quantile(sizes, .95) if sizes else None,
                    max_filled_units=max(sizes, default=0),
                )
            )
        dec = interval_summary(material, component_attribution=True)
        dec.update(
            {
                "completed_all_starts": sum(row["completed"] for row in group.values()),
                "completed_on_fixed_marks": sum(row["completed"] for row in material),
                "mean_wait_seconds": float(np.mean([row["target_wait_area_seconds"] for row in material])),
            }
        )
        decompositions.append(
            dict(cap=cap, deadline_seconds=deadline, policy=policy, marked_starts=39, marked_dates=6, **dec)
        )
    for cap, deadline, family, challenger in product(CAPS, DEADLINES, FAMILIES, ARMS[1:]):
        base = all_rows[cap, deadline, family + "_no_slopes"]
        challenger_rows = all_rows[cap, deadline, family + "_" + challenger]
        subset = lambda source, excluded: [
            source[pid] for pid in fixed if source[pid]["day"] != excluded
        ]
        diffs = {}
        for excluded in (None, *dates):
            ref = interval_summary(subset(base, excluded))
            challenger_result = interval_summary(subset(challenger_rows, excluded))
            diffs[excluded] = tuple(challenger_result[key] - ref[key] for key in ("mean_shortfall_bps", "cvar_bps"))
        means, tails = zip(*[diffs[day] for day in dates])
        sensitivity.append(
            dict(
                cap=cap, deadline_seconds=deadline, family=family, arm_vs_no_slopes=challenger,
                delta_mean_bps=diffs[None][0], delta_cvar_bps=diffs[None][1],
                omit_one_date_min_delta_mean_bps=min(means),
                omit_one_date_max_delta_mean_bps=max(means),
                omit_one_date_min_delta_cvar_bps=min(tails),
                omit_one_date_max_delta_cvar_bps=max(tails),
            )
        )
    completed_sensitivity = []
    for deadline, family in product(DEADLINES, FAMILIES):
        by_setting = {
            (cap, arm): all_rows[cap, deadline, family + "_" + arm]
            for cap, arm in product(CAPS, ARMS)
        }
        completed_sets = [
            {pid for pid, row in group.items() if row["completed"]}
            for group in by_setting.values()
        ]
        common = sorted(set.intersection(*completed_sets))
        days = {row["day"] for pid, row in by_setting[25, "no_slopes"].items() if pid in common}
        for (cap, arm), group in by_setting.items():
            cases = [group[pid] for pid in common]
            for row in cases:
                assert row["remaining_quantity"] == 0
            date_means = [
                np.mean([row["executed_shortfall_bps"] for row in cases if row["day"] == day])
                for day in sorted(days)
            ]
            completed_sensitivity.append(
                dict(
                    cap=cap, deadline_seconds=deadline, family=family, arm=arm,
                    completed_under_all_nine_settings=len(common),
                    completed_dates=len(days),
                    mean_completed_shortfall_bps=np.mean(date_means) if date_means else None,
                )
            )
    export(ROOT / "primary_child_size_usage.csv", child_usage)
    export(ROOT / "primary_all_caps_joint_completion.csv", completed_sensitivity)
    export(ROOT / "primary_shortfall_attribution.csv", decompositions)
    export(ROOT / "primary_slope_leave_one_date_out.csv", sensitivity)
    print(f"Wrote {len(decompositions)} attribution rows and {len(sensitivity)} date sensitivity rows.")


if __name__ == "__main__":
    main()

