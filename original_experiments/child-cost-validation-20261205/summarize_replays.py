"""Validate the matched replays and export aggregate results for the addendum."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

DEADLINES = (300, 600, 900, 1800)
MODES = ("strict_stop", "segment_resume_same_run_epoch")
TRACKS = ("strict_history", "discrete_snapshot")
CONTROL = ("fastest_feasible", "twap")
KEYS = ["program_id", "policy"]
IDENTITY = [
    "day", "start_grid_id", "start_ns", "start_us", "deadline_ns", "deadline_us",
    "arrival_midpoint", "target_quantity_exact", "research_cash_budget",
    "terminal_mark_grid_id", "terminal_mark_ns", "terminal_mark_us", "terminal_midpoint",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def indexed(paths):
    df = pd.concat([pd.read_csv(p, dtype={key: "string" for key in KEYS + IDENTITY}) for p in paths])
    df = df.set_index(KEYS, verify_integrity=True).sort_index()
    for key in ("completed", "terminal_mark_available"):
        if not df[key].isin([True, False]).all():
            raise ValueError(f"Missing explicit {key} flag")
    if not df.expected_price_change_bps.eq(0).all():
        raise ValueError("A replay used a nonzero directional forecast")
    if not df.research_cash_spent.le(df.research_cash_budget.astype(float)).all():
        raise ValueError("Research cash exceeded its limit")
    if not df.completed.eq(df.remaining_quantity_exact.astype(float).eq(0)).all():
        raise ValueError("Completion contradicts exact residual")
    return df


def exact_signflip(day_differences):
    """Two-sided sign randomization assuming independent, symmetric date effects."""
    observed = np.asarray(day_differences, dtype=float)
    signs = np.asarray(list(product((-1., 1.), repeat=len(observed))))
    return float(np.mean(np.abs(signs @ observed) >= abs(observed.sum()) - 1e-12))


def summarize_loss(rows, engine):
    if rows.empty:
        return (np.nan, np.nan, np.nan, 0, 0)
    x = rows.marked_shortfall_bps.astype(float)
    days = rows.day.to_numpy(dtype=str)
    weights = engine.date_balanced_weights(days)
    tail = engine.empirical_cvar(x, .95, weights, days)
    return (tail["empirical_mean"], tail["var"], tail["cvar"],
            tail["tail_observed_cases"], tail["tail_observed_dates"])


def common_marks(data):
    flags = data.terminal_mark_available.unstack("policy")
    if flags.isna().any().any() or flags.nunique(axis=1).ne(1).any():
        raise ValueError("Policies do not share a single mark status")
    return set(flags.index[flags.all(axis=1)])


def select(df, ids):
    return df.loc[df.index.isin(ids)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "research/liquidity_aware_hedging"))
    from orderbook import purchasing_inference as engine

    manifest = json.loads((args.archive / "manifest.json").read_text())
    scenarios = {}
    all_cutoff_marks = {}
    validated_replayed_paths = 0
    for T, mode, track in product(DEADLINES, MODES, TRACKS):
        scenario = (T, mode, track)
        original = args.archive / f"D{T}/{mode}/{track}/risk0_fee0/outcomes.csv.gz"
        expected_artifact = manifest["artifacts"][original.relative_to(args.archive).as_posix()]
        if expected_artifact["sha256"] != digest(original) or expected_artifact["bytes"] != original.stat().st_size:
            raise ValueError("Original result does not match the sealed study")
        old = indexed([original])
        assert len(old) == 53 * 9 and old.day.nunique() == 8
        all_cutoff_marks.setdefault((mode, track), []).append(common_marks(old))
        root = args.replay / "batches"
        suffix = f"{T}/{mode}/{track}"
        samples = sorted((root / "original_parent_increment" / suffix).glob("*.csv.gz"))
        if samples:
            replayed = indexed(samples)
            expected = old.loc[replayed.index]
            for key in IDENTITY + ["completed", "remaining_quantity_exact", "qualified_terminal_quote_available"]:
                assert replayed[key].fillna("").equals(expected[key].fillna("")), key
            for key in ["executed_shortfall_bps", "marked_shortfall_bps", "research_cash_spent"]:
                assert np.allclose(replayed[key], expected[key], rtol=0, atol=1e-10, equal_nan=True), key
            validated_replayed_paths += len(replayed)
        paths = sorted((root / "child_from_touch" / suffix).glob("*.csv.gz"))
        if len(paths) != 53:
            continue
        touch = indexed(paths)
        target = old.loc[~old.index.get_level_values("policy").isin(CONTROL)]
        assert touch.index.equals(target.index)
        assert touch[IDENTITY].fillna("").equals(target[IDENTITY].fillna(""))
        assert touch.terminal_mark_available.equals(target.terminal_mark_available)
        filled_invariant = old.loc[old.index.get_level_values("policy").isin(CONTROL)]
        touch = pd.concat([touch, filled_invariant]).sort_index()
        assert touch.index.equals(old.index)
        scenarios[scenario] = (old, touch, common_marks(old))
    results, paired, date_details = [], [], []
    for (T, mode, track), (old, touch, marked_ids) in scenarios.items():
        common = dict(deadline_seconds=T, mode=mode, track=track)
        common_all = set.intersection(*all_cutoff_marks[(mode, track)])
        assert common_all.issubset(marked_ids)
        for policy in old.index.get_level_values("policy").unique():
            a = old.xs(policy, level="policy")
            b = touch.xs(policy, level="policy")
            assert set(a.index) == set(b.index)
            a_mark, b_mark = select(a, marked_ids), select(b, marked_ids)
            q = {**common, "policy": policy, "starts": len(a),
                 "start_dates": a.day.nunique(), "marks": len(a_mark),
                 "marked_dates": a_mark.day.nunique()}
            for rule, group, marks in [("original", a, a_mark), ("child_from_touch", b, b_mark)]:
                m, v, c, tail_cases, tail_dates = summarize_loss(marks, engine)
                all_marks = select(group, common_all)
                m_all, _, c_all, _, _ = summarize_loss(all_marks, engine)
                results.append({**q, "rule": rule, "completed": int(group.completed.sum()),
                                "marked_completed": int(marks.completed.sum()),
                                "mean_marked_bp": m, "var95_bp": v, "cvar95_bp": c,
                                "all_cutoff_marks": len(all_marks),
                                "all_cutoff_marked_dates": all_marks.day.nunique(),
                                "mean_all_cutoff_marked_bp": m_all, "cvar95_all_cutoff_bp": c_all,
                                "tail_starts": tail_cases, "tail_dates": tail_dates,
                                "mean_residual_units": group.remaining_quantity.mean(),
                                "mean_sq_wait_seconds": group.unfilled_squared_quantity_seconds.mean() / 200**2})
            finished = a.completed & b.completed
            both = pd.DataFrame({
                "executed_delta": b.executed_shortfall_bps - a.executed_shortfall_bps,
                "marked_delta": b.marked_shortfall_bps - a.marked_shortfall_bps,
                "finished": finished, "day": a.day,
                "complete_delta": b.completed.astype(int) - a.completed.astype(int),
            })
            md = both.loc[both.index.isin(marked_ids)].groupby("day").marked_delta.mean()
            fd = both.loc[finished].groupby("day").executed_delta.mean()
            cv0 = summarize_loss(a_mark, engine)[2]
            cv1 = summarize_loss(b_mark, engine)[2]
            omi = [summarize_loss(b_mark[b_mark.day.ne(d)], engine)[2]
                   - summarize_loss(a_mark[a_mark.day.ne(d)], engine)[2]
                   for d in md.index] if len(md) > 1 else []
            valid_effect = len(md) >= 5
            if policy in CONTROL:
                valid_effect = False
            paired.append({**q, "completion_delta": int(both.complete_delta.sum()),
                           "marked_mean_delta_bp": md.mean(),
                           "marked_mean_signflip_p": exact_signflip(md) if valid_effect else np.nan,
                           "marked_cvar_delta_bp": cv1 - cv0,
                           "all_cutoff_cvar_delta_bp": summarize_loss(select(b, common_all), engine)[2]
                               - summarize_loss(select(a, common_all), engine)[2],
                           "marked_cvar_leave_date_min_bp": min(omi, default=np.nan),
                           "marked_cvar_leave_date_max_bp": max(omi, default=np.nan),
                           "joint_completions": int(finished.sum()),
                           "joint_completion_dates": len(fd),
                           "joint_completion_mean_delta_bp": fd.mean()})
            for day, day_group in both.groupby("day"):
                date_details.append({**common, "policy": policy, "date": day,
                    "starts": len(day_group), "completion_delta": int(day_group.complete_delta.sum()),
                    "marks": int(day_group.marked_delta.notna().sum()),
                    "mean_marked_delta_bp": day_group.marked_delta.mean(),
                    "joint_completions": int(day_group.finished.sum()),
                    "joint_completion_mean_delta_bp": day_group.loc[day_group.finished].executed_delta.mean()})
    pairs = pd.DataFrame(paired)
    if len(pairs):
        for index in pairs.groupby(["mode", "track"]).groups.values():
            pvalues = pairs.loc[index, "marked_mean_signflip_p"].dropna().sort_values()
            # Only report a family-wide correction after all 4 deadlines are available.
            if len(pvalues) != 28:
                continue
            correction = np.minimum(1., np.maximum.accumulate(
                pvalues.to_numpy() * np.arange(len(pvalues), 0, -1)))
            pairs.loc[pvalues.index, "holm_marked_mean_p"] = correction
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output / "replay_by_policy.csv", index=False)
    pairs.to_csv(args.output / "replay_paired_comparison.csv", index=False)
    pd.DataFrame(date_details).to_csv(args.output / "replay_paired_by_date.csv", index=False)
    print(f"{len(scenarios)}/16 scenarios complete and matched; {validated_replayed_paths} original paths independently reproduced.")


if __name__ == "__main__":
    main()
