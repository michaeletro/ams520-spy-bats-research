"""Verify aggregate metrics from completed batches with rational tail weights."""
import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIMARY_MODE = "segment_resume_same_run_epoch"
PRIMARY_TRACK = "discrete_snapshot"
FOCUS = (300, 600, 900, 1800)
CAPS = (25, 50, 100)


def loss_summary(data):
    if data.empty:
        return np.nan, np.nan, np.nan
    dates = data.day.value_counts().to_dict()
    weights = [Fraction(1, len(dates)*dates[day]) for day in data.day]
    values = data.marked_shortfall_bps.to_numpy()
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    tail = Fraction(1,20)
    cvar_sum = 0.0
    for index in order:
        take = min(weights[index], tail)
        cvar_sum += float(take) * values[index]
        tail -= take
        if tail == 0:
            break
    assert tail == 0
    var_order = list(reversed(order))
    mass = Fraction(0)
    for index in var_order:
        mass += weights[index]
        if mass >= Fraction(19,20):
            var = values[index]
            break
    average = sum(float(w)*x for w,x in zip(weights,values))
    return average, var, cvar_sum*20


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10,equal_nan=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary",type=Path,default=ROOT/"summary")
    args = ap.parse_args()
    released = pd.read_csv(args.summary/"summary_by_policy.csv")
    support = pd.read_csv(args.summary/"matched_support.csv")
    group_fields = ["track","operational_mode","deadline_seconds"]
    case_tables = {}
    for cap in CAPS:
        for track,mode,deadline in support[group_fields].itertuples(index=False,name=None):
            cases=[]
            files=sorted((ROOT/f"batches/{cap}/{deadline}/{mode}/{track}").glob("*.json.gz"))
            assert len(files)==53
            for path in files:
                with gzip.open(path,"rt") as f:
                    cases.extend(json.load(f)["outcomes"])
            case_tables[track,mode,deadline,cap] = pd.DataFrame.from_records(cases)
    marked_by_track_mode = defaultdict(list)
    for row in support.itertuples(index=False):
        frames = [case_tables[row.track,row.operational_mode,row.deadline_seconds,cap] for cap in CAPS]
        groups = [set(case.groupby("policy").get_group("fastest_feasible").query("terminal_mark_available").program_id) for case in frames]
        assert all(group == groups[0] for group in groups)
        marked_by_track_mode[row.track,row.operational_mode].append(groups[0])
    keys = ["track","operational_mode","deadline_seconds","cap","policy"]
    checked = 0
    for row in released.itertuples(index=False):
        track, mode, deadline, cap, policy = [getattr(row,key) for key in keys]
        cases = case_tables[track,mode,deadline,cap].query("policy == @policy")
        assert len(cases) == len(cases.program_id.unique()) == row.starts == 53
        within = cases[cases.terminal_mark_available]
        across = cases[cases.program_id.isin(set.intersection(*marked_by_track_mode[track,mode]))]
        assert len(within) == row.common_marked_starts
        assert len(across) == row.all_deadline_marked_starts
        assert row.completed == cases.completed.sum()
        assert row.completed_on_common_marked == within.completed.sum()
        close(loss_summary(within),[row.mean_marked_bp,row.var95_bp,row.cvar95_bp])
        close(loss_summary(across)[::2],[row.all_deadline_mean_bp,row.all_deadline_cvar95_bp])
        close(row.date_balanced_completion_pct, 100 * cases.groupby("day").completed.mean().mean())
        checked += 1
    interactions = pd.read_csv(args.summary / "contrast_vs_cap25.csv")
    for row in interactions.itertuples(index=False):
        track,mode,deadline = row.track,row.operational_mode,row.deadline_seconds
        frames = [case_tables[track,mode,deadline,cap].set_index(["program_id","policy"])
                  for cap in (25,row.cap)]
        a0,b0,a1,b1 = [
            frame.xs(policy,level="policy").sort_index()
            for frame in frames for policy in (row.reference_policy,row.policy)
        ]
        paired = [a0,b0,a1,b1]
        assert all(a0.index.equals(frame.index) for frame in paired)
        assert all(a0.terminal_mark_available.equals(frame.terminal_mark_available) for frame in paired)
        marked = [frame.query("terminal_mark_available") for frame in paired]
        loss = [loss_summary(frame) for frame in marked]
        mean = (loss[3][0]-loss[2][0]) - (loss[1][0]-loss[0][0])
        tail = (loss[3][2]-loss[2][2]) - (loss[1][2]-loss[0][2])
        completion = int((b1.completed.astype(int)-a1.completed.astype(int)
                         -b0.completed.astype(int)+a0.completed.astype(int)).sum())
        assert completion == row.completion_effect_change_count
        close(mean,row.mean_marked_effect_change_bp)
        close(tail,row.cvar95_effect_change_bp)
        daily = (marked[3].marked_shortfall_bps-marked[2].marked_shortfall_bps
                 -marked[1].marked_shortfall_bps+marked[0].marked_shortfall_bps).groupby(marked[0].day).mean()
        if len(daily) < 5:
            assert np.isnan(row.mean_marked_effect_change_signflip_p)
        else:
            values = daily.to_numpy()
            ref = abs(values.sum())-1e-12
            p = np.mean([abs(sum(x if mask & (1 << i) else -x
                                 for i,x in enumerate(values))) >= ref
                         for mask in range(2**len(values))])
            close(p,row.mean_marked_effect_change_signflip_p)
    print(f"Independently reproduced completion, dated mean, VaR, CVaR and fixed-mark sensitivity for {checked} summary rows.")
    print(f"Independently reproduced mean and CVaR cap-by-slope interactions and date sign flips for {len(interactions)} rows.")

if __name__=="__main__":
    main()