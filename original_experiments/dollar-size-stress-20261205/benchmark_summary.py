from pathlib import Path
from collections import Counter
import csv, gzip, json, math
from decimal import Decimal
import statistics as st

root=Path(__file__).resolve().parent
infile=root/"benchmark-outcomes.jsonl"
outcomes=[json.loads(x) for x in infile.read_text().splitlines()]
assert len(outcomes)==2120
assert len({(x["dollars"],x["deadline_seconds"],x["program_id"],x["policy"]) for x in outcomes})==2120

from benchmark_dollars import ROOT
from orderbook.purchasing_inference import empirical_cvar, date_balanced_weights

def exact_weighted_tail(rows):
    values=[r["marked_loss_bp"] for r in rows]
    dates=[r["day"] for r in rows]
    stats=empirical_cvar(values, alpha=.95, weights=date_balanced_weights(dates), dates=dates)
    return stats["empirical_mean"],stats["var"],stats["cvar"],stats["tail_observed_dates"]

groups=[]
for tier in (1000,10000,100000,1000000,10000000):
    full_sizes=[r["conditional_target_shares"] for r in outcomes
                if r["dollars"]==tier and r["deadline_seconds"]==300 and r["policy"]=="twap"]
    for t in (300,600,900,1800):
        records={p:{r["program_id"]:r for r in outcomes
                    if r["dollars"]==tier and r["deadline_seconds"]==t and r["policy"]==p}
                 for p in ("fastest_feasible","twap")}
        assert set(records["fastest_feasible"]) == set(records["twap"])
        paired_marks=set.intersection(*[{k for k,v in r.items() if v.get("qualified_deadline_mark")} for r in records.values()])
        for p,rt in records.items():
            passed=[r for r in rt.values() if r["admissible"]]
            qualified_cost=[rt[k] for k in paired_marks]
            risk=(exact_weighted_tail(qualified_cost) if qualified_cost else (None,None,None,None))
            groups.append(dict(conditional_target_notional=tier,deadline_minutes=t//60,policy=p,
                starts=len(rt),passed_original_full_target_depth_gate=len(passed),
                complete=sum(r["completed"] for r in passed),
                mean_target_shares=st.mean(full_sizes),
                mean_fraction_executed_across_all_starts=st.mean(r.get("completion_fraction",0.) for r in rt.values()),
                mean_fraction_executed_conditional_on_eligible=st.mean(r["completion_fraction"] for r in passed) if passed else None,
                mean_executed_walking_bp_conditional_on_eligible=st.mean(r["walking_bp"] for r in passed) if passed else None,
                paired_marked_starts=len(qualified_cost),paired_dates=len({r["day"] for r in qualified_cost}),
                paired_marked_mean_bp_equal_date=risk[0],paired_var95_bp_equal_date=risk[1],paired_cvar95_bp_equal_date=risk[2],cvar_tail_dates=risk[3]))
with (root/"benchmark-summary.csv").open("w") as out:
    writer=csv.DictWriter(out,list(groups[0]))
    writer.writeheader()
    writer.writerows(groups)
source=root.parent/"minute-deadline-purchasing-20261115/inference/Q200"

def correct_panel(r):
    return (r["operational_mode"]=="segment_resume_same_run_epoch"
            and r["track"]=="discrete_snapshot" and float(r["target_quantity"])==200
            and float(r["risk_bps"])==float(r["fee_per_child"])==0)

with gzip.open(source/"cross_deadline_coverage.csv.gz","rt") as f:
    ids={r["program_id"] for r in csv.DictReader(f)
         if correct_panel(r) and r["cohort"]=="cross_all_four_deadlines_common_terminal_mark"
         and r["included_in_common_cohort"]=="True"}
assert len(ids)==39

with gzip.open(source/"all_started_cases.csv.gz","rt") as f:
    source_marks={r["program_id"]:Decimal(r["terminal_midpoint"]) for r in csv.DictReader(f)
                  if correct_panel(r) and r["deadline_seconds"]=="1800"
                  and r["policy"]=="fastest_feasible" and r["terminal_mark_available"]=="True"}
assert ids.issubset(source_marks)

common=[]
for row in groups:
    t=row["deadline_minutes"]
    tier=row["conditional_target_notional"]
    p=row["policy"]
    cohort=[r for r in outcomes if r["dollars"]==tier and r["deadline_seconds"]==t*60 and r["policy"]==p
            and r["program_id"] in ids and r["admissible"]]
    assert len(cohort) in (0,39)
    if cohort:
        assert all(r["qualified_deadline_mark"] for r in cohort)
        if t==30:
            for r in cohort:
                replacement=r["executed_bp"]+(1-r["completion_fraction"])*1e4*(float(source_marks[r["program_id"]])/r["arrival_midpoint"]-1)
                assert math.isclose(r["marked_loss_bp"],replacement,abs_tol=1e-10)
        risk=exact_weighted_tail(cohort)
        fixed=exact_weighted_tail([{**r,"marked_loss_bp":r["executed_bp"]+(1-r["completion_fraction"])*1e4*
                 (float(source_marks[r["program_id"]])/r["arrival_midpoint"]-1)} for r in cohort])
    else:
        risk=fixed=(None,None,None,None)
    common.append(dict(conditional_target_notional=tier, deadline_minutes=t, policy=p,
        original_common_starts=len(cohort), date_count=len({r["day"] for r in cohort}),
        own_deadline_mean_bp=risk[0], own_deadline_var95_bp=risk[1], own_deadline_cvar95_bp=risk[2],
        own_deadline_cvar_tail_dates=risk[3], common_30min_mean_bp=fixed[0], common_30min_var95_bp=fixed[1],
        common_30min_cvar95_bp=fixed[2], common_30min_cvar_tail_dates=fixed[3]))
with (root/"benchmark-common39.csv").open("w") as out:
    writer=csv.DictWriter(out,list(common[0]))
    writer.writeheader()
    writer.writerows(common)
for r in common:
    if r['deadline_minutes']==30:
        print(r['conditional_target_notional'],r['policy'],r['original_common_starts'],
              r['common_30min_cvar95_bp'],r['common_30min_cvar_tail_dates'])

