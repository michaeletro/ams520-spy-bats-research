#!/usr/bin/env python3
"""Aggregate the offline dynamic-pressure replay on its sealed, fixed cohorts.

No broker, capture, fit, or simulator is called. Private program identifiers are
used only to match records in memory and are excluded from every output.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

VERSION = "dynamic-pressure-aggregate-v1"
ROOT = Path(__file__).resolve().parent
DEFAULT_MARKS = ROOT.parent / "dollar-size-stress-20261205/dollar_terminal_marks.json"
MARKS_SHA256 = "bc86db0feff3423706f9a9f2a36bc7111d9b1d93faf046831ed64e9940535b21"
EXPECTED_POLICIES = ("fastest_feasible", "twap", "power_no_slopes", "power_slopes",
                     "power_slope_changes", "flex_no_slopes", "flex_slopes",
                     "flex_slope_changes")
BASELINE = "fastest_feasible"
ALL_DEADLINES = (300, 600, 900, 1800)
TOL = 1e-9


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finite(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field}: Boolean in numeric field")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field}: expected finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{field}: expected finite number")
    return number


def count(value, field):
    number = finite(value, field)
    if number < 0 or not number.is_integer():
        raise ValueError(f"{field}: expected nonnegative integer")
    return int(number)


def boolean(value, field):
    if not isinstance(value, bool):
        raise ValueError(f"{field}: expected JSON Boolean")
    return value


def date_weights(rows):
    dates = Counter(row["day"] for row in rows)
    if not dates:
        raise ValueError("Cannot weight an empty panel")
    return np.asarray([1.0 / (len(dates) * dates[row["day"]]) for row in rows])


def risk(values, weights):
    """Date-weighted mean, VaR95, CVaR95; fractional upper-tail atom."""
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.ndim != 1 or x.shape != w.shape or not len(x):
        raise ValueError("Risk inputs must be nonempty aligned vectors")
    if not np.isfinite(x).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Nonfinite loss or invalid risk weights")
    w = w / w.sum()
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    vi = min(int(np.searchsorted(np.cumsum(ws) + 1e-14, .95, side="left")), len(xs) - 1)
    rev_x, rev_w = xs[::-1], ws[::-1]
    prior = np.cumsum(rev_w) - rev_w
    mass = np.clip(.05 - prior, 0.0, rev_w)
    cvar = float(np.dot(rev_x, mass) / .05)
    # An independent Rockafellar-Uryasev calculation must agree.
    ru = min(float(z + np.dot(w, np.maximum(x - z, 0.0)) / .05) for z in xs)
    if not math.isclose(cvar, ru, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError("Independent tail calculations disagree")
    return float(np.dot(x, w)), float(xs[vi]), cvar


def equal_date_mean(rows, field):
    if not rows:
        return None
    return float(np.dot(date_weights(rows), [row[field] for row in rows]))


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing empty output table")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(paths):
    files = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            candidates = [path / "scenarios.jsonl", path / "stage/scenarios.jsonl"]
            path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        path = path.resolve()
        if not path.is_file():
            raise ValueError("A scenarios input file is missing")
        if path in files:
            raise ValueError("Repeated input file")
        files.append(path)
    records, source_proofs = [], []
    for path in files:
        before = digest(path)
        rows = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected one object per input line")
                records.append(row)
                rows += 1
        if digest(path) != before:
            raise ValueError("Input changed while reading; wait for sealed runner completion")
        source_proofs.append(dict(name=path.name, sha256=before, bytes=path.stat().st_size, rows=rows))
    return records, files, source_proofs


def prepare(records, marks, policies):
    all_ids = set(marks)
    fixed_ids = {pid for pid, vals in marks.items()
                 if all(vals.get(str(deadline)) is not None for deadline in ALL_DEADLINES)}
    if len(all_ids) != 53 or len(fixed_ids) != 39:
        raise ValueError("Sealed terminal-mark cohort must contain 53 starts and 39 fixed marks")
    groups = defaultdict(dict)
    panel_policies = defaultdict(set)
    identity_days = {}
    identity_admissions = {}
    required = ("program_id", "day", "deadline_seconds", "policy", "coefficient", "half_life",
                "admissible", "completed", "marked_loss_bp", "spend", "shares_filled",
                "executed_bp", "filled_children", "plan_decisions", "cash_limited_fills",
                "pressure_cash_bp", "terminal_grid_id")
    for source in records:
        if any(field not in source for field in required):
            raise ValueError("Scenario record is missing a required field")
        row = dict(source)
        pid, day, policy = str(row["program_id"]), str(row["day"]), str(row["policy"])
        if pid not in all_ids or policy not in (policies if policies is not None else EXPECTED_POLICIES):
            raise ValueError("Scenario uses a start or policy outside the declared cohort")
        from datetime import date
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError("Noncanonical day")
        if pid in identity_days and identity_days[pid] != day:
            raise ValueError("A start changes date between scenarios")
        identity_days[pid] = day
        row["day"], row["program_id"], row["policy"] = day, pid, policy
        row["deadline_seconds"] = count(row["deadline_seconds"], "deadline_seconds")
        if row["deadline_seconds"] not in ALL_DEADLINES:
            raise ValueError("Unexpected deadline")
        for field in ("coefficient", "half_life", "pressure_cash_bp"):
            row[field] = finite(row[field], field)
        if row["coefficient"] < 0 or row["half_life"] <= 0:
            raise ValueError("Invalid scenario strength or half-life")
        if row["pressure_cash_bp"] < -TOL:
            raise ValueError("Negative inherited pressure cost")
        for field in ("admissible", "completed"):
            row[field] = boolean(row[field], field)
        if pid in identity_admissions and identity_admissions[pid] != row["admissible"]:
            raise ValueError("Original start admissibility changes between scenarios")
        identity_admissions[pid] = row["admissible"]
        if row["admissible"]:
            for field in ("spend", "shares_filled", "executed_bp"):
                row[field] = finite(row[field], field)
            if min(row["spend"],row["shares_filled"]) < 0:
                raise ValueError("Negative spending or acquired quantity")
        else:
            if row["completed"]:
                raise ValueError("An inadmissible start cannot complete")
            if any(row[field] not in (None,0,0.0) for field in
                   ("spend","shares_filled","executed_bp","filled_children")):
                raise ValueError("An inadmissible start contains an executed outcome")
            row["spend"],row["shares_filled"],row["executed_bp"] = None,None,None
            row["filled_children"] = 0
            if row["marked_loss_bp"] is not None or abs(row["pressure_cash_bp"]) > TOL:
                raise ValueError("An inadmissible start contains a marked or pressured outcome")
        for field in ("filled_children", "plan_decisions", "cash_limited_fills"):
            row[field] = count(row[field], field)
        for field in ("revised_plans", "orders_changed_vs_zero", "fill_edges_audited"):
            if field in row:
                # Runner records changed-path status as a Boolean per start.
                if field == "orders_changed_vs_zero" and isinstance(row[field], bool):
                    row[field] = int(row[field])
                else:
                    row[field] = count(row[field], field)
        if "fill_edges_audited" in row:
            audited = row["fill_edges_audited"]
            if audited not in (0, row["filled_children"]):
                raise ValueError("A reported fill audit is incomplete")
            if row["coefficient"] in (0.0,.12,1.0) and audited != row["filled_children"]:
                raise ValueError("A mandatory audit-grid point lacks full fill-edge audit")
        if pid in fixed_ids and row["admissible"]:
            row["marked_loss_bp"] = finite(row["marked_loss_bp"], "marked_loss_bp")
            if not str(row["terminal_grid_id"] or ""):
                raise ValueError("A fixed-panel mark lacks terminal qualification")
        if row["coefficient"] == 0 and abs(row["pressure_cash_bp"]) > TOL:
            raise ValueError("Zero-coefficient scenario has nonzero pressure cost")
        key = (row["deadline_seconds"], row["half_life"], row["coefficient"], policy)
        panel_policies[key[:2]].add(policy)
        if pid in groups[key]:
            raise ValueError("Duplicate start-policy-scenario")
        groups[key][pid] = row
    if not groups:
        raise ValueError("No scenario records")
    scenarios = {(deadline, tau, coefficient) for deadline, tau, coefficient, _ in groups}
    for scenario in scenarios:
        expected = set(policies) if policies is not None else panel_policies[scenario[:2]]
        if BASELINE not in expected or len(expected) < 2:
            raise ValueError("A panel needs fastest and at least one comparison policy")
        if {key[3] for key in groups if key[:3] == scenario} != expected:
            raise ValueError("A scenario lacks one or more declared policies")
        for policy in expected:
            if set(groups[scenario + (policy,)]) != all_ids:
                raise ValueError("A policy-scenario does not contain the exact 53 starts")
    for deadline, tau in {(key[0], key[1]) for key in groups}:
        if (deadline, tau, 0.0, BASELINE) not in groups:
            raise ValueError("Each deadline/half-life needs a zero-pressure reference")
    if len(set(identity_days.values())) != 8 or len({identity_days[pid] for pid in fixed_ids}) != 6:
        raise ValueError("Sealed start dates must cover eight dates and six fixed-mark dates")
    return groups, fixed_ids, identity_days


def summarize(groups, fixed_ids, policies):
    summaries = []
    for key in sorted(groups):
        deadline, tau, coefficient, policy = key
        current, reference = groups[key], groups[(deadline, tau, coefficient, BASELINE)]
        zero = groups[(deadline, tau, 0.0, policy)]
        rows = [current[pid] for pid in sorted(current)]
        marked = [current[pid] for pid in sorted(fixed_ids)]
        base_marked = [reference[pid] for pid in sorted(fixed_ids)]
        weights = date_weights(marked)
        available = sum(r["admissible"] and r["marked_loss_bp"] is not None for r in marked)
        reference_available = sum(r["admissible"] and r["marked_loss_bp"] is not None for r in base_marked)
        mean,var,cvar = risk([r["marked_loss_bp"] for r in marked],weights) if available==39 else (None,None,None)
        bmean,bvar,bcvar = risk([r["marked_loss_bp"] for r in base_marked],weights) if reference_available==39 else (None,None,None)
        difference = lambda a,b: a-b if a is not None and b is not None else None
        paired_ids = [pid for pid in sorted(current)
                      if current[pid]["completed"] and reference[pid]["completed"]]
        paired = [current[pid] for pid in paired_ids]
        paired_reference = [reference[pid] for pid in paired_ids]
        lost = sum(reference[pid]["completed"] and not current[pid]["completed"] for pid in current)
        gained = sum(current[pid]["completed"] and not reference[pid]["completed"] for pid in current)
        complete = sum(r["completed"] for r in rows)
        bcomplete = sum(r["completed"] for r in reference.values())
        item = dict(deadline_seconds=deadline, half_life_seconds=tau, coefficient=coefficient,
                    policy=policy, source_starts=53, admitted_starts=sum(r["admissible"] for r in rows),
                    inadmissible_starts=sum(not r["admissible"] for r in rows),
                    admitted_dates=len({r["day"] for r in rows if r["admissible"]}),
                    source_date_list="|".join(sorted({r["day"] for r in rows})),
                    completed_count=complete, completion_rate=complete / 53,
                    reference_completed_count=bcomplete,
                    completion_delta_count=complete-bcomplete,
                    lost_completions_vs_fastest=lost, gained_completions_vs_fastest=gained,
                    completion_flags_equal=(lost == 0 and gained == 0),
                    no_lost_completion_guard=(lost == 0),
                    aggregate_completion_guard=(complete >= bcomplete),
                    marked_starts=39, marked_outcomes_available=available,
                    risk_status="complete_fixed_cohort" if available==39 else "unavailable_fixed_cohort",
                    marked_dates=len({r["day"] for r in marked}),
                    marked_date_list="|".join(sorted({r["day"] for r in marked})),
                    mean_marked_loss_bp=mean, var95_bp=var, cvar95_bp=cvar,
                    mean_delta_vs_fastest_bp=difference(mean,bmean),
                    var95_delta_vs_fastest_bp=difference(var,bvar),
                    cvar95_delta_vs_fastest_bp=difference(cvar,bcvar),
                    matched_completed_count=len(paired),
                    matched_completed_dates=len({r["day"] for r in paired}),
                    matched_completed_date_list="|".join(sorted({r["day"] for r in paired})),
                    paired_executed_cost_bp=equal_date_mean(paired, "executed_bp"),
                    paired_fastest_executed_cost_bp=equal_date_mean(paired_reference, "executed_bp"),
                    filled_children=sum(r["filled_children"] for r in rows),
                    plan_decisions=sum(r["plan_decisions"] for r in rows),
                    cash_limited_fills=sum(r["cash_limited_fills"] for r in rows),
                    cash_limited_starts=sum(r["cash_limited_fills"] > 0 for r in rows),
                    pressure_cash_mean_bp_53=equal_date_mean(rows, "pressure_cash_bp"),
                    pressure_cash_mean_bp_39=equal_date_mean(marked, "pressure_cash_bp"),
                    lost_completions_vs_zero=sum(zero[pid]["completed"] and not current[pid]["completed"] for pid in current),
                    gained_completions_vs_zero=sum(current[pid]["completed"] and not zero[pid]["completed"] for pid in current))
        item["paired_executed_delta_bp"] = (item["paired_executed_cost_bp"] - item["paired_fastest_executed_cost_bp"]
                                            if paired else None)
        for field in ("revised_plans", "orders_changed_vs_zero", "fill_edges_audited"):
            if all(field in r for r in rows):
                item[field] = sum(r[field] for r in rows)
        if all("fill_edges_audited" in r for r in rows):
            item["fill_audit_starts_with_positive_fills"] = sum(r["filled_children"] > 0 and r["fill_edges_audited"] == r["filled_children"] for r in rows)
            item["fill_audit_complete_entire_scenario"] = all(r["fill_edges_audited"] == r["filled_children"] for r in rows)
        summaries.append(item)
    return summaries


def crossings(summaries):
    panels = defaultdict(list)
    for row in summaries:
        if row["policy"] != BASELINE:
            panels[(row["deadline_seconds"], row["half_life_seconds"], row["policy"])].append(row)
    result = []
    for (deadline, tau, policy), rows in sorted(panels.items()):
        rows.sort(key=lambda row: row["coefficient"])
        for metric in ("mean_delta_vs_fastest_bp", "cvar95_delta_vs_fastest_bp", "paired_executed_delta_bp"):
            for guard in ("none", "aggregate_completion_guard", "no_lost_completion_guard"):
                admissible = lambda r: r[metric] is not None and (guard == "none" or r[guard])
                first = next((i for i, row in enumerate(rows) if admissible(row) and row[metric] < -TOL), None)
                if first is None:
                    status, lower, upper = "not_observed_on_tested_grid", None, None
                else:
                    status = "already_lower_at_zero" if rows[first]["coefficient"] == 0 else "first_tested_lower"
                    lower = rows[first-1]["coefficient"] if first > 0 else 0.0
                    upper = rows[first]["coefficient"]
                tie = next((row["coefficient"] for row in rows if admissible(row) and abs(row[metric]) <= TOL), None)
                result.append(dict(deadline_seconds=deadline, half_life_seconds=tau, policy=policy,
                                   metric=metric, completion_guard=guard, status=status,
                                   previous_tested_coefficient=lower, first_tested_lower_coefficient=upper,
                                   first_tested_tie_coefficient=tie,
                                   previous_tested_delta_bp=rows[first-1][metric] if first is not None and first > 0 else None,
                                   first_lower_delta_bp=rows[first][metric] if first is not None else None,
                                   tested_coefficients=len(rows), maximum_tested_coefficient=rows[-1]["coefficient"],
                                   interpretation="Tested-grid observation only; no interpolation or monotonicity assumption",
                                   paired_cohort_changes=(metric == "paired_executed_delta_bp")))
    return result


def ablations(summaries):
    lookup = {(r["deadline_seconds"], r["half_life_seconds"], r["coefficient"], r["policy"]): r
              for r in summaries}
    rows = []
    for key, richer in sorted(lookup.items()):
        deadline, tau, coefficient, policy = key
        family = "power" if policy.startswith("power_") else "flex" if policy.startswith("flex_") else None
        if not family or policy.endswith("no_slopes"):
            continue
        base = lookup.get((deadline, tau, coefficient, family + "_no_slopes"))
        if base is None:
            continue
        rows.append(dict(deadline_seconds=deadline, half_life_seconds=tau, coefficient=coefficient,
                         policy=policy, reference=family+"_no_slopes",
                         completed_count=richer["completed_count"], reference_completed_count=base["completed_count"],
                         completion_delta_count=richer["completed_count"]-base["completed_count"],
                         fixed_marked_starts=39, fixed_marked_dates=richer["marked_dates"],
                         mean_delta_bp=(richer["mean_marked_loss_bp"]-base["mean_marked_loss_bp"]) if richer["mean_marked_loss_bp"] is not None and base["mean_marked_loss_bp"] is not None else None,
                         cvar95_delta_bp=(richer["cvar95_bp"]-base["cvar95_bp"]) if richer["cvar95_bp"] is not None and base["cvar95_bp"] is not None else None))
    return rows


def plot(summaries, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"fastest_feasible":"Fastest feasible", "twap":"Time paced",
              "power_no_slopes":"Power base", "power_slopes":"Power + levels",
              "power_slope_changes":"Power + levels/changes", "flex_no_slopes":"Monotone base",
              "flex_slopes":"Monotone + levels", "flex_slope_changes":"Monotone + levels/changes"}
    files = []
    for deadline, tau in sorted({(r["deadline_seconds"], r["half_life_seconds"]) for r in summaries}):
        rows = [r for r in summaries if (r["deadline_seconds"],r["half_life_seconds"]) == (deadline,tau)]
        fig, axes = plt.subplots(2, 2, figsize=(12.5,8.2), constrained_layout=True)
        specs = [("completed_count","Completion (53 starts)","Completed"),
                 ("mean_marked_loss_bp","Mean marked cost (39 fixed marks)","Arrival bp"),
                 ("cvar95_bp","CVaR95 (39 fixed marks)","Arrival bp"),
                 ("cvar95_delta_vs_fastest_bp","CVaR95 minus fastest","Arrival bp")]
        for index, policy in enumerate(EXPECTED_POLICIES):
            subset = sorted([r for r in rows if r["policy"] == policy], key=lambda r:r["coefficient"])
            if not subset:
                continue
            for ax, (field, title, ylabel) in zip(axes.flat,specs):
                ax.plot([r["coefficient"] for r in subset], [r[field] for r in subset],
                        marker="o", markersize=3, linewidth=2.0 if policy==BASELINE else 1.2,
                        label=labels[policy])
                ax.set(title=title, xlabel="Assumed pressure (bp per 1% of top-three ask depth)", ylabel=ylabel)
                ax.grid(alpha=.2)
        axes[1,1].axhline(0,color="black",linewidth=.8)
        handles, names = axes[0,0].get_legend_handles_labels()
        fig.legend(handles,names,loc="outside lower center",ncols=4,fontsize=8)
        fig.suptitle(f"Dynamic pressure-aware replay | $1M | {deadline//60} min | half-life {tau:g}s\n"
                     "Recorded reference paths; assumed pressure and recovery; equal-date loss weights",fontsize=13)
        filename = f"dynamic_pressure_{deadline}s_tau{tau:g}.png"
        fig.savefig(output/filename,dpi=170)
        plt.close(fig)
        files.append(filename)
    return files


def self_test():
    mean, var, cvar = risk([0,10],[.96,.04])
    assert math.isclose(mean,.4) and var==0 and math.isclose(cvar,8.0)
    mean, var, cvar = risk([1,1,2],[.5,.47,.03])
    assert math.isclose(cvar,1.6) and var==1
    assert np.allclose(date_weights([{"day":"a"},{"day":"a"},{"day":"b"}]),[.25,.25,.5])
    rows = [dict(deadline_seconds=1800,half_life_seconds=30,policy="twap",
                 coefficient=c, mean_delta_vs_fastest_bp=v,cvar95_delta_vs_fastest_bp=v,
                 paired_executed_delta_bp=v,aggregate_completion_guard=True,no_lost_completion_guard=True)
            for c,v in [(0,2),(.1,.1),(.2,-.3)]]
    cross = crossings(rows)
    assert all(r["previous_tested_coefficient"] == .1 and r["first_tested_lower_coefficient"] == .2 for r in cross)
    # End-to-end 53/39 synthetic fixture, including mixed 8/2-policy panels.
    marks = {f"fixture-{i}":{str(t):(1.0 if i < 39 else None) for t in ALL_DEADLINES} for i in range(53)}
    data = []
    for tau, panel in [(30,EXPECTED_POLICIES),(5,("fastest_feasible","twap"))]:
        for coefficient in (0.0,.2):
            for policy in panel:
                for i in range(53):
                    day = "2026-10-" + f"{1+(i%6 if i<39 else 6+i%2):02d}"
                    data.append(dict(program_id=f"fixture-{i}",day=day,deadline_seconds=1800,
                                     policy=policy,coefficient=coefficient,half_life=tau,
                                     admissible=True,completed=not(policy=="twap" and i==0),
                                     marked_loss_bp=float(i%3),spend=1.,shares_filled=1.,
                                     executed_bp=1.,filled_children=1,plan_decisions=1,
                                     cash_limited_fills=0,pressure_cash_bp=0.,
                                     terminal_grid_id="qualified" if i<39 else ""))
    groups, fixed, days = prepare(data,marks,None)
    table = summarize(groups,fixed,None)
    assert len(table)==20 and len(fixed)==39 and len(days)==53
    guarded = next(r for r in table if r["policy"]=="twap")
    assert guarded["lost_completions_vs_fastest"]==1 and not guarded["no_lost_completion_guard"]
    assert guarded["matched_completed_count"]==52 and guarded["marked_dates"]==6
    assert all(abs(r["cvar95_delta_vs_fastest_bp"])<TOL for r in table)
    failed = [dict(r) for r in data]
    for r in failed:
        if r["program_id"]=="fixture-52":
            r.update(admissible=False,completed=False,spend=None,shares_filled=None,
                     executed_bp=None,filled_children=None,marked_loss_bp=None)
    g,f,_=prepare(failed,marks,None)
    assert all(r["admitted_starts"]==52 and r["marked_outcomes_available"]==39 for r in summarize(g,f,None))
    for r in failed:
        if r["program_id"]=="fixture-1":
            r.update(admissible=False,completed=False,spend=None,shares_filled=None,
                     executed_bp=None,filled_children=None,marked_loss_bp=None)
    g,f,_=prepare(failed,marks,None)
    assert all(r["cvar95_bp"] is None and r["marked_outcomes_available"]==38 for r in summarize(g,f,None))
    try:
        prepare(data+data[:1],marks,None)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate scenario case was not rejected")
    print("SELF_TEST passed: fractional CVaR/RU, equal-date weights, discrete brackets, exact 53/39 cohorts, mixed 8/2 policy panels, completion guards, duplicate rejection")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="*", type=Path)
    ap.add_argument("--input", dest="extra_inputs", action="append", type=Path, default=[])
    ap.add_argument("--marks", type=Path, default=DEFAULT_MARKS)
    ap.add_argument("--marks-sha256", default=MARKS_SHA256)
    ap.add_argument("--output", type=Path, default=ROOT/"aggregate")
    ap.add_argument("--policies", default=",".join(EXPECTED_POLICIES),
                    help="Comma-separated expected policies; auto permits mixed policy sets by deadline/half-life")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        if not args.inputs and not args.extra_inputs:
            return 0
    paths = args.inputs + args.extra_inputs or [ROOT/"stage/scenarios.jsonl"]
    policies = None if args.policies == "auto" else tuple(args.policies.split(","))
    if policies is not None and (BASELINE not in policies or len(set(policies)) != len(policies)):
        raise ValueError("Declared policies must be unique and include fastest_feasible")
    if digest(args.marks) != args.marks_sha256:
        raise ValueError("Terminal-mark seal changed")
    marks = json.loads(args.marks.read_text())
    records, input_paths, sources = load_inputs(paths)
    groups, fixed_ids, identity_days = prepare(records, marks, policies)
    summary = summarize(groups, fixed_ids, policies)
    bracket = crossings(summary)
    nested = ablations(summary)
    # Never replace prior output files or publish private records.
    args.output.mkdir(parents=True, exist_ok=True)
    filenames = ["scenario_summary.csv", "crossing_brackets.csv", "slope_ablations.csv", "manifest.json", "README.md"]
    if any((args.output/name).exists() for name in filenames):
        raise ValueError("Output already exists; choose a fresh output directory")
    write_csv(args.output/"scenario_summary.csv", summary)
    write_csv(args.output/"crossing_brackets.csv", bracket)
    if nested:
        write_csv(args.output/"slope_ablations.csv", nested)
    images = [] if args.no_plot else plot(summary,args.output)
    readme = """# Dynamic-pressure replay: aggregate analysis

Completion uses the exact sealed 53-start cohort; any inadmissible start is
retained as uncompleted and explicitly counted. Mean, VaR95 and CVaR95 use
the same 39 starts with verified marks at all four original deadlines.
If any fixed-panel outcome is unavailable, risk is unavailable rather than
computed on a reduced panel. Each date has equal total weight, split equally among that date's cases.
CVaR uses a fractional cutoff atom and is independently checked by the
Rockafellar-Uryasev loss-atom minimization.

A negative delta means lower cost than fastest feasible at the SAME assumed
pressure, half-life and deadline. Paired executed-cost rows include only the
starts BOTH policies finish; their cohort can vary across scenarios.
Completion is reported independently. The no-lost-completion guard is stricter
than merely matching the aggregate completion count.

Crossing brackets identify the first TESTED coefficient with a strictly
negative delta, plus the immediately preceding tested coefficient. A first
tested tie is separate. These are discrete observations, not interpolated
break-even estimates; improvement need not persist at larger coefficients.
A bracket with a completion guard also requires that guard at its upper point.

The pressure coefficient and decay are assumed. The reference market path is
historical and fixed. This analysis does not establish causal own-order impact,
live fills, optimality, or cross-date generalization. Raw identifiers, quote
paths, model objects and individual fills are intentionally excluded.
"""
    (args.output/"README.md").write_text(readme,encoding="utf-8")
    for path, source in zip(input_paths,sources):
        if digest(path) != source["sha256"]:
            raise ValueError("Input changed during aggregation")
    outputs = {}
    for name in ["scenario_summary.csv","crossing_brackets.csv","slope_ablations.csv","README.md"]+images:
        path=args.output/name
        if path.exists():
            outputs[name]=dict(bytes=path.stat().st_size,sha256=digest(path))
    manifest = dict(status="complete",version=VERSION,input_files=sources,
                    script_sha256=digest(Path(__file__)),
                    terminal_marks_sha256=args.marks_sha256,source_starts=53,
                    admitted_starts=min(r["admitted_starts"] for r in summary),marked_starts=39,
                    admitted_dates=len(set(identity_days.values())),
                    marked_dates=len({identity_days[pid] for pid in fixed_ids}),
                    policies=sorted({key[3] for key in groups}),
                    policy_sets=[dict(deadline_seconds=d,half_life_seconds=t,
                                      policies=sorted({key[3] for key in groups if key[:2]==(d,t)}))
                                 for d,t in sorted({key[:2] for key in groups})],
                    scenarios=len({key[:3] for key in groups}),records=len(records),
                    pressure_coefficients=sorted({key[2] for key in groups}),
                    deadlines_seconds=sorted({key[0] for key in groups}),
                    half_lives_seconds=sorted({key[1] for key in groups}),
                    risk_weighting="equal date, fractional worst 5% cutoff; independent RU check",
                    private_ids_exported=False,crossings="tested-grid brackets only; no interpolation",
                    artifacts=outputs)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(status="complete",scenarios=manifest["scenarios"],records=len(records),
                          source_starts=53,admitted_starts=manifest["admitted_starts"],marked_starts=39,output=str(args.output)),indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:
        print(f"ANALYSIS FAILED: {exc}",file=sys.stderr)
        raise SystemExit(2)
