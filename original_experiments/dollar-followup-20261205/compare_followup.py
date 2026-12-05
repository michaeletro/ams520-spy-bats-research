"""Analyze fixed-cohort, offline SPY/BATS acquisition replays."""

import csv
import hashlib
from itertools import product
import json
from math import fsum, isclose, isfinite, nan
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "dollar-models-20261205"
MARKS = HERE.parent / "dollar-size-stress-20261205" / "dollar_terminal_marks.json"
sys.path.insert(0, str(Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[2]))/'research/liquidity_aware_hedging'))
from orderbook.purchasing_inference import (  # noqa: E402
    date_balanced_weights, empirical_cvar, exact_cluster_signflip, holm_adjust,
)

DEADLINES = (300, 600, 900, 1800)
SIZES = (500_000, 750_000, 1_000_000, 1_250_000, 5_000_000)
POLICIES = ("fastest_feasible", "twap", "power_no_slopes", "power_slopes",
            "power_slope_changes", "flex_no_slopes", "flex_slopes", "flex_slope_changes")
GUARD = "segment_resume_same_run_epoch"
TRACK = "discrete_snapshot"
EPS = 1e-8
NUMERIC_FIELDS = ("arrival_midpoint", "conditional_target_shares", "arrival_notional", "capital_limit")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(output, name, rows):
    if not rows:
        raise ValueError(f"Unexpected empty output {name}")
    with (output / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def near(left, right):
    return isclose(left, right, rel_tol=1e-9, abs_tol=EPS)


def load(targets):
    assert sha(MARKS) == "bc86db0feff3423706f9a9f2a36bc7111d9b1d93faf046831ed64e9940535b21"
    marks = json.loads(MARKS.read_text())
    ids = tuple(sorted(marks))
    day = {pid: pid.split(":", 1)[0] for pid in ids}
    assert len(ids) == 53 and len(set(day.values())) == 8
    inputs, index, available = [], {}, {}
    for size in targets:
        stem = f"replay-outcomes-{size}.jsonl"
        path = (OLD if size == 1_000_000 else HERE / ("mid" if size < 1_000_000 else "high")) / stem
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text())
        digest = sha(path)
        assert meta["replay_outcomes_sha256"] == digest and meta["outcomes"] == len(raw), path
        assert meta["original_simulator_sha256"] == "85cd357454fed3796eaeda3b670df00d9d55cd0c8dc813545f2c31bd06467deb"
        assert meta["specialized_simulator_sha256"] == "14c61be19bbbd2fc7ec251bf43ee7de3f9e738e85f7ed75d084ac4334b9d3654"
        assert meta["specialized_optimizer_sha256"] == "230a613058cabc291a4523a0fe87fd272056aad90ab02d7e85ab830c780122f3"
        inputs.append(dict(target_usd=size, file=str(path), sha256=digest, metadata_sha256=sha(meta_path),
                           source="sealed_prior_run" if size == 1_000_000 else "followup_run"))
        policies = set(r["policy"] for r in raw)
        assert policies in (set(POLICIES), set(POLICIES[:2])) and (size == 5_000_000 or len(policies) == 8), size
        available[size] = tuple(p for p in POLICIES if p in policies)
        for row in raw:
            pid = row["program_id"]
            deadline = row["deadline_seconds"]
            key = (size, deadline, row["policy"], pid)
            assert key not in index and pid in marks and deadline in DEADLINES and row["dollars"] == size
            assert row["day"] == day[pid] and row["track"] == TRACK and row["operational_mode"] == GUARD
            index[key] = row
        assert len(raw) == len(ids) * len(DEADLINES) * len(policies)
    return index, available, marks, ids, day, inputs


def audit(index, available, marks, ids, targets):
    eligible = {}
    for size in targets:
        eligible[size] = {pid for pid in ids if index[size, DEADLINES[0], POLICIES[0], pid]["admissible"]}
        for deadline, policy, pid in product(DEADLINES, available[size], ids):
            row = index[size, deadline, policy, pid]
            ref = index[size, deadline, POLICIES[0], pid]
            assert row["admissible"] == (pid in eligible[size]) == ref["admissible"]
            assert all(near(row[f], ref[f]) for f in NUMERIC_FIELDS)
            assert near(row["arrival_notional"], size) and near(row["capital_limit"], 1.01 * size)
            terminal = marks[pid][str(deadline)]
            assert row["qualified_deadline_mark"] == (row["admissible"] and terminal is not None)
            assert row["qualified_deadline_mark"] == ref["qualified_deadline_mark"]
            if not row["admissible"]:
                assert not row["completed"] and row["marked_loss_bp"] is None
                continue
            assert row["expected_price_change_bps"] == 0
            q = row["conditional_target_shares"]
            f = row["completion_fraction"]
            assert q > 0 and 0 <= f <= 1 + EPS and near(f, row["shares_filled"] / q)
            assert 0 <= row["spend"] <= row["capital_limit"] + 1e-6
            assert not row["completed"] or near(f, 1)
            assert near(row["executed_bp"], fsum(row[key] for key in ("walking_bp", "spread_bp", "timing_bp")))
            assert near(row["executed_bp"], 1e4 * (row["spend"] - row["shares_filled"] * row["arrival_midpoint"]) / row["arrival_notional"])
            if terminal is None:
                assert row["marked_loss_bp"] is None
            else:
                loss = marked_loss(row, terminal)
                assert near(row["marked_loss_bp"], loss)
                assert row["source_mark_grid_id"] == ref["source_mark_grid_id"]
    return eligible


def marked_loss(row, midpoint):
    return row["executed_bp"] + (1 - row["completion_fraction"]) * 1e4 * (midpoint / row["arrival_midpoint"] - 1)


def equal_date_mean(values, dates):
    return fsum(v * w for v, w in zip(values, date_balanced_weights(dates), strict=True))


def date_test(values, dates):
    return exact_cluster_signflip(values, dates, date_balanced_weights(dates))["conditional_p_value"] if len(set(dates)) >= 2 else None


def run(targets, output):
    idx, available, marks, ids, day, inputs = load(targets)
    qualified = audit(idx, available, marks, ids, targets)
    all_markable = {pid for pid in ids if all(marks[pid][str(d)] is not None for d in DEADLINES)}
    assert len(all_markable) == 39
    primary = tuple(t for t in targets if t != 5_000_000)
    shared_primary = set.intersection(*(qualified[t] for t in primary))
    shared_all = set.intersection(*(qualified[t] for t in targets))
    summary, risk, paired, pairs_risk, support, usage, cohort_rows = [], [], [], [], [], [], []
    case_rows = []
    for size in targets:
        for p in ids:
            cohort_rows.append(dict(target_usd=size, program_id=p, date=day[p],
                                    size_eligible=p in qualified[size],
                                    marked_all_deadlines=p in all_markable and p in qualified[size],
                                    same_starts_through_1250k=p in shared_primary,
                                    same_starts_all_targets=p in shared_all,
                                    **{f"mark_{t//60}min":marks[p][str(t)] is not None and p in qualified[size] for t in DEADLINES}))
        for deadline in DEADLINES:
            policy_set = available[size]
            for policy, pid in product(policy_set, ids):
                row = idx[size,deadline,policy,pid]
                case_rows.append(dict(target_usd=size, deadline_min=deadline//60, policy=policy, program_id=pid, date=day[pid],
                                      start_eligible=row["admissible"], excluded_reason=row["exclusion_reason"],
                                      completed=row["completed"], fraction_filled=row["completion_fraction"],
                                      executed_bp=row["executed_bp"], marked_loss_bp=row["marked_loss_bp"],
                                      has_qualified_deadline_mark=row["qualified_deadline_mark"],
                                      model_active_decisions=row.get("model_active_decisions"),
                                      positive_model_children=row.get("positive_model_children"),
                                      fallback_decisions=row.get("fallback_decisions")))
            eligibility = qualified[size]
            valid_at_deadline = {pid for pid in ids if marks[pid][str(deadline)] is not None}
            views = {"own_eligible": eligibility,
                     "all_targets_shared": shared_all}
            if size in primary:
                views["through_1250k_shared"] = shared_primary
            for panel, selected in views.items():
                assert selected <= eligibility
                selection = sorted(selected)
                chosen_dates = {day[p] for p in selection}
                risk_views = {
                    "all_deadline_marks": selected & all_markable,
                    "this_deadline_mark": selected & valid_at_deadline,
                }
                records = {p: {pid: idx[size, deadline, p, pid] for pid in selection} for p in policy_set}
                model_counts = {p: sum(r.get("model_active_decisions", 0) for r in rs.values()) for p,rs in records.items()}
                supported = tuple(p for p in policy_set if p in POLICIES[:2] or model_counts[p] > 0)
                common_completed = [pid for pid in selection if all(records[p][pid]["completed"] for p in supported)]
                support.append(dict(target_usd=size, deadline_min=deadline//60, panel=panel,
                                    frozen_starts=len(ids), tier_eligible=len(eligibility), selected_starts=len(selection),
                                    selected_dates=len(chosen_dates),
                                    marked_all_deadlines=len(risk_views["all_deadline_marks"]),
                                    marked_all_deadline_dates=len({day[p] for p in risk_views["all_deadline_marks"]}),
                                    marked_this_deadline=len(risk_views["this_deadline_mark"]),
                                    marked_this_deadline_dates=len({day[p] for p in risk_views["this_deadline_mark"]}),
                                    all_supported_policies_completed=len(common_completed),
                                    all_supported_policies_completed_dates=len({day[p] for p in common_completed})))
                for policy, rs in records.items():
                    done = sum(r["completed"] for r in rs.values())
                    ident = dict(target_usd=size, deadline_min=deadline//60, panel=panel, policy=policy)
                    availability = ("benchmark" if policy in POLICIES[:2] else
                                    "model_used" if model_counts[policy] else "fallback_only")
                    # Even an unavailable learned policy may have run the original fallback.
                    summary.append(dict(**ident, policy_status=availability,
                                        cohort_starts=len(selection), cohort_dates=len(chosen_dates),
                                        completed=done, incomplete=len(selection)-done,
                                        completion_rate=(done/len(selection) if selection else None),
                                        mean_fraction_filled=(fsum(r["completion_fraction"] for r in rs.values())/len(selection) if selection else None)))
                    if policy not in POLICIES[:2]:
                        usage.append(dict(**ident, policy_status=availability, starts=len(selection),
                                          starts_using_model=sum(r.get("model_active_decisions", 0)>0 for r in rs.values()),
                                          model_active_decisions=model_counts[policy],
                                          positive_model_children=sum(r.get("positive_model_children", 0) for r in rs.values()),
                                          model_active_outside_train_quantity=sum(r.get("model_active_outside_train_quantity_decisions", 0) for r in rs.values()),
                                          fallback_decisions=sum(r.get("fallback_decisions", 0) for r in rs.values())))
                    for mark_panel, mark_set in risk_views.items():
                        for valuation, t in (("own_deadline", deadline), ("common_30_minute", 1800)):
                            if mark_panel == "this_deadline_mark" and valuation == "common_30_minute":
                                continue
                            marked = sorted(mark_set)
                            dates = [day[pid] for pid in marked]
                            values = [marked_loss(rs[pid], marks[pid][str(t)]) for pid in marked]
                            stats = (empirical_cvar(values, weights=date_balanced_weights(dates), dates=dates)
                                     if values else {})
                            es = stats.get("cvar")
                            executed = equal_date_mean([rs[pid]["executed_bp"] for pid in marked], dates) if dates else None
                            risk.append(dict(**ident, policy_status=availability, mark_cohort=mark_panel, valuation=valuation,
                                             n_starts=len(marked), n_dates=len(set(dates)),
                                             completed_on_same_marked_starts=sum(rs[pid]["completed"] for pid in marked),
                                             marked_mean_bp=stats.get("empirical_mean"), mean_executed_bp=executed,
                                             mean_residual_mark_bp=None if executed is None else stats["empirical_mean"] - executed,
                                             var95_bp=stats.get("var"), cvar95_bp=es,
                                             cvar95_usd=None if es is None else es * size / 1e4,
                                             tail_starts=stats.get("tail_observed_cases"), tail_dates=stats.get("tail_observed_dates"),
                                             low_date_support=len(set(dates)) < 3))
                    if policy == POLICIES[0] or policy not in supported:
                        continue
                    refs = [POLICIES[0]]
                    if policy.endswith("_slope_changes") or (policy.endswith("_slopes") and not policy.endswith("_no_slopes")):
                        family = policy.split("_",1)[0]
                        refs.append(family+"_no_slopes")
                        if policy.endswith("_slope_changes"):
                            refs.append(family+"_slopes")
                    for reference in refs:
                        base = records[reference]
                        for pair_panel, pair_rows in (
                            ("both_policies_complete", [pid for pid in selection if rs[pid]["completed"] and base[pid]["completed"]]),
                            ("all_supported_policies_complete", common_completed),
                        ):
                            dates = [day[p] for p in pair_rows]
                            fields=("executed_bp", "walking_bp", "spread_bp", "timing_bp")
                            diffs={f:[rs[p][f] - base[p][f] for p in pair_rows] for f in fields}
                            weights = date_balanced_weights(dates) if dates else None
                            cvars = [empirical_cvar([column[pid]["executed_bp"] for pid in pair_rows],weights=weights,dates=dates)["cvar"]
                                     if dates else None for column in (rs,base)]
                            paired.append(dict(**ident, reference=reference, comparison=pair_panel, n_starts=len(pair_rows),
                                               n_dates=len(set(dates)), policy_executed_cvar95_bp=cvars[0], reference_executed_cvar95_bp=cvars[1],
                                               **{f"delta_{f}":equal_date_mean(v,dates) if v else None for f,v in diffs.items()},
                                               exploratory_p=date_test(diffs["executed_bp"],dates)))
                        for mark_panel, mark_set in risk_views.items():
                            marked = sorted(mark_set)
                            dates = [day[p] for p in marked]
                            lhs = [marked_loss(rs[p], marks[p][str(deadline)]) for p in marked]
                            rhs = [marked_loss(base[p], marks[p][str(deadline)]) for p in marked]
                            diffs = [x-y for x,y in zip(lhs,rhs,strict=True)]
                            weights = date_balanced_weights(dates) if dates else None
                            tail_diff = (empirical_cvar(lhs,weights=weights,dates=dates)["cvar"] -
                                         empirical_cvar(rhs,weights=weights,dates=dates)["cvar"]) if dates else None
                            pairs_risk.append(dict(**ident, reference=reference, mark_cohort=mark_panel, n_starts=len(marked),
                                                   n_dates=len(set(dates)), cvar95_delta_bp=tail_diff,
                                                   mean_delta_bp=equal_date_mean(diffs,dates) if dates else None,
                                                   exploratory_p=date_test(diffs,dates)))
    tests = paired + pairs_risk
    adjusted = holm_adjust([nan if r["exploratory_p"] is None else r["exploratory_p"] for r in tests])
    for r, p in zip(tests, adjusted, strict=True):
        r["exploratory_holm_p"] = float(p) if isfinite(p) else None
    output.mkdir(parents=True,exist_ok=True)
    for name, rows in (("completion.csv",summary),("marked_risk.csv",risk),("paired_completed_cost.csv",paired),
                       ("paired_marked_risk.csv",pairs_risk),("support.csv",support),
                       ("model_use.csv",usage),("cohort_starts.csv",cohort_rows),("cases.csv",case_rows)):
        write_csv(output,name,rows)
    display_risk = {(r["target_usd"], r["deadline_min"], r["panel"], r["policy"]): r for r in risk
                    if r["mark_cohort"] == "all_deadline_marks" and r["valuation"] == "own_deadline"}
    compact = []
    for row in summary:
        identity = tuple(row[field] for field in ("target_usd", "deadline_min", "panel", "policy"))
        entry = display_risk[identity]
        compact.append(dict(**row, **{key:entry[key] for key in ("n_starts", "n_dates", "completed_on_same_marked_starts",
                      "var95_bp","cvar95_bp","cvar95_usd","tail_starts","tail_dates")}))
    write_csv(output,"completion_and_cvar.csv",compact)
    across = []
    if 1_000_000 in targets and len(targets) > 1:
        baseline = 1_000_000
        for size in targets:
            if size == baseline:
                continue
            paired_starts = qualified[size] & qualified[baseline]
            for panel, selected in (("pair_max_overlap", paired_starts),
                                    ("all_targets_shared", shared_all),
                                    ("through_1250k_shared", shared_primary)):
                if not selected <= paired_starts:
                    continue
                starts = sorted(selected)
                marked = sorted(selected & all_markable)
                scored_dates = [day[pid] for pid in marked]
                for deadline, policy in product(DEADLINES, available[size]):
                    left = [idx[size, deadline, policy, pid] for pid in starts]
                    right = [idx[baseline, deadline, policy, pid] for pid in starts]
                    if policy not in POLICIES[:2] and not all(any(r.get("model_active_decisions",0)>0 for r in rows) for rows in (left,right)):
                        status = "learned_signal_missing_on_one_or_both_sides"
                    else:
                        status = "model_used" if policy not in POLICIES[:2] else "benchmark"
                    done_l = sum(r["completed"] for r in left)
                    done_r = sum(r["completed"] for r in right)
                    x, y = [[marked_loss(idx[t, deadline, policy, pid], marks[pid][str(deadline)]) for pid in marked]
                            for t in (size, baseline)]
                    weights = date_balanced_weights(scored_dates) if marked else None
                    sx, sy = [empirical_cvar(values, weights=weights, dates=scored_dates)["cvar"] if marked else None
                              for values in (x,y)]
                    across.append(dict(target_usd=size, reference_target_usd=baseline, deadline_min=deadline//60,
                                       panel=panel, policy=policy, policy_status=status, matched_starts=len(starts),
                                       dates=len({day[pid] for pid in starts}), target_completed=done_l, reference_completed=done_r,
                                       completed_delta=done_l-done_r,
                                       completed_both=sum(l["completed"] and r["completed"] for l,r in zip(left,right,strict=True)),
                                       marked_starts=len(marked), marked_dates=len(set(scored_dates)),
                                       target_cvar95_bp=sx, reference_cvar95_bp=sy,
                                       cvar95_delta_bp=None if sx is None else sx-sy))
    if across:
        write_csv(output, "matched_size_vs_1m.csv", across)
    (output/"manifest.json").write_text(json.dumps(dict(frozen_start_count=len(ids),frozen_date_count=len(set(day.values())),
        all_required_marks=len(all_markable),deadlines_seconds=DEADLINES,targets_usd=targets,
        included_prior_1m_reference=1_000_000 in targets,
        common_below_5m={"starts":len(shared_primary),"risk_starts":len(shared_primary & all_markable)},
        common_all_targets={"starts":len(shared_all),"risk_starts":len(shared_all & all_markable)},
        terminal_marks_sha256=sha(MARKS),outcome_inputs=inputs,holm_nonempty_tests=sum(r["exploratory_p"] is not None for r in tests)),
        indent=2)+"\n")


if __name__ == "__main__":
    selected = tuple(int(value) for value in sys.argv[1:]) or SIZES
    run(selected, HERE / ("comparison" if selected == SIZES else "staging-comparison"))

