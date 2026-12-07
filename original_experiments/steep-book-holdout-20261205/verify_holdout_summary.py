"""Independently reconcile the holdout summary to sealed paired outcome rows."""
import csv
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
POLICIES = ("fastest_feasible", "steep_monotone_then_fastest")
THRESHOLD = Decimal("0.7291981230289103")


def only(value):
    unique = set(value)
    assert len(unique) == 1
    return unique.pop()


def exact_risk(marked, policy):
    by_day = defaultdict(list)
    for _, outcomes in marked:
        state = outcomes[policy]
        by_day[state["day"]].append(Fraction(str(state["marked_shortfall_bps"])))
    total = len(by_day)
    weighted = [(loss, Fraction(1,total*len(values)))
                for values in by_day.values() for loss in values]
    mean = sum(loss*weight for loss,weight in weighted)
    remaining = Fraction(1,20)
    tail = Fraction(0)
    for loss, weight in sorted(weighted, reverse=True):
        amount = min(remaining,weight)
        tail += loss*amount
        remaining -= amount
        if not remaining:
            break
    assert not remaining
    return float(mean),float(tail*20)


def main(path):
    samples = defaultdict(list)
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for line in stream:
            src = json.loads(line)
            flags = src["meta"]
            o = {row["policy"]:row for row in src["outcomes"]}
            day = only(row["day"] for row in o.values())
            assert day > "2026-11-09" and day != "2026-11-17"
            for key in ("start_grid_id","start_us","start_ns","deadline_ns","terminal_mark_grid_id",
                        "terminal_mark_available","target_quantity_exact","research_cash_budget"):
                only(row[key] for row in o.values())
            cap = min(Decimal(100), Decimal(flags["arrival_displayed_ask_depth"])/20,Decimal(200))
            assert Decimal(flags["initial_feasible_child_exact"]) == cap
            raw_slope = flags["arrival_ask_slope_bp_per_1000"]
            steep = raw_slope is not None and Decimal(str(raw_slope)) > THRESHOLD
            crosses = cap > Decimal(flags["arrival_best_ask_units"])
            assert flags["triggered"] == (steep and crosses)
            labels = ["all",day]
            if steep:
                labels.append("steep")
            if steep and crosses:
                labels.extend(("triggered",day+" triggered"))
            for label in labels:
                samples[label].append((flags,o))
            for row in o.values():
                assert row["expected_price_change_bps"] == 0 and row["child_cap"] == 100
                assert row["deadline_seconds"] == 600 and row["switch_second"] == 300
                assert row["research_cash_spent"] <= row["research_cash_budget"]
    with (ROOT/"paired_summary.csv").open(newline="") as stream:
        published={r["sample"]:r for r in csv.DictReader(stream)}
    for label, row in published.items():
        group=samples[label]
        marked=[(flags,o) for flags,o in group if only(x["terminal_mark_available"] for x in o.values())]
        assert len(group)==int(row["starts"]) and len(marked)==int(row["verified_marks"])
        for name,policy in zip(("fastest","challenger"),POLICIES):
            assert sum(o[policy]["completed"] for _,o in group)==int(row[f"{name}_completed"])
            keys=(f"{name}_mean_marked_shortfall_bp",f"{name}_cvar95_bp")
            if marked:
                for key,value in zip(keys,exact_risk(marked,policy)):
                    assert abs(float(row[key])-value)<1e-10
            else:
                assert all(not row[key] for key in keys)
    print(json.dumps({"paired_starts":len(samples["all"]),"groups_validated":len(published),
                      "independent_rational_tail_check":True,"matched_start_and_mark_identity":True,
                      "arrival_trigger_recomputed":True}))


if __name__=="__main__":
    main(Path(sys.argv[1]))

