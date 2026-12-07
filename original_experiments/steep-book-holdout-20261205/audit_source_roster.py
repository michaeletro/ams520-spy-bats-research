"""Direct replay-eligible roster and trigger audit without reading policy outcomes."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from replay_challenger import DEADLINE, trigger_metadata, require
from run_holdout_replay import cohort_from_source

from orderbook.daily_gap_data import load_gap_daily_source
from orderbook.minute_source import minute_clock_key


def audit_roster(source):
    programs = cohort_from_source(source)
    counts = Counter()
    next_day = {}
    next_clock = {}
    for program in programs:
        arrival = program["rows"][0]
        scope = (arrival["day"], minute_clock_key(arrival))
        wall, native = map(int, (arrival["decision_us"], arrival["decision_ns"]))
        require(wall >= next_day.get(scope[0], -1) and native >= next_clock.get(scope, -1),
                "Current-only roster violates the original 601-second spacing")
        next_day[scope[0]] = wall + (DEADLINE + 1) * 1_000_000
        next_clock[scope] = native + (DEADLINE + 1) * 1_000_000_000
        trigger = trigger_metadata(arrival)
        counts[scope[0], "starts"] += 1
        for name in ("slope_available", "steep_at_arrival", "initial_child_would_walk", "triggered"):
            counts[scope[0], name] += trigger[name]
    date_outputs = {}
    for day in source["source_identity"]["catalog_dates"]:
        date_outputs[day] = {
            field: counts[day, field]
            for field in ("starts", "slope_available", "steep_at_arrival", "initial_child_would_walk", "triggered")
        }
    assert sum(row["starts"] for row in date_outputs.values()) == len(programs)
    return dict(total_starts=len(programs), by_date=date_outputs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--expected-source-sha256", required=True)
    args = parser.parse_args()
    source = load_gap_daily_source(args.source, expected_manifest_sha256=args.expected_source_sha256)
    print(json.dumps(audit_roster(source), indent=2))


if __name__ == "__main__":
    main()
