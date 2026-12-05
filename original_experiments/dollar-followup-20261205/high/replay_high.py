"""Replay the archived eight policies at exact arrival-fixed dollar targets."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from time import monotonic

WORK = Path(__file__).resolve().parent
BASE = WORK.parents[1] / "dollar-models-20261205"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
import fit_dollars as fit
import replay_runner as replay

TARGETS = (1_250_000, 5_000_000)
ADMITTED = {}


def release_dependencies(indices, tiers, deadlines):
    """Only calibrated releases usable by one or more qualified decisions."""
    for tier in tiers:
        replay.SCHEDULED_DATES[tier] = {}
        with (WORK / f"fit_{tier}_release_schedule.csv").open() as handle:
            schedule = tuple((row["day"], int(row["release_decision_us"]))
                             for row in csv.DictReader(handle) if row["release_decision_us"])
        assert all(a[1] < b[1] for a, b in zip(schedule, schedule[1:]))
        for index in indices:
            last = max(
                (int(row["decision_us"]) for deadline in deadlines
                 for row in replay.DEADLINE_SCANS[index, deadline]["eligible_current_rows"]),
                default=-1,
            ) if ADMITTED[tier][index] else -1
            replay.SCHEDULED_DATES[tier][index] = tuple(day for day, release in schedule if release <= last)


def main():
    ap = ArgumentParser()
    ap.add_argument("sizes", type=int, choices=TARGETS, nargs="+")
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = ap.parse_args()
    args.mode = "stream"
    args.smoke = False
    started = monotonic()

    replay.OUT = WORK
    fit.OUT = WORK
    replay.DOLLAR_PROVIDER_FACTORY = fit.provider
    replay.scheduled_release_dependencies = release_dependencies
    _, cohort = replay.source_cohort()
    replay.PROGRAMS.extend(cohort["programs"])
    fit.load_points()
    indices = range(len(replay.PROGRAMS))
    assert len(indices) == 53
    deadlines = replay.EMPIRICAL_DEADLINES
    for index, program in enumerate(replay.PROGRAMS):
        for deadline in deadlines:
            replay.DEADLINE_SCANS[index, deadline] = replay.minute_source_opportunities(
                program, deadline, replay.MODE
            )
    for size in args.sizes:
        gates = []
        ADMITTED[size] = []
        for program in replay.PROGRAMS:
            start = program["rows"][0]
            q = fit.target_quantity(size, start["midpoint"])
            eligible = replay._capacity(start, q)
            ADMITTED[size].append(eligible)
            gates.append(dict(program_id=program["metadata"]["program_id"], day=start["day"],
                              dollars=size, exact_target_units=str(q),
                              full_target_start_qualified=eligible))
        fit.pd.DataFrame(gates).to_csv(WORK / f"arrival_gates_{size}.csv", index=False)
        print(f"{size}: {sum(ADMITTED[size])}/{len(gates)} admissible, {len(replay.POLICIES)} policies", flush=True)
    replay.stream_replay(args, indices, tuple(args.sizes), deadlines, started)
    for size in args.sizes:
        rows = [json.loads(s) for s in (WORK / f"replay-outcomes-{size}.jsonl").read_text().splitlines()]
        assert sum(r["admissible"] for r in rows) == sum(ADMITTED[size]) * len(deadlines) * len(replay.POLICIES)
        assert len({(r["program_id"],r["deadline_seconds"],r["policy"]) for r in rows}) == len(rows) == 1696
        print(f"{size}: {len(rows)} validated outcome rows", flush=True)


if __name__ == "__main__":
    main()
