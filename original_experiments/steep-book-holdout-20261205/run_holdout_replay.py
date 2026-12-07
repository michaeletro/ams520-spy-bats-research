"""Write paired holdout outcomes privately from the authorized canonical archive."""
from argparse import ArgumentParser
import gzip
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import tempfile

from threadpoolctl import threadpool_limits

from replay_challenger import (
    DEADLINE, MODE, ROOT, TRACK, UPPER_TERCILE, replay_pairs, require,
)

from orderbook.minute_source import build_minute_source_cohort


PROTOCOL_SHA256 = "74e4c4aa0fce43f220eff5d9cc72a4c396db8af33db97502617ecfc2e55077d2"
EXCLUDED_DATES = {"2026-11-17"}


def cohort_from_source(source):
    cohort = build_minute_source_cohort(
        source["daily_frames"], sessions=source["sessions"],
        quantity=250, anchor_deadline_seconds=DEADLINE,
    )
    programs = cohort["programs"]
    dates = [program["rows"][0]["day"] for program in programs]
    require(all(date > "2026-11-09" and date not in EXCLUDED_DATES for date in dates),
            "Already examined dates appear in the holdout roster")
    identities = [program["metadata"]["program_id"] for program in programs]
    require(len(set(identities)) == len(identities), "Holdout program IDs are not unique")
    return programs


def sanitized(rows):
    return [
        {key: (None if isinstance(value, float) and not isfinite(value) else value)
         for key, value in row.items()}
        for row in rows
    ]


def save_pairs(programs, provider, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".paired-replay-", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
            for pair in replay_pairs(programs, forecast_provider=provider):
                line = {"meta": pair["meta"], "outcomes": sanitized(pair["outcomes"])}
                stream.write(json.dumps(line, allow_nan=False, separators=(",", ":")) + "\n")
                written += 1
        require(written == len(programs), "Not every admitted start produced paired outcomes")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return written


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--output", default=ROOT / "private/paired_outcomes.jsonl.gz", type=Path)
    args = parser.parse_args()
    protocol_sha = hashlib.sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest()
    require(protocol_sha == PROTOCOL_SHA256, "Preregistered replay protocol changed")
    require(not args.output.exists(), "Choose a new output pathname for an independent run")
    from model.frozen_q200_holdout import load_holdout

    with threadpool_limits(limits=1):
        source, prepared, provider, summary = load_holdout(
            args.source, expected_manifest_sha256=args.expected_source_sha256,
        )
        programs = cohort_from_source(source)
        print(f"Admitted {len(programs)} pre-policy starts", flush=True)
        require(programs, "No qualifying unseen replay start reached the preregistered admission gate")
        written = save_pairs(programs, provider, args.output)
    print(json.dumps({
        "paired_starts": written, "track": TRACK, "operational_mode": MODE,
        "deadline_seconds": DEADLINE, "cutoff_bp_per_1000": UPPER_TERCILE,
        "source_manifest_sha256": args.expected_source_sha256, "protocol_sha256": protocol_sha,
    }), flush=True)


if __name__ == "__main__":
    main()
