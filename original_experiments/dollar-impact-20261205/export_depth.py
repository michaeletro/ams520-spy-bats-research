"""Export observed depth normalizers for certified tape frames."""
from pathlib import Path
import gzip
import hashlib
import json

import export_tapes as tape
from replay_runner import EMPIRICAL_DEADLINES, MODE, NS, minute_source_opportunities, parse_ask_ladder, source_cohort

OUTPUT = Path(__file__).resolve().parent
TARGET = OUTPUT / "qualified-observed-depth.jsonl.gz"


def main():
    _, cohort = source_cohort()
    rows_written = 0
    temp = TARGET.with_suffix(".tmp")
    with gzip.open(temp, "wt", compresslevel=4) as wide:
        for program in cohort["programs"]:
            pid = program["metadata"]["program_id"]
            start = int(program["rows"][0]["decision_ns"])
            qualified = {}
            for deadline in EMPIRICAL_DEADLINES:
                scan = minute_source_opportunities(program, deadline, MODE)
                rows = scan["eligible_current_rows"]
                terminal = scan["actual_terminal_row"]
                if terminal is not None:
                    rows = [*rows, terminal]
                for row in rows:
                    qualified[str(row["grid_id"])] = row
            output = []
            for row in sorted(qualified.values(), key=lambda r: int(r["decision_ns"])):
                elapsed, remainder = divmod(int(row["decision_ns"]) - start, NS)
                assert remainder == 0
                if elapsed == 0:
                    continue
                ladder = parse_ask_ladder(row["ask_ladder_json"])
                output.append([elapsed, str(row["session_id"]), float(sum(q for p, q in ladder)),
                               tape.depth_top3(row["ask_ladder_json"])])
            assert len(output) == len({(r[0], r[1]) for r in output})
            wide.write(json.dumps(dict(program_id=pid, depths=output), separators=(",", ":")) + "\n")
            rows_written += len(output)
    temp.replace(TARGET)
    report = OUTPUT / "depth-normalizer-manifest.json"
    with TARGET.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    report.write_text(json.dumps(dict(status="complete", file=TARGET.name, sha256=digest, qualified_rows=rows_written,
                  depth_columns=["elapsed_seconds", "session_id", "observed_total_ask_depth", "observed_top3_ask_depth"],
                  depth_scope="all observed levels of same authorized recorded ask ladder for each qualified frame"), indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
