"""Independently verify every retained fill and aggregate tape parity."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "dollar-models-20261205"
TIERS = [1000, 10000, 100000, 1000000]
KEYS = ("program_id", "dollars", "deadline_seconds", "policy")


def key(row):
    return tuple(row[name] for name in KEYS)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def rel_equal(left, right):
    return math.isclose(left, right, rel_tol=2e-12, abs_tol=1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiers", type=int, choices=TIERS, nargs="*")
    args = parser.parse_args()
    authorized_depth = {}
    depth_path = OUT / "qualified-observed-depth.jsonl.gz"
    depth_manifest = json.loads((OUT / "depth-normalizer-manifest.json").read_text())
    assert digest(depth_path) == depth_manifest["sha256"]
    with gzip.open(depth_path, "rt") as source:
        for line in source:
            row = json.loads(line)
            for elapsed, session, total, top3 in row["depths"]:
                k = (row["program_id"], elapsed, session)
                assert k not in authorized_depth
                authorized_depth[k] = total, top3
    assert len(authorized_depth) == depth_manifest["qualified_rows"]
    findings = []
    for tier in (args.tiers or TIERS):
        path = OUT / f"fill-tapes-{tier}.jsonl.gz"
        basepath = BASE / f"replay-outcomes-{tier}.jsonl"
        base_hash = digest(basepath)
        base_manifest = json.loads((BASE / f"replay-outcomes-{tier}.meta.json").read_text())
        assert base_hash == base_manifest["replay_outcomes_sha256"]
        with basepath.open() as source:
            frozen = {key(row): row for row in map(json.loads, source)}
        assert len(frozen) == 1696
        count = Counter()
        with gzip.open(path, "rt") as source:
            for line in source:
                row = json.loads(line)
                case = key(row)
                fills = row.pop("fills")
                reference = frozen.pop(case)
                assert row.keys() == reference.keys(), (case, row.keys() ^ reference.keys())
                for k, value in row.items():
                    if isinstance(value, float):
                        assert rel_equal(value, reference[k]), (case, k, value, reference[k])
                    else:
                        assert value == reference[k], (case, k, value, reference[k])
                assert row["filled_children"] == len(fills)
                last = 0
                last_session = None
                for elapsed, q, near, cash, session in fills:
                    assert last < elapsed <= row["deadline_seconds"]
                    total, top3 = authorized_depth[(row["program_id"], elapsed, session)]
                    assert near == top3 and 0 < q <= min(25, 0.05*total)+1e-9 and cash > 0
                    count["after_capture_change"] += last_session is not None and last_session != session
                    last, last_session = elapsed, session
                assert rel_equal(math.fsum(fill[1] for fill in fills), row["shares_filled"])
                assert rel_equal(math.fsum(fill[3] for fill in fills), row["spend"])
                count["children"] += len(fills)
                count["paths"] += 1
                count["completed_paths"] += bool(row["completed"])
        assert not frozen
        findings.append(dict(tier=tier, zero_impact_sha256=base_hash, fills_sha256=digest(path), **count))
    print(json.dumps(dict(status="passed", depth_sha256=depth_manifest["sha256"], checks=findings), indent=2))


if __name__ == "__main__":
    main()
