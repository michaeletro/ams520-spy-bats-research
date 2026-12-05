"""Common cohorts and 30-minute residual valuation for benchmark sensitivity."""
from collections import Counter
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (ROOT / "benchmark-outcomes.jsonl").read_text().splitlines()]
idx = {(r["dollars"],r["deadline_seconds"],r["policy"],r["program_id"]):r for r in rows}
assert len(rows) == len(idx) == 2120
sizes = (1000,10000,100000,1000000,10000000)
deadlines = (300,600,900,1800)
policies = ("fastest_feasible","twap")
ids = sorted({r["program_id"] for r in rows})
assert len(ids) == 53
marks = json.loads((ROOT / "dollar_terminal_marks.json").read_text())
output = []

for size in sizes:
    common = [pid for pid in ids if all(idx[size,t,policy,pid].get("qualified_deadline_mark")
                                         for policy in policies for t in deadlines)]
    for t in deadlines:
        for policy in policies:
            observations = []
            for pid in common:
                case = idx[size,t,policy,pid]
                reference = idx[size,1800,policy,pid]
                midpoint = marks[pid]["1800"]
                assert midpoint is not None and marks[pid][str(t)] is not None
                shares_left = 1 - case["completion_fraction"]
                cost = case["executed_bp"] + shares_left * 1e4 * (midpoint / case["arrival_midpoint"] - 1)
                if t == 1800:
                    assert abs(cost-reference["marked_loss_bp"]) < 1e-6
                observations.append((case["day"],cost,case["marked_loss_bp"]))
            counts = Counter(x[0] for x in observations)
            for mark, pos in [('original_deadline',2),('common_30_minute',1)]:
                remaining, tail, mean, n_tail, tail_dates, var = .05, 0., 0., 0, set(), None
                for obs in sorted(observations,key=lambda r:r[pos],reverse=True):
                    w = 1 / (len(counts) * counts[obs[0]])
                    mean += w * obs[pos]
                    if remaining > 1e-12:
                        used = min(remaining,w)
                        remaining -= used
                        tail += used*obs[pos]
                        n_tail += 1
                        tail_dates.add(obs[0])
                        var = obs[pos]
                output.append(dict(target_usd=size,deadline_minutes=t//60,policy=policy,mark=mark,
                                   common_starts=len(observations),dates=len(counts),mean_bp=mean if observations else None,
                                   var95_bp=var,cvar95_bp=tail/.05 if observations else None,
                                   tail_cases=n_tail,tail_dates=len(tail_dates)))
with (ROOT/"benchmark-common-cohort.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)

