# Archived experiment drivers

These are the computational drivers used for the later child-cost comparisons, child-cap stress test and November 18 steep-book holdout. They complement the model, replay and inference modules in the repository. The final notebook reproduces the reported comparisons from aggregate tables without this private replay workflow.

| Driver | Role |
| --- | --- |
| child-cost-validation-20261205/forecast/forecast_study.py | Compare timestamp-available forecasts with current-book persistence on matched origins and horizons |
| child-cost-validation-20261205/replay/run_replays.py | Compare the cumulative-parent increment and child-from-touch planning costs |
| child-cost-validation-20261205/oracle/run_hindsight.py | Build diagnostic hindsight benchmarks on shared starts |
| paired-child-cap-replay-20261205/run_cap_replay.py | Re-run 25-, 50- and 100-unit caps under the original date, depth, cash, continuity and fill constraints |
| steep-book-holdout-20261205/run_holdout_replay.py | Apply the prespecified steep-book rule to the November 18 release and pair it with fastest feasible |
| steep-book-holdout-20261205/extract_worst_triggered_trace.py | Verify and trace both policies on the challenger's largest activated loss |
| [dynamic-pressure-20261207](dynamic-pressure-20261207) | Rerun the $1M pacing policies with assumed pressure entering later prices, cash checks, and learned requests |

## Authorized local input

Run the drivers from the repository with Python 3.12, requirements-replay.txt and authorized archived sources. Set SPY_BATS_PRIVATE_STUDIES to the directory containing the original prepared study trees. Paths relative to the submission repository resolve the bundled orderbook code. The earliest study's original study support module and its frozen protocols must remain available alongside the appropriate private forecast caches and manifests.

The forecast experiment expects the pinned daily matrix and verified Q200 fits in the earlier gap-aware study. The cap and child-cost experiments require the frozen minute study's source cohort and replay paths. The fresh holdout takes an explicit November 18 matrix and its expected manifest hash, loads the validated frozen Q200 model release, and checks the date eligibility and rule hash before running. The holdout manifest is b308460689ac1a6a726742df697ca879617b2641f07048ae4bee378f06b79906. Read its included PROTOCOL.md for the selection, trigger and risk definitions.

Only load your own trusted archived model files. These executables do not need broker login and do not connect to a trading API. The private inputs, per-start results, and price trace remain outside the submission repository. Run against a local research copy and keep generated outputs private. The newest originals were ported only for input paths. Source hashes in the guards continue to pin the tested simulator and releases.
