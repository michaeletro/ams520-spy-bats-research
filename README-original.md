# Original SPY/BATS analysis code

The report and notebook reproduce published exhibits from saved evidence. This directory set also contains the original research implementation for fitting, testing, and replaying against independently obtained, authorized source inputs. The engines are offline. They do not connect to a broker, place orders, or require credentials.

## Code entry points

| Research step | Source |
| --- | --- |
| Build observed sweep-cost labels | `research/liquidity_aware_hedging/orderbook/cost_curve_data.py` |
| Fit model families and compare chronological folds | `orderbook/cost_slope_ablation.py`, `orderbook/all_date_static_cost.py`, `original_experiments/run_all_date_static_cost_20261114.py` |
| Fit six pacing versions, enforce release timing, and build slope changes | `orderbook/daily_gap_models.py`, `orderbook/zero_price_purchasing.py` |
| Choose the next child size and replay it at qualified quotes | `orderbook/long_deadline_optimizer.py`, `orderbook/minute_deadline_purchasing.py`, `original_experiments/minute-deadline-purchasing-20261115/run_comparison.py` |
| Refit and replay dollar targets | `original_experiments/dollar-models-20261205/` and `original_experiments/dollar-followup-20261205/{mid,high}/` |
| Verify matched cohorts and compare CVaR and completion | `orderbook/minute_inference.py`, `orderbook/purchasing_inference.py`, `original_experiments/dollar-followup-20261205/compare_followup.py` |
| Stress added pressure or estimate the displayed quote-removal proxy | `original_experiments/dollar-impact-20261205/`, `original_experiments/empirical-pressure-20261205/` |

Paths starting with `orderbook/` in the table are relative to `research/liquidity_aware_hedging/`.

## Run offline software tests

Use Python 3.12 on Linux, macOS, or WSL. The archived parallel refit and replay drivers use multiprocessing's POSIX `fork` context.

~~~sh
python -m pip install -r requirements-replay.txt
PYTHONPATH=research/liquidity_aware_hedging python -m unittest discover -s tests/orderbook
(cd original_experiments/matched-feature-purchasing-20261115 && python -m unittest test_matched_engine)
(cd original_experiments/dollar-impact-20261205 && python -m unittest test_risk)
(cd original_experiments/empirical-pressure-20261205 && python -m unittest test_replay_empirical)
~~~

## Historical replay inputs

The archived command-line drivers depend on exactly the original input versions. Keep original per-study folder names and use a private scratch copy of `original_experiments/` for data and generated outputs. Set `SPY_BATS_REPO_ROOT` to the absolute path of this repository if the scratch copy lives outside it. When a driver needs the original broader checkout for software-provenance verification, set the variable to that exact checkout instead. The latter check also covers legacy code and tests beyond the core published here.

- The static driver expects its pinned chronological cache under `chronological-cache/` and the frozen `all-data-comparison-design-20261114.json`.
- The fixed-unit and dollar runs expect the previously audited matrix export under `daily-snapshot-matrix-20261115/exports`. The fixed-unit driver also needs the frozen experiment design and software proof, previous forecast releases and caches, and the earlier study package. Set `SPY_BATS_LONG_DEADLINE_PACKAGE` to the unpacked long-deadline package when it lives elsewhere.
- The historical matched-engine entry point additionally expects its sealed input and prior software proof. Set `SPY_BATS_MINUTE_PACKAGE` to the unpacked minute-deadline package when it lives elsewhere.
- The pressure and proxy drivers consume original terminal marks, replay outcomes, fill tapes, and quote events from the named sibling directories. Quoted records do not identify aggressive executions.
- The snapshots preserve thresholds and digest checks. Market observations, prior model binaries, original outcomes, and those historical input packages are outside this source extract. Use only trusted, authorized archives and model files. The offline fixture tests verify software behavior without those inputs.

Desktop-specific paths were replaced in the archived drivers with relative paths and explicit optional environment settings. A lazy dependency on the automated reporting worker was replaced by its unchanged pure shape calculations so this source does not require the server, scheduler, or brokerage setup.
