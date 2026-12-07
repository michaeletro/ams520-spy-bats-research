# Reproduce the AMS 520 results

**Entry point:** [notebooks/AMS520_SPY_BATS.ipynb](notebooks/AMS520_SPY_BATS.ipynb). The notebook uses the final report's tested configurations and covers displayed sweep-cost prediction, chronological pacing replay, matched-dollar completion and tail risk, price-pressure sensitivity, and the quote-removal diagnostic.

## Run locally

Use Python 3.12. From the repository root:

~~~sh
python -m venv .venv
~~~

Activate the environment with `. .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

~~~sh
python -m pip install -r requirements-summary.txt
python -m unittest discover -s tests -p 'test_ams520_*.py' -v
python -m jupyter lab --notebook-dir=.
~~~

Open the entry-point notebook, choose the Python 3 kernel from the environment, and use **Run All**. It checks the hashes of the frozen tables before regenerating the analysis. Running it from the repository root or its notebooks folder works.

## Evidence scope

The notebook recalculates pooled held-out RMSE, compares the completion and risk numbers on the exact cohort specified by the studies, plots the saved date-omission and stress results, and checks that the quote proxy does not support live impact calibration. The analytic price-pressure break-evens are saved solver results from the original fixed-fill tape calculation. The notebook checks that the aggregate grid brackets them and exposes the depth and half-life sensitivity.

This path uses the 16 whitelisted aggregate tables in [submission_data](submission_data/README.md). It does not need any data credential, TWS session, proprietary feed callback, quote-, order-, case-, or child-fill-level file. This is a report-level reproduction from saved estimates and grouped replay summaries. Training the original models, rechecking the date-qualified observations and re-running the simulator require the original, authorized capture inputs and dated releases, which are separate from this path. The packaged computational source supports inspection of the fitting and replay logic. The underlying research did not have access to licensed signed Cboe BZX execution data.

## Reading the results

- Static cost prediction uses five held-out dates. Compare slope-augmented and base within each cost family.
- The fixed-unit view keeps all 53 starts for completion. Marked tail statistics use 39 starts, and the paired completed-cost tests use 14 starts. These answer different questions.
- Matched-dollar charts report completion and CVaR on the same 35 marked starts across the supported target tiers. The sealed $1M result is a reference and does not enter the 12 headline counts.
- The $5M tier has two eligible starts and no qualified deadline mark. Its CVaR stays blank.
- The 1M / 30-minute assumed pressure stress uses its original 39 marked starts. The 0.106 and 0.119 crossover values depend on the scenario assumptions. No causal buy-pressure or decay estimate is available from this data.

## Execution robustness extension

The notebook reproduces two distinct exercises for 200-unit orders. The earlier 60-second study varied the remaining-inventory penalty and fee in the controller and reran decisions. The 30-minute analysis applies a hypothetical charge per positive fill on frozen paths and measures how that changes marked CVaR. It also decomposes each policy's tail loss on its own tail starts. The 60-second grid has 682 starts and 590 common marks per eligibility track. The 30-minute analysis uses 53 starts for replay completion and 39 common marks for risk. The [archived-input instructions](original_experiments/README-sensitivities.md) document how to regenerate the new aggregates with authorized local artifacts.


## December 7 final-paper extension

The same notebook now verifies six extra final-paper analytical tables and plots
child-cap completion/risk, retrospective regime rankings, and the frozen November18
follow-up. The child-cap chart fixes 39 marks; the fresh-date comparison keeps
39 starts/38 marks and an eight-start activated diagnostic. These scopes do not
replace one another. The original case-level CVaR was independently validated;
the public aggregates alone do not regenerate its individual loss distribution.

Run the unchanged summary dependency installation, unit tests and notebook Run All.
The existing GitHub Actions workflow executes those exact commands with no secrets.
Original-driver source and opt-in private input instructions are in
original_experiments/README-later-experiments.md. The additional synthetic rule
fixture uses requirements-replay.txt:

    python -B original_experiments/steep-book-holdout-20261205/test_replay_challenger.py

Public data intentionally omit the per-second trace, raw ladders, model pickles,
callback archives, individual fills and every account credential. Full refits,
source-clock audit, execution replay and trajectory regeneration require separately
authorized original data and frozen releases. No venue redistribution rights are
asserted by the software license.
