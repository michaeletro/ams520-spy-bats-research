# Order Size, Book Slope, and SPY Purchase Pacing

[![Reproduce submission notebook](https://github.com/michaeletro/ams520-spy-bats-research/actions/workflows/reproduce-notebook.yml/badge.svg)](https://github.com/michaeletro/ams520-spy-bats-research/actions/workflows/reproduce-notebook.yml)

Michael Perez · AMS 520 Machine Learning in Quantitative Finance and AMS 518 Advanced Stochastic Models, Risk Assessment, and Portfolio Optimization · Fall 2026

Does adding bid and ask slope improve estimates of displayed purchase cost, and do the estimates improve the pace of a fixed SPY buy? We train two cost-curve families on chronological SPY/BATS displayed-book data and compare the resulting schedules on the same starts and fill constraints. Expected midpoint movement is held at zero. Completion, marked shortfall and empirical tail loss are reported separately.

## Combined AMS 518 and AMS 520 submission

The two courses share one SPY/BATS study, the [15-page joint project report](papers/final/AMS518_AMS520_Project_Report.pdf) and the [15-minute PowerPoint with timed notes](presentation/final/AMS518_AMS520_Presentation.pptx). The report connects the AMS 520 forecast tests to the AMS 518 sizing, pacing and tail-risk analysis.

### AMS 518

- [Calculation workbook (Excel)](papers/final/AMS518_Calculation_Tables.xlsx)

### AMS 520

- [Executed Jupyter notebook](notebooks/AMS520_SPY_BATS.ipynb) and [reproduction instructions](SUBMISSION_REPRODUCTION.md)

### Research code

[Download the research code ZIP for both courses](https://github.com/michaeletro/ams520-spy-bats-research/releases/download/ams518-reviewed-2026-12-07/AMS518_Research_Code.zip). It includes the notebook, tests and derived tables used to reproduce the reported comparisons.

The [joint technical paper](papers/final/joint-technical-paper.pdf), [joint course report LaTeX](papers/final/AMS518_AMS520_Report_LaTeX.zip), [earlier 23-slide talk notes](presentation/final/TALK_GUIDE.md), [submission map and findings](FINAL_SUBMISSION.md), [core research source](research/liquidity_aware_hedging/orderbook) and [later computational drivers](original_experiments/README-later-experiments.md) provide supporting material.

The earlier [joint report](papers/joint-research-report.pdf), [joint presentation](presentation/joint-presentation.pptx), [October literature proposal](papers/literature-focused-proposal.pdf) and [original proposal](papers/original-lob-proposal.pdf) document the project’s development.

## Findings

- Slope reduces date-balanced held-out same-book cost RMSE by 8.30% for state power and 13.98% for monotone marginal across size fractions. Its value is greater for larger sweeps that walk through more prices.
- Fastest feasible leads both completion and 95% CVaR in all 12 primary child-cap and deadline cells. A fixed cap frequently keeps even a large parent’s individual buys at the touch.
- On the November 18 holdout both policies complete 29 of 39. The prespecified steep-book rule improves mean marked shortfall by 0.067 bp on 38 common marks, with equal full-cohort CVaR. On eight activations it improves mean by 0.320 bp while CVaR rises from 0.953 to 5.622 bp. Each activated tail rests on one case.

- In the $1M dynamic pressure stress at 30 minutes, all seven alternatives first have lower CVaR at the tested 0.12 bp per 1% of top-three ask depth with a 30-second half-life. None matches fastest feasible on completion across the tested grid. Page 12 and slide 22 show the crossover and completion counts.

## Phase III clean run

Use Python 3.12. These commands run the same checks as GitHub Actions without
brokerage access or credentials.

```sh
git clone https://github.com/michaeletro/ams520-spy-bats-research.git
cd ams520-spy-bats-research
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-summary.txt
python -m unittest discover -s tests -p 'test_ams520_*.py' -v
jupyter nbconvert --to notebook --execute notebooks/AMS520_SPY_BATS.ipynb \
  --ExecutePreprocessor.timeout=120 --output-dir=/tmp/ams520-notebook
```

For Windows activation and the exact scope of the rerun, see
[SUBMISSION_REPRODUCTION.md](SUBMISSION_REPRODUCTION.md). These checks reproduce
the notebook analysis from the included aggregate inputs. Refitting the original
models and rebuilding fills require the separately authorized inputs described
below.

## Reproduction and data access

Use Python 3.12. Install [requirements-summary.txt](requirements-summary.txt) and run the aggregate unit tests and Jupyter notebook in the [reproduction instructions](SUBMISSION_REPRODUCTION.md). The GitHub Actions workflow runs the same report-level checks. The included derived tables reproduce the notebook charts, including the held-out cost forecast and the dynamic replay on page 12 of the joint report.

The underlying quotes, fitted model objects, and per-start and per-fill tapes need authorized access. The computational source supports reading the cost target, model fit, simulator and risk code without those files. A historical fill in this study is a simulation against displayed quotes. The study does not estimate the causal effect of its purchases on market prices. The dynamic pressure comparison uses assumed pressure and decay. Historical quote sizes and verified deadline marks remain the reference.

The MIT license applies to the research software. Reports, presentations and derived exhibits are provided as course materials.
