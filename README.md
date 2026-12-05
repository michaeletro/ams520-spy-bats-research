# Learning to Pace a SPY Purchase

[![Reproduce submission notebook](https://github.com/michaeletro/ams520-spy-bats-research/actions/workflows/reproduce-notebook.yml/badge.svg)](https://github.com/michaeletro/ams520-spy-bats-research/actions/workflows/reproduce-notebook.yml)

Michael Perez · AMS 520 Machine Learning in Quantitative Finance and AMS 518 Advanced Stochastic Models, Risk Assessment, and Portfolio Optimization · Fall 2026

The study asks whether bid and ask slopes improve estimates of displayed purchase cost and whether better estimates improve the pace of a fixed SPY buy. It uses historical SPY/BATS displayed quotes. The execution replay keeps the directional price forecast at zero and measures completion alongside marked cost and 95% CVaR. The price-pressure analysis varies assumed pressure and decay with the simulated fills held fixed.

## Start here

- [Interactive notebook](notebooks/AMS520_SPY_BATS.ipynb) and [instructions to reproduce its results](SUBMISSION_REPRODUCTION.md).
- [Final joint research paper](papers/joint-research-report.pdf), [literature-focused October proposal](papers/literature-focused-proposal.pdf), and [original proposal](papers/original-lob-proposal.pdf).
- [15-minute presentation](presentation/joint-presentation.pptx) with speaker notes. The [talk guide](papers/joint-research-report.pdf#page=26) follows the same slide order and timing.
- [Final paper LaTeX source and build instructions](papers/latex/README.md).
- [Model fitting and original research replay](README-original.md).
- [Earlier Word speaking script](presentation/speaking-script.docx).

## Reproduce the results

The notebook validates and replots published aggregate results, including the matched dollar targets, the $750K date-omission check and the assumed price-pressure break-even. Run it from a fresh clone with the included inputs.

The repository also includes the model, replay and inference code. Refitting and replaying fills from quotes require authorized access to the original venue-derived inputs and frozen study checkpoints. The replay instructions describe those inputs and their relationship to the paper. The notebook runs offline without brokerage credentials.

The October proposal develops a volatility-forecasting design. The final project applies its book-shape question to displayed sweep costs, near-term walking-cost estimates, and execution risk.

## Data access

The repository contains authored documents, code, and aggregate analytical tables. Raw quote archives, individual fill tapes, case-level replay data, fitted model files, and brokerage credentials are stored separately. The authored documents include selected illustrations of the observed book. The price-pressure scenarios measure policy sensitivity to assumptions about market response.

The MIT notice applies to the research software. The PDFs, slides and market-derived exhibits are provided as course materials.
