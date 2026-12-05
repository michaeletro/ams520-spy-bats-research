# Build the final paper

From this directory, run the following command twice. The checked build uses TeX Live with Latin Modern, AMS math, booktabs, tabularx, graphicx, microtype, caption, xcolor, hyperref, fancyhdr, and attachfile2.

    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape AMS_520_518_SPY_BATS_Joint_Report_v9.tex

The report compiles offline with the supplied figures and table includes. [Final PDF](../joint-research-report.pdf)

The talk guide, matched exhibits, and date-omission figure can be regenerated from the saved inputs. The matched-exhibit script accepts optional --cohort and --cases paths to recompute the leave-one-date-out statistic from authorized private cases. Omit both to use the supplied date-omission table. The Q200 risk, pacing path and paired-risk figure scripts need separate archived inference or fill inputs. Pass --source to the Q200 risk builder and the requested input filename to the other scripts. See [original replay and input notes](../../README-original.md).

From the repository root, run `python src/ams520_visuals.py` to regenerate the four visual-guide figures under `papers/latex/figures/`. The script uses the published aggregate tables and an illustrative ask ladder. It does not refit the models or rerun the replay.

From the repository root, run `python src/ams520_execution_diagnostics.py` and `python src/ams520_execution_sensitivities.py` to rebuild the two execution robustness figures from the report-level data. See the [archived-input instructions](../../original_experiments/README-sensitivities.md) for the sensitivity tables' provenance.
