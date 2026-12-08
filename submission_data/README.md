# Report-level data

These files contain aggregate research outputs from the frozen SPY/BATS study. **manifest.json** lists each CSV's provenance, SHA-256, and row count. No individual price, quote, callback, order, fill, program, session, broker or account records are included here.

| Files | Aggregation and interpretation |
|---|---|
| static_cost_rmse.csv | Matched held-out RMSE by model family and date, with equal-date pooled rows. |
| fixed_unit_completion.csv and fixed_unit_marked_risk.csv | Separate all-start completion and common-mark 200-unit summaries by policy and deadline. |
| fixed_unit_paired_cost.csv | Paired feature-contrast tests across the same completed starts. |
| fixed_unit_pacing_path.csv | Mean filled units over all 53 starts, sampled every 10 seconds. |
| matched_dollar_completion_risk.csv and matched_dollar_support.csv | Policy-level completion and 95% CVaR with cohort and date denominators. |
| matched_dollar_date_omission.csv and matched_dollar_alternative_mark.csv | Aggregate sensitivity for the $750K, 15-minute exception. |
| assumed_pressure_grid.csv and assumed_pressure_crossings.csv | The earlier $1M / 30-minute fixed-fill conditional scenario. Pressure is in bp per 1% of the selected displayed ask depth. The included grid compares two policies at top-three depth and a 30-second half-life. |
| quote_proxy_response.csv and quote_proxy_pacing_example.csv | Strict quote-removal regression summary and the matched-completed 1M / 30-minute aggregate proxy overlay. |
| inventory_fee_replay_60s.csv | Archived 200-unit controller reruns for three inventory penalties and two fees in each eligibility track. Completion uses 682 starts and tail risk uses 590 marks per track. |
| fixed_fill_fee_sensitivity_30m.csv | Five hypothetical per-fill charges applied to frozen 200-unit paths. Checks all 53 paths for cash eligibility and uses 39 common marks for CVaR. |
| execution_tail_attribution_30m.csv | Mean and additive contributions to each policy's own worst 5% marked-loss tail, with fill counts and tail support for the 39 common marks. |

Completing the replay obligation is different from having a qualified price to value the residual exposure. An unavailable value is blank. All marked-loss and pressure calculations are historical simulations. These files do not reproduce licensed venue data or provide a means to calibrate causal market impact.
