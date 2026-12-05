# Execution diagnostics and sensitivity

These aggregate exhibits were computed from the original sealed offline research archives. They do not contain private paths, per-case records, account identifiers, order-book states, or order tapes.

- `execution_tail_attribution_30m.csv` attributes each policy's own 95% CVaR to the components of losses on the policy's worst weighted 5%. Every policy has the same 39 possible marked starts on six dates. Each date receives equal weight. If cases have exactly the same total cost at the cutoff, the remaining tail weight is shared in proportion to their original date-balanced weights. The 53-start cohort is used for completion outcomes. Positive best-ask-only fills may have no walking cost; a single fill at a deeper level can incur walking cost even when it consumes only one price level. Fill counts are for the 39 marked starts. The tail attributions are descriptive, with few tail cases.
- `inventory_fee_replay_60s.csv` uses existing 60-second, 200-unit replay outcomes with the original per-second inventory penalty values of 0, 0.1 and 1 and hypothetical flat fees of 0 and 0.01 research-cash units per positive child fill. Every policy and scenario shares 682 starts and 590 common verified terminal marks on eight dates, within each feature track. The unfilled-inventory measure is the date-weighted mean of the integral of squared remaining fraction, in seconds. These are different deadlines and starts from the main minute-horizon study.
- `fixed_fill_fee_sensitivity_30m.csv` holds the 30-minute fills and completion outcomes fixed and adds a hypothetical fee times archived positive fills, normalized by arrival notional, to each original marked loss. Recomputing the upper-tail average can change which losses enter the tail. At the largest scenario, 1 research-cash unit per positive child, no archived fill path exceeds its original cash cap. This does not model how a broker would charge or how a policy would adapt to fees.

The Python extractor needs the separately controlled original long-deadline and minute-deadline study directories. It validates file sizes and SHA-256 hashes against the original sealed manifests. It reconciles fill counts, quantities, cash, original loss components, and CVaRs before writing the three exhibit tables. Consult market-data terms before using or sharing the source archives. The calculations use Python's standard library and run without broker or network access.

~~~sh
python original_experiments/reproduce_sensitivities.py \
  --second-study /path/to/authorized/long-deadline-study \
  --minute-study /path/to/authorized/minute-deadline-study \
  --output /path/to/new/aggregate-output
~~~
