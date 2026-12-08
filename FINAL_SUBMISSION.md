# Final study and submission map

Michael Perez · AMS 520 and AMS 518 · Fall 2026

## Study sequence

| Analysis | What was compared | Main result |
| --- | --- | --- |
| Displayed sweep fit | Power and monotone marginal, with base controls and added bid and ask slopes, on identical held-out books | RMSE fell from 0.07442 to 0.06824 bp and from 0.06240 to 0.05367 bp, respectively. Benefits concentrate at sizes that move deeper into the book. |
| Near-term extra cost | Six learned variants and current-book persistence, horizons of 1, 2, 5 and 10 seconds | Walking was zero in the original 25-unit matched panel. At 100 units the learned models reduced walking MSE, including the base variants. Including future spread changed the benchmark result. |
| 200-unit pacing | 53 starts, original simulator and four deadlines | At 30 minutes, fastest completes 51/53 against 41/53 for the richer monotone variant. On 39 common marks, CVaR is 3.580 and 10.296 bp, respectively. |
| Dollar sizing | $500K, $750K and $1.25M, across 35 fixed marked starts | Fastest leads completion in all 12 cells and CVaR in 11. At $750K/15 min the best tail comparison comes with fewer completions and reverses under two individual date omissions. The $5M experiment has no marked losses and CVaR remains unavailable. |
| Cap stress and regimes | Same 200-unit target with 25-, 50- and 100-unit caps and 5% depth limit | Larger caps increase walking. Fastest leads the two primary decision metrics in every cell. In steep books at 100 units and ten minutes, slope can still improve the richer monotone comparison against its own base. |
| Fresh-date rule | November 18 only, one frozen rule versus fastest feasible on the same 39 starts | Both complete 29. On eight activations the rule reduces mean cost by 0.320 bp and increases CVaR by 4.669 bp. On its worst activation, slower fills cost 4.714 bp more than fastest at that same start. |
| Dynamic price-pressure stress | $1M, 30 minutes, 53 starts and 39 common marks. The assumed pressure from past fills affects later fill prices, affordability and learned requests. | At a 30-second half-life, all seven alternatives have lower CVaR at 0.12 bp per 1% of top-three depth after losing at 0.10. This is a crossover on the tested grid under assumed pressure and decay. Fastest completes 47 buys, versus 6 for time pacing and 9 for power with levels and changes. No slower policy ties fastest on completion anywhere on the grid. |

## Report and implementation pointers

- [Joint paper](papers/final/joint-technical-paper.pdf) pp. 3–13 gives the math and forecast figures. Pp. 14–17 connect the planner, fill rules and CVaR. Pp. 18–37 compare model forecasts and pacing by size, cap and regime. Pp. 38–39 show the November 18 holdout and matched worst-start decomposition.
- [Joint AMS 518 and AMS 520 course report](papers/final/AMS518_AMS520_Project_Report.pdf) pp. 4–6 cover the models and forecast tests, p. 7 derives the Bellman rule, p. 8 defines loss and waiting exposure, pp. 9–13 report the replay and holdout comparisons, and p. 14 maps the implementation.
- [Static model fit](research/liquidity_aware_hedging/orderbook/cost_curve_models.py#L284) and [forward fit](research/liquidity_aware_hedging/orderbook/daily_gap_models.py#L256) learn the two curve families. [Optimizer](research/liquidity_aware_hedging/orderbook/long_deadline_optimizer.py#L14) chooses the child for the replay. [Replay planner call](research/liquidity_aware_hedging/orderbook/minute_deadline_purchasing.py#L311) and [weighted CVaR](research/liquidity_aware_hedging/orderbook/purchasing_inference.py#L120) map the decision to measured risk.
- The [frozen holdout protocol](original_experiments/steep-book-holdout-20261205/PROTOCOL.md) and [versioned experiment drivers](original_experiments/README-later-experiments.md) show how the newer checks extend the same simulator and fills.

## Reproduction

The notebook is the AMS 520 interactive report. It runs from the bundled analysis tables. The full historical fits and fill replay have different dependencies, including authorized original datasets and archived model releases. See [SUBMISSION_REPRODUCTION.md](SUBMISSION_REPRODUCTION.md).
