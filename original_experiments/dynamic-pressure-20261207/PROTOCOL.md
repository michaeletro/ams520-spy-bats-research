# Dynamic price pressure in the SPY/BATS replay

The primary replay uses the original 53 starts across eight dates, a $1M parent purchase, and a 30-minute cutoff. Completion uses all 53 starts. Shortfall, VaR, and CVaR use 39 verified deadline marks across six equally weighted dates. Executed-cost comparisons use only buys both policies complete at the specified coefficient.

Each fill pays its recorded price plus the percentage premium from all previous fills of the same parent. If a child fills q units and the best three recorded asks display D units, pressure increases by lambda times 100 q/D basis points after the fill. Pressure halves every tau seconds. The coefficient lambda is a scenario input in basis points per 1% of top-three ask depth. No positive fill means no new pressure.

The original native one-second edge, quote validity, clock, session boundaries, 25-unit and 5% depth caps, and observed-price depletion ledger determine fill eligibility and available quantity. The original 1% cash buffer applies to prices including pressure. A binding affordability quotient under positive pressure floors to a fixed decimal grid within the original numerical guard. The recorded midpoint values the residual at the verified deadline.

Fastest feasible and time pacing retain their original request rules. The six learned variants retain the archived forecasts and chronological release gate. Their short-horizon planner uses inherited pressure and tests feasible transfers between slots to account for pressure from its planned earlier buys. It uses the current top-three depth to estimate future shock sizes. Local search can miss a cheaper schedule. The external midpoint forecast remains zero.

The study changes the price paid for recorded liquidity. The recorded book and exogenous price path supply the quote sizes, eligibility and residual marks. It excludes changes in market behavior from the assumed pressure. Its focus on resilience follows Obizhaeva and Wang (2013), https://doi.org/10.1016/j.finmar.2012.09.001. The archive does not identify the scenario coefficient or the half-life.

Use replay.py in the existing project environment and run analyze.py on the sealed replay outputs. The aggregate tables and charts omit private case identifiers and individual quote or fill records. A crossing is bounded by the adjacent tested coefficients. Adaptive decisions may change discontinuously between grid points.
