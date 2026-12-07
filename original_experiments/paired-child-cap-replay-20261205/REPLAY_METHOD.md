# Reproduce the absolute child-cap stress

The simulation compares caps of 25, 50 and 100 feed-reported units on the original 53 Q200 starts. The analysis uses 5-, 10-, 15- and 30-minute deadlines, both research information tracks, both continuity settings, the six fitted policies, current-book persistence, fastest feasible and equal-time pacing. Model predictions and their release histories come from the original frozen forecast cache.

The only intervention is the absolute child cap in the immutable acquisition configuration. The unchanged minute replay reads that field at both decision and fill. The child still cannot exceed 5% of displayed ask depth at either decision or fill, remaining inventory, available quote liquidity, the outstanding request or available cash. The code keeps the frozen one-second next-quote timing, costs, planner, quote-quality gates and stored depth/depletion checks. Fee, inventory-risk and directional move settings are zero.

## Run with authorized inputs

Use the original Python environment and frozen study archives on WSL. Place this runner alongside the original study folder structure. Use a new output directory for an independent run.

~~~sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python run_cap_replay.py --workers 16 --output ./replay
~~~

All full runs evaluate 2,544 start/deadline/setting/cap combinations and 22,896 policy outcomes. Replay finishes one gzip batch per combination and can restart from previously committed batches. The runner verifies frozen source digests, cap-25 outcome parity fields, cap-50/100 start and mark parity, zero forecasts and native quote eligibility. Verification uses exact decimal-valued quantities for threshold comparisons.

## Private evidence format

Each `batches/<cap>/<seconds>/<continuity>/<track>/<case>.json.gz` stores `meta`, `outcomes` and `fills`. Unavailable valuations appear as JSON null. `outcomes` includes completion, marked and executed shortfall, walking and timing components, inventory waiting, child-count and cap-activation diagnostics. `fills` contains positive fills and private IDs, clock information, exact request and fill units, observed decision and fill depth, quote levels consumed and component costs. `child_walking_bps` divides walking dollars by arrival midpoint times that fill's quantity. Parent-level `walking_bps` divides total walking dollars by arrival midpoint times 200.

The batch files are private study evidence and do not belong in a public report archive. Use the permitted aggregates for sharing.
