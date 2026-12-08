# Dynamic price-pressure replay

The public notebook checks and plots the aggregate panel using submission_data/final_20261207/dynamic_pressure.csv. It needs no source quotes or fitted models.

The archived replay driver runs offline alongside the original authorized study folders. Keep this directory as a sibling of dollar-models-20261205, dollar-impact-20261205 and the original minute study. Use the previously tested research environment and the source cohort, fit releases and terminal marks required by the frozen dollar replay. The main timing and book gates are reused through replay_engine.py. See PROTOCOL.md for the assumed shock, decay and cash rules.

The exact primary run used:

    python -B replay.py --workers 21 --wide-audit --coefficients 0 .05 .10 .12 .15 .20 .30 .50 1 --output full-30
    python -B analyze.py --input full-30 --output primary-aggregate

The replay driver produces private start-level records. Keep those records and any licensed quotes, execution data, model artifacts, and source archives off the submission repository. The published code and aggregate-only notebook are separate from the private archival replay.

The aggregate panel uses a 30-minute cutoff and 30-second half-life. It compares seven alternatives with fastest on 53 completion starts and 39 matched marks. The inherited state affects affordability and the learned planner's requests. The reference quotes and terminal marks stay historical.
