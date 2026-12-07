# Frozen model and arrival slope adapter

The two source models are the final release of each track from the sealed Q200
fit archive. The strict release is dated October 27 and the discrete snapshot
release November 9. They each return six ten-second walking-cost surfaces on
the original 21-node grid using released transforms. The SHA-256 pins cover the
model manifest, trusted model bytes and original feature source and loader.
Run in the original research environment.

The destination forecasts still use the whole current feature-history and
archived release-time gates. An unavailable history remains unavailable and
can trigger only the replay's original fallback. Under discrete history
conditioning, the original permitted generation changes do not certify a
future fill edge. No model or threshold is refitted.

For an arrival, recompute the ask slope from the current 10 distinct positive
ask levels. Recompute midpoint from both best prices, divide cumulative ask
size by total selected ask size, and regress outward distance in bp against
that fraction with equal level weights. The fitted OLS slope divided by total
displayed ask units and multiplied by 1,000 must agree with the original
saved feature. Use original precision for the strictly greater than test.
This arrival classification uses the original current book qualification
and no history or future observations. It is independent of the queue of
qualified windows and the model provider's own separate tercile metadata.

The threshold is the cited November 9 static fold's upper tercile of
0.7291981230289103 bp per 1,000 reported ask units. That value uses 63,862
qualified earlier feature rows from October 7, 9, 12, 16, 20 and 23.
It cannot be recalibrated on the new holdout. The immutable matrix loader
excludes the November 9-and-earlier research sample and the already studied
November 17 date for fresh results.

Use in the separate replay runner:

~~~python
from frozen_q200_holdout import load_holdout, ask_is_steep

source, prepared_tracks, provider, summary = load_holdout(
    matrix_dir, expected_manifest_sha256=pre_pinned_sha256,
)
~~~

The command `python frozen_q200_holdout.py` inventories the two fits and cut
without opening later source data. Add `--matrix FOLDER --manifest-sha256 HASH`
to prepare a separately qualified export and verify both model and features.
The regression test uses November 17 only as an existing reusable adapter
fixture. It scores no outcomes and supplies no holdout performance evidence.

