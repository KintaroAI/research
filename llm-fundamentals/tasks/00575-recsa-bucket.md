# F587 · Can a strict quarter-budget preserve prediction gains?

[F584](../00584-recsa-transfergate/README.md) tests a threshold
on the total number of calls for intact jobs. Replace this with a
hard limit on every prefix of the entire workload.

## Stream and policy

Use all 2,304 jobs from F584 in order. Each job has 512 predictions
and 16 potential calls, one before each group of 32. For period n
and offset j from zero to n−1 substitute Interrupted at jobs with
index i mod n equal to j. The others are Intact. Repeat with
Removed in place of Interrupted. Primary n=16. Also n=2 and n=1.
Start every offset at zero credit. The only state across jobs is
credit. The predictor and the F584 detector reset as before.

* Bucket earns ¼ call per Original permission including the current
  one. Cap credit at eight calls before deciding whether to spend.
  Issue a call exactly when Detect requests it and one whole credit
  remains available. Discard overflow. Never borrow from the future.
* Single uses the same rule with capacity one.
* Blind takes every fourth Original permission regardless of Detect.
* Detect replays the previous rule without a budget.

The policy receives only the current Original and Detect flags,
which depend on earlier local evidence. No job labels, phase,
upcoming outcomes or future permission counts. Count all steps,
even outside the first 128 returning IDs. Require the same schedule
on the paired Removed stream. Check every prefix including within
jobs. Check both ceilings and timing on synthetic bursts, denied
requests and future changes.

## Forecasts, controls and decisions

Bind the verified F584 inputs, reproduce the local gates from
visible costs, replay known Original and Detect forecasts, check
Never, and verify at least .005 positive net Original benefit.
Check how denied calls affect the nested mixture. Stop if controls
fail. For every returning job, replay the entire predictor under
each censored schedule, using the existing text votes and branch
prices. Score all first 128 returning subwords, including the
initial unannounced portion. Report Interrupted savings versus
Never, the same on Removed and their difference. No training, new
data, GPU or closed exam.

Require every prefix to spend at most a quarter of the Original
permissions available so far. Require Interrupted savings and net
savings of at least .005 bits per target and retaining at least
80% of Original net, with a positive Original reference. Require
positive paired lower limits on Interrupted gain, net and reference,
and a nonnegative lower limit on the 80% margin. Point misses
are negative. Interval-only misses are inconclusive. Show every
rule and period separately.

Each position returns exactly once across offsets at any period.
Use F584's circular block intervals across these positions,
5,000 draws of 36 blocks of 64, seed 5792. These estimates are
conditional on the realized schedules. The offsets and periods
reuse the same evidence. Do not infer wall time savings or the
performance of a live stream. Verify all arrays, permissions,
predictions, intervals and decisions with fresh replay and an
independent CPU audit.
