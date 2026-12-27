# F00035 · Save a memory without being told when to save it

**Complete · 2026-12-27** · [Plan](../tasks/00022-memory-alarm.md) · [Code](../dev/memory_alarm.py) · [Tests](../dev/test_memory_alarm.py) · [Makefile](Makefile)

**The alarms detected both Shakespeare switches within three updates and stayed quiet
through all three unchanged streams. Both missed the quality target.** The saved
Shakespeare model cost up to 0.0354 extra bits per byte (BPB) relative to saving
at the exact transition. Our limit was 0.03. Detection was timely, but the snapshot was
16 updates older than the exact one.

[Explore the first crossings](/home/user/data/research/llm-fundamentals/exp_00035/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00035/summary.json)

## Two versions of surprise

We reran the [same training](../00034-blocks/README.md). At each update one Transformer
forecasts 2,048 targets in a batch of 16 sequences. Before adjusting the weights, record
the average negative log probability of the observed bytes. The first alarm uses this
error directly. The second subtracts the entropy of the predicted distribution at each
position. An uncertain distribution raises the expected error, so an already uncertain
prediction has less influence on the second alarm.

Each detector compares its latest four readings against the preceding 128. It fires
only if the increase exceeds both 0.10 BPB and three reference standard deviations.
This is a fixed engineering threshold. The overlapping readings are dependent.
Neither detector receives a switch flag, a source identifier or validation targets.

Every 16 steps the learner stores a weight copy and discards the oldest of three.
When a detector fires, it preserves the newest of the two available weights that
predates the four observations. Only its first alarm counts. The live Transformer
continues to train as before. We combine the two models’ next-byte probabilities during
evaluation through the [F00025 rule](../00025-two-paths/README.md), keeping the
saved model frozen. Without an alarm the final model predicts alone. The measurements
log all scalar readings for inspection. The detectors only read their last 132 values.

## First crossing and cost

The first 2,048 updates precede the switch. Each continuation lasts 2,048 updates.
S is normalized Shakespeare, G and H are the GPT-4 and GPT-3.5 subsets of TinyStories.
The table counts updates from the new source starting at one. A dash means no alarm.
Costs are worst-case extra BPB over the known-boundary mixture on either source in
either 512-byte test order. Lower is better.

| Stream | Raw first | Adjusted first | Raw cost | Adjusted cost |
|---|---:|---:|---:|---:|
| S → G | 2 | 3 | 0.0354 | 0.0354 |
| G → S | 1 | 1 | −0.00002 | −0.00002 |
| G → H | — | — | 0.1177 | 0.1177 |
| H → G | 3 | — | 0.0127 | 0.0794 |
| S, G or H uninterrupted | — | — | — | — |

All alarms kept the copy from update 2,032. On S → G it raised the old source cost
by 0.0354 and 0.0335 BPB in the two starting orders. It still reduced overall BPB
from 2.5874 to 2.2285 and from 2.5917 to 2.2307 relative to the final network alone.
In the opposite direction the earlier copy was at least as good as the exact snapshot.
The adjusted alarm ignored both story-only transitions. Their old uninterrupted scores
improved in F00034, even though averaging two models could still help mixed forecasts.
The story-only cases were diagnostics outside the pass decision.

## What this establishes

A detector needs several thousand bytes here. Three updates mean 6,144 targets.
The detector saw homogeneous batches, abrupt changes and one seed. In particular the
switch happened at a multiple of the snapshot interval. No experiment yet shows similar
protection during gradual drift, frequent returns or smaller groups of observations.
A useful next comparison is to replace periodic copying with a slow average and
freeze that average at the alarm.

## Verification

Use the F00033 and F00034 archives plus the raw corpus files.
Run `make test run verify page OUT=/tmp/alarm35` here. Eighteen tests passed, including
clone timing at every checkpoint phase, first-trigger logic, expected surprise and a
paired optimizer step. The rerun matched the earlier weight digests for every common
checkpoint. The verifier regenerated the thresholds from recorded errors with independent
rolling windows, reloaded the models and repeated all mixed-stream comparisons.
