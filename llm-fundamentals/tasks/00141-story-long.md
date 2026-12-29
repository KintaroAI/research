# F153 · Does the speed crossover survive real training?

**Amendment · 29 December 2026, 07:26 UTC, before setup or training.**
Original registration `a8b5077d`. F149 Dense collapsed by 70k. Use the
[F154 schedule](00142-story-small-rate.md) with peak 0.00012 for all
F153 updates. This supersedes references to the F149 learning rate
below. Retain F149 data, held splits and initial weights. Retain
the F148 check as a control on prior evidence only. Recheck every
new rate independently. All outcomes and success criteria unchanged.

**29 December 2026.** In disposable [F144](../00144-graph/README.md)
updates, Cross beat full attention at 8,192 bytes on the 4090.
[F146](../00146-story-depth/README.md) found that early TinyStories
progress did not persist. [F148](../00148-rate-check/README.md)
qualified a lower schedule. [F149](../00149-story-rate/README.md)
tests it at 2,048 bytes. Test the longer shape from scratch on the
other GPU. Is the faster training still useful?

## Primary decision

Run paired Dense and Cross fits on the 3090 with **two 8,192-byte
sequences per update**. Use identical training and held bytes to
F149. Context length changes how we group and shuffle them. Keep
the same 16,384 target bytes per update, 100,000 updates, learned
shapes, initial weights with seeds 1461 and 1462, graph replay and
common lower learning rate. Train Dense then Cross on the first
seed, reverse for the second. Each pair must use the same GPU.
Compare throughput only within these pairs. The change in GPU
prevents a clean speed comparison with F149.

Require both readers to stay healthy under F149's criteria. A
validation regression of 0.50 bits/byte or more after reaching
1.5 counts as collapse. Both validation and report must finish
at or below 1.5. For **a useful speed advantage**, require on
both starts at least 1.25 times as many targets per second over
the full fit and at most 0.05 additional bits per byte on held
text at equal data and equal time. Also report the gap and time
ratio separately regardless of the decision. This tests the joint
design, which changes both parameter count and attention.

Count synchronized training time, including data gathers and updates,
excluding evaluation, graph setup, disk I/O, recovery and idle time,
as in F146. Use the latest mutually valid 60-second crossing up to
360 seconds before annealing. A 100-step timing interval on the
3090 may exceed two seconds, so require overshoot at most **4 s**
and report actual times. Also report the latest crossing valid under
the original two-second rule. If no crossing qualifies, do not
claim a matched-clock result. Score all final and matched snapshots
on the same 8,388,608 targets. Use exactly the original 128 blocks
of 65,536 contiguous targets and 2,000 paired resamples (seed 146).
Report edges, byte accuracy, parameters, peak allocated MiB, step
and time at first validation loss at or below 1.5, and the effect
of erasing Cross summaries at the end. Generate the same eight
unfiltered samples per start per reader as F146 with the native
8,192-byte context capacity, checked against padded parallel logits.

## Setup and controls

Use the [F146 open corpus](../dev/story_corpus.py) without touching
closed tasks. Require the same source, split and model hashes,
20k low-rate controls on the 3090 from F148 and the F149 schedule.
Shuffle 200,000 full training rows with a separate generator seeded
by the training start. Each target location occurs exactly once.
Adjacent rows share one input byte. Recheck overlap, shifts, counts
and order at the longer shape. Check oracle, damaged target, bigram
and uniform readout on every held byte. Require unchanged prefixes
when changing bytes at 127, 128, 1025, 4096 and 8191. Verify both
graphs against eager updates on real inputs, actual optimizer
counters, copied data and rates and less than 2% discrepancy relative
to parameter displacement after eight updates. Check native
8,192-byte attention against explicit FP64 softmax on selected
queries at early and late positions, including all empty slots.
Verify saved checkpoints independently, including logits or scores
against the reference at native capacity, paired statistics,
data membership, full timing traces and final identities.

Stop before learning if the setup fails. Stop immediately for
nonfinite values or 10k validation loss worse than the bigram.
Stop after an unstable first pair. Use the validation schedule in
[F146](00134-story-depth.md). Run a second pair only if the first
pair's total observed cost plus 10% fits before 11:38 UTC, allowing
time to audit and archive. If only one start fits, treat the result
as preliminary even if it passes. Finish by 12:01 UTC.

## Limits

Disjoint TinyStories are concatenated with two line feeds. Longer
contexts usually span unrelated stories. A win demonstrates efficient
training on that input shape. Establishing useful memory across an
8,192-byte dependency needs a different task. F152 tests names inside
individual stories on the shorter models. No inference speed claim.
