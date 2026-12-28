# F00127 · Can a rolling loss check detect a gradual change?

**Plan · 28 December 2026** · [Report](../00127-gradual-style/README.md)

The first [F125](00113-rolling-loss.md) runs crossed within
17–23 passages on all six abrupt mixtures, including two
misses at block boundaries in [F123](00111-notice-style.md).
Verification and reproduction are pending. A rising share of
one style might change loss slowly enough that it also raises
the learner's reference. Can the same rule detect the change,
and if late, can the resulting pair still specialize?

## Change only the interleaving

Keep F125 **Fresh** as the abrupt reference. Keep the same
4,068 ordinary warmup stories and 4,124 return stories, the
same 506 open test passages of each style, and the same 6,144
stories and 2,048 Shakespeare passages during the mix. In
**Gradual**, move whole rows while preserving their order
within each source. Use eight blocks of 1,024 with 32, 96,
160, 224, 288, 352, 416 and 480 Shakespeare passages. Draw
one permutation per block from NumPy default_rng(1272701) in
sequence. Use the first listed count of positions in each.
In **Control**, apply the identical reordering to F125's
plain Control, so each Shakespeare passage becomes its own
paired story. This is a rising staircase with random locations
inside each block. It also changes the spacing of stories.
No new texts, schedules selected by outcomes or closed exam.

Use both inherited F111 Most states from F125 Fresh at
opening, SG and GS, seed 2701. Compare **Single**, **Permanent**
and **Rolling** on Gradual. Run the single-learner F125 monitor
on Control, recording both threshold schedules without acting.
Use the corresponding archived F125 Fresh and Control results
for comparison. Both histories use the same reorder. These
are paired diagnostics on familiar sources.

Preserve F125 practice. One update per passage, forecasts
first, effective rate 0.0001, clipping at one, inherited
moments and clocks. Each reader sees all true prefixes. When
two readers are eligible, mix them with equal initial shares
on the last 96 targets and adjust after each character.
Update the lower total loss over all 128 targets, first on
ties. No source labels, timing clues, replay or test feedback.

Rolling starts with one learner. After every passage from
288 compare the last 32 suffix losses in bits per character
against the preceding 256. Promote at the first strict excess
over the reference mean plus 5 times its sample deviation
times sqrt(1/32 + 1/256). On the next passage add the snapshot
from 64 × floor((decision − 1)/64), including optimizer state.
No more checking after promotion. Permanent has two eligible
from opening. Single always has one. Count choices, switches,
live targets, tests, snapshots, threshold checks and storage.

## Decide before running

Score both histories separately. Require Rolling to pass the
F125 criteria on both Gradual streams for a timing success.
No alarm in the corresponding Control, no alarm before a
changed example and promotion within 128 passages of the
planned start of mixing, measured from 4,068. Treat early
false alarms, a miss, late detection and poor specialization
as distinct. Keep this passage deadline even though many
fewer new-style examples may arrive. Also report the first
Shakespeare position and how many actually arrived in 128
passages, before promotion and before the promoted snapshot.

Probe at opening, 4,068, 4,324, 6,116, 12,260 and 16,384.
Apply the quality criteria even for a late split.

- Improve Shakespeare loss by at least 0.03 from before
  mixing through 12,260. Lose at most 0.03 during return.
  At both endpoints keep stories within +0.03 of pre-mix.
- Finish at least 0.03 better on Shakespeare than Single
  and within +0.03 on final stories. Match Permanent within
  +0.03 on both final tests.
- Match both controls within +0.03 on the live mix, each
  source within it and the return. All margins are in bits
  per character. Credit savings only on a full pass and
  fewer live target forecasts than Permanent.

Describe each 1,024-passage block, first and last 256
Shakespeare readings, and the largest excess over threshold
during the first 128 mixed passages on the Single trajectory.
Single supplies an uninterrupted diagnostic path after a
split. Report the controls and actual eventual outcomes
regardless of timing. No threshold changes or new arms.

Use CPU only. Stop for unverified inputs, changed starts,
broken matching, differing forecasts on identical histories,
bad assignments, clocks, costs, nonfinite observations or
an irreproducible result. Independently reconstruct the
schedule, signals, predictions on sampled rows, decisions
and scores. Repeat from the F125 reproduction.
