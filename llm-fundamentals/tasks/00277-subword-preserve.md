# F289 · Can the writer keep learning to search without losing its reader?

[F284](../00284-subword-adapt/README.md)'s first 256 Next updates
dropped validation recovery on its own newly written roots from
98.4% to 7.8%. Test a single remedy on the Synopsis arm. Keep
reconstructing text while learning to search. Then vary whether
the reconstruction examples include the original writer's packets.

## Comparison

Start fresh from [F263 Mean](../00263-subword-recursion/README.md)
and use F284's Synopsis projection initialization, original inputs,
32-row writer microbatches, all 256-way negatives, optimizer settings,
gradient clips, learning rates, update order and 8,192 steps on the
4090. Keep positions and child prompts fixed as before. Three policies
receive the same contrastive loss. Use the archived F284 Synopsis
as the reference without an auxiliary loss.

1. **Current**. Add four times the mean per-ID cross-entropy in
   nats of the live reader on live roots. Descend all the way to
   text from the rounded FP16 packet. Never reinsert children.
2. **Both**. Split that weight equally between reading a live root
   and a root produced by a frozen copy of F263 on the *same* text.
   All gradient through an old packet stops at the reader input.
   The frozen writer adds training cost and is discarded for
   deployment.

In epoch j from 0 to 7 use rows 32j through 32j+31 of each batch
for reconstruction, once per source. Weight passage and synopsis
equally despite length. The projection sees only the contrastive
objective. Read both fields separately. Keep the same physical
32-row read batches for old and new. The active batch supplies
all auxiliary examples. No separate archive of old training examples
or evaluation passages enters the updates. The main fit still uses
eight epochs over a fixed training set. This does not simulate a
single-pass stream.

## Test and decision

Check at 0, 256, 1,024, 2,048, 4,096 and 8,192 steps on the F281
reserved views and F263 validation. Show current and old packet
recovery. Report the terminal weights only. Repeat F284's all-pairs
test of old and new writers and readers on 2,048 F263 report blocks.
Check donor replacements, per-position scores, full spans and eight-ID
leaves. Recompute the unchanged F278 pair and four-way searches on
128 hard and 512 random episodes in both directions. Include both
unprojected roots and keys, ties, marginal variance, most frequent
packet and actual success opening the selected text. Use F278's
5,000 paired resamples of whole episodes. No new data or tuning
from these open report comparisons. Keep the closed exam sealed.

**Both is primary**. Require at least 95% token recovery with the
terminal reader on both old and new roots and a 30-point lead over
donor for each. Require at least 60% hard rival search, above chance
in each direction, no collapsed field per F284 and a paired 95%
lower bound above −5 percentage points versus the unprotected
F284 Synopsis projection. Show paired differences against Current,
frozen F283 Synopsis, F284 Shift, trigrams, F276 hidden and the
initial raw roots too. The same gates on Current tell us if the
extra writer appears necessary on this screen. Only call an advantage
over a reference when its own paired lower bound is positive. A
working search key plus its root costs 2,048 bytes if both are cached.
Measure the utility of caching the detail root alone separately.

Bind all sources and match F284 baseline search, packet and reader
choices. Check the epoch partition, auxiliary values, the first
contrast and projection update against F284, equal old and live
logits before learning, isolated gradients, positive and zero updates
on disposable copies and frozen state. Save weights, choices, bytes,
all loss components, checks and trajectories. Require full readout
replay and independent CPU recount of both decisions, hard comparisons,
donors, old and new readback and schedules. Stop for a failed control,
nonfinite value, mismatch or command over 100 minutes.
