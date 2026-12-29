# F147 · Can pooled attention recover a single distinct digit?

**29 December 2026** · [Report](../00147-typed-cue/README.md) · [Admission rules](00135-typed-cue.json)

[F145](../00145-rare-cue/README.md) stopped before testing pooled
attention. Its full reader could find digits but chose the first only
582 times in 1,344 conflicts. Remove the need to decide their order.
Test one numeric digit surrounded by uppercase letters, then mark
the competing symbol with a different alphabet. Qualify each level
independently so failure at one leaves the other evidence interpretable.

## Fixed comparison

Use [F143](../00143-crossed/README.md)'s four-layer tied byte models.
Work at a fixed 2,048 bytes with sixteen 128-byte blocks. Score the
eight logits 48–55 at a final question mark. Use a random uppercase
filler elsewhere. The answer digit 0–7 occurs as a contiguous run in
block 1, 5 or 9 with equal frequency. Draw offsets uniformly among
all placements fitting within a block.

Train separately on four tasks with matching fillers and answer
orders across tasks and arms. Use 128 copies as a positive reference,
16 as an intermediate level and **one clean digit** as the primary
test. In the **typed** task, start with the clean singleton and
replace one random byte of the next block with an independent letter
a–h. The letter shares the target's pooled range at the final query.
Only for scoring, call a–h decoy indices 0–7 and count predictions
that match the wrong index. There is no obligation for a model
to know this correspondence. No test of same-alphabet order.

Use exactly 480 updates in each fit as in the first F145 pilot. For
each update, generate all eight answers in shuffled order with
identical non-answer bytes. Apply cross-entropy after the forward
pass, with fused AdamW at 0.001, betas 0.9 and 0.95, weight decay 0.05
and gradient clipping at 1. Use BF16 Flash SDPA and FP32 parameters
on the RTX 3090. No held labels, metadata or past examples in the
input. Measure initialization and the fixed endpoint. Record training
loss every 40 updates. Save each final checkpoint and all held choices.

Use fresh training starts 1471 and 1472 with NumPy stream seeds
145000 plus initialization seed, following F145. Use the same held
probe 147999 for both. At each distance take 64 fresh fillers, each
with eight alternatives (512 answers). Balance each typed letter over
eight sets per distance. Report all answers and the 448 conflicting
indices. Compare paired sets. Shared fillers limit independence.
Keep the closed exam sealed.

## Four readers

Dense has full projections and full causal attention. Exact uses
the same grouped channels as Cross but full causal attention. Cross
has four remote means per head alongside the previous block and the
visible current block. Local replaces the means with zeros. Start
Exact, Local and Cross at identical weights within each seed. Also
erase trained Cross's remote slots at test time. Require identical
local and erased logits within each set of eight, hence 64/512
correct overall at each distance. Count projection and attention
work, summary construction and parameters. Record synchronized
training time excluding probes. A single timing cannot establish
a speed advantage.

## Qualification and stopping

Require the input oracle through the eight-logit readout to recover
every answer, a rotated digit to give zero, the suffix to give 12.5%
and a copied conflicting index to give zero. Check disjoint suffixes
between training, pilot and main probes. Verify the typed task changes
only the designated byte from the clean probe and never repeats the
cue elsewhere. Check causality with GPU suffix edits, local erasure,
matching packed starts and F143's numerical references. Any broken
fixture, shortcut or scoring check halts all work until repaired
and rechecked.

Before admission, fit one separate Dense pilot per difficulty,
initialization 1470 and probe 147900. A task qualifies only with at
least 90% at every distance (461/512), including the conflicting
subset (404/448) for the typed task. This is F145's floor. Record
raw counts for every level. Check each eligibility decision against
the floor using a second scorer before admission. Require at least
one qualifying task and zero incorrect decisions. A failed pilot
excludes that level entirely.

Only on qualifying levels, repeat the Dense control at both main
starts. Stop that level on the first Dense miss. Train Exact,
Local and Cross on levels passing both starts. Reverse the last
three readers' order on the second start. No extra fits or changes
to the floor. Stop on nonfinite updates or budget exhaustion.
Limit the campaign to this comparison and 59 minutes from lab start.

## Decision

Cross passes a level only at 90% or above in every required cell
of both starts, with Local and erased Cross at chance overall.
Require all four levels for full success. Credit a material cost
of restricted attention at a given block and difficulty only if
Exact reaches 90%, Cross misses 90% and Exact leads by at least
ten percentage points on **each** start. For loss from thinning
also require Cross to pass the 128-copy reference at that block.
For a loss from the distractor require a clean singleton pass there.
Treat smaller or inconsistent deficits as inconclusive for that
diagnosis. Verify final and initial scores from separately rebuilt
data and checkpoint predictions. A clean pass supports isolated
access on this alphabet and budget. It cannot establish that order
information survives in summaries or that prose uses such a path.
