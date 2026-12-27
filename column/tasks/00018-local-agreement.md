# 00018 · Can agreement on repeated patches reveal the right cells sooner?

**Date** 2026-12-27

[Column 26](../00026-short-duels/README.md) started predicting through the
right cue within 64 scenes in both clean visible shortcut tests. Its spatial
pairs took 76 and 106 scenes to settle. At the shift on seed 0, cells 1+2
had 13 consistent observations. The selected 2+3 had 13 too, with conflicting
answers on patch 11. On seed 1 the true pair had only seven observations
and patch 10 was missing. The leading 5+6 pair had two conflicting patches.
Test whether local agreement can help select a useful pair before retirement
eliminates its competitors.

## One change in spatial priority

Compare the [Column 26 Duel learner](../dev/short_duels.py) with **Agreement**.
Both use the same four zero and one count pairs per spatial receiver.
For a deterministic rule f and patch z, let n(z) be its total local
observations and k(z, f) the number reporting the answer f(z).
Agreement ranks each surviving pair by

    max over f of (1/4) × sum over z of (1 + k(z, f)) / (2 + n(z))

Use only the ten Boolean rules depending on both inputs, the same ones
already considered for retirement. Use exact rational comparisons. Resolve
score ties by the original priority of more filled entries, then more
observations, then reverse lexicographic order. The score comes **before**
completeness. A missing patch contributes 1/2, one agreeing observation
2/3, four agreeing observations 5/6, and evenly divided evidence 1/2.
Add-one smoothing is a fixed choice. The equal weighting uses our knowledge
that the puzzle's visible bits are independent and fair. The actual visits
to each receiver can still be uneven.

This score only chooses the leading spatial pair. Keep the actual per-patch
majority predictions, directional fallback and completion criteria unchanged.
Never fill in an unobserved answer using the maximizing function. The
retirement test remains at `3 + floor(n / 32)` minimum contradictions for
n total observations, with the tolerance chosen knowing the earlier 1% noise
rate. Both methods retain the incumbent among top-ranked cues until a tied
challenger wins two disagreements within 64 scenes. Keep the same timing,
rank conditions, expiration, and reverse lexical fallback as Column 26.

As before, consult the incumbent and at most one rotating challenger. Each
observed direction can query its leading pair and up to three least observed
alternatives. Do not fill unused capacity elsewhere. At most eight two-bit
messages per scene and one external correctness bit after the deployed guess.
No replay or reserved validation scenes. The new score costs extra local
computation, up to ten four-term means per pair scored, and no additional
external observations. Count score computations separately from communication.
Changing the leader may change subsequent training and cue switches.

## Paired streams and measures

Use the exact Column 26 scenes and corruptions with seeds 0 and 1. On
each of 1,792 scenes the learner sees the six markers once in order with
variable gaps and six fair bits. When A precedes B, the target is AND of
cells 1 and 2. Otherwise it is NAND of 3 and 4. Repeat with cell 2 replaced
in the target by an independent hidden bit. Score true mistakes before
learning. Give both methods either clean feedback or the same 18 bad bits
selected by `Random(25000 + seed).sample(range(1, 1793), 18)`. Reproduce
the archived Column 26 Duel decisions and traces for every admitted prior case.

Audit after 128, 512, 1,280, 1,288, 1,312, 1,408 and 1,792 completed updates
without changing training. Exhaust the same 720 marker orders with longer
gaps crossed with all 64 visible rows and both hidden values when applicable.
Track the cue and A/B parents after 1,280 updates, the first prediction
through A/B after that point, and the first update after which the correct
cue and complete visible tables stay selected, with any hidden direction
empty. For the visible version include the four patch counts of the true
and leading A-first pairs at 1,280 and immediately before that first A/B
prediction. Report wrong or incomplete spatial selections, time to eliminate
other cues, promotions, total and final 512 true errors, and message costs.
Consider cases where a lucky incomplete pair may persist.

## Decision and early stopping

Require Agreement to finish **every admitted case** with A/B the only cue
with any viable direction, one complete correct pair and no alternatives
in every visible direction, and 100% on each such test. If A-first has
a hidden input, require no surviving pair there and 75% accuracy for that
direction. Require the same communication limits and at most 53 additional
true mistakes per run over all 1,792 scenes compared with Duel.

1. **Original.** E/F agrees with A/B with probability 7/8 through scene
   1,280. All orders are then uniform. Require all eight comparisons to pass.
2. **Perfect shortcut.** Only after passing the first gate, repeat with
   E/F agreeing perfectly with A/B through 1,280 and the same uniform final
   512. Require all eight final checks and error limits. Require stable
   correct selection within 64 updates after the shift with clean feedback
   and 128 with 18 flips. Require strictly fewer mean true errors over the
   last 512 scenes than Duel, separately at each dose with all four cases
   equally weighted. In the two clean visible cases require strictly earlier
   recovery on each matched E/F start.
3. **Confirmation.** Only after passing both gates, repeat both methods on
   both streams with 36 corruptions. Keep the first 18 and add another 18
   from `Random(26000 + seed).sample(sorted(set(range(1, 1793)) - original), 18)`.
   Require all eight final checks and error limits and stable selection by
   128 updates after the perfect shortcut ends. Report this separately.

Measure stability delays relative to 1,280 with a minimum of zero.
Non-recovery misses the deadline. Deadlines apply to all shortcut cases.
Claim faster recovery only where both started the shift on E/F and Agreement
actually stabilized sooner. Report other starts separately. Stop before
any stage whose prerequisites failed. Keep failures, with no threshold
changes, tuning or extra seeds. Use CPU only. Independently verify the
scores, active decisions and gates, repeat for reproducibility and provide
a self-contained interactive page.
