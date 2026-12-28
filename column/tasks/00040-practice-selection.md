# 00040 · Can choosing where to ask save feedback?

**27 December 2026** · [C49](../00049-practice-selection/README.md) · [C48](../00048-cue-reliability/README.md)

C48 left two explanations tied on 205 observations when neutral
examples were absent. Can a learner with a choice of examples seek
the ones on which its explanations predict different outcomes? The
decision is whether to use that policy for a small feedback budget.

## Change the choice of example only

Reuse C47's two 429-item logs and C44's frozen Infer operations at
1,278 trials. Keep C48's six equally weighted explanations, uniform
rate priors and exact posterior updates. No new experience or tuning.
Each candidate exposes the 14 moves and the logged edit address. Apply
the edit under both readings before requesting feedback. If the two
resulting boards agree, skip it without consulting the match bit.
Only after selection reveal the observed order, exploratory choice
and match bit. Decode the oriented vote as in C48. Never consult
hidden history, cue reliability, true word, test labels, future bits
or prior fits to choose. This is offline selection from a known pool.

Compare two policies without replacement. **Random** takes the first
usable item in a random permutation. **Disagreement** chooses the item
with greatest posterior-weighted variance of the six explanations'
individual probabilities of reading 2 given XY. Use their predictive
means, excluding uncertainty within each explanation. Reversing XY
complements every prediction and preserves the variance. Break all
ties by the same permutation. The first query must match Random
because every prediction starts at one half. Rescore after each bit.
Charge Disagreement for screening the entire pool once and record
how many distinct signed count differences it scores at each step,
sharing computation for identical differences. Charge Random for the
prefix it screens to collect each budget. Record selected families.

Use 32 paired shuffles of the same two logs for sensitivity to query
order. Shuffle indices 0 through 428 with Python Random(49000+i),
i from 0 through 31. These are repeated measurements on fixed evidence.
They are not additional worlds or independent training streams.

## Measurement

At 8, 16, 32 and 64 useful bits freeze each learner and forecast before
the test edit. Score all 839 longer strings as in C48. Count the 9,404
equivalent edits separately as correct for both. Average expected
binary Brier over 12,685 conflicts, then average over shuffles per
stream. Report paired wins, ties and losses, informative and neutral
scores and confidence, posterior mass on the true word, and family
coverage. Include fixed 75% on the pooled direction learned from each
prefix. Even odds give 0.25. Simulator probabilities are scoring only.

**Primary** uses the entire practice pool. To compare unseen patterns
on identical cases, separately repeat the C48 exclusions, filtering the
permutation before selection and fitting anew for each test family.
Score each longer string once in this diagnostic. Report costs per
fit. A family is the C48 proportional difference up to sign. Also track
which families the unrestricted learner actually queried. Distinguish
unqueried cases from cases excluded by design.

## Decision and stop

Lower is better. Require lower mean unrestricted Brier for Disagreement
than Random at both 32 and 64 on each stream. Claim a halving of feedback
only if 32 chosen beats 64 random on both. To recommend adoption also
require beating fixed 75% on its own prefix at 64 and the C48 confidence
checks there (informative probability above 62.5%, neutral confidence
below 62.5%) on each stream. Treat ties or mixed results as inconclusive
for that claim. Claim better transfer only if held-family scores also
beat Random at both later budgets on both streams. Earlier checkpoints
diagnose the learning curve. Stop on missing coverage, source drift,
leakage, invalid feedback, changed frozen skills or failed verification.
Stop after these comparisons. Keep the closed exam sealed.
