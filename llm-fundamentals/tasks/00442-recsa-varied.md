# F454 · Does mixed practice protect both skills?

In [F446](../00446-recsa-resume/README.md)'s initial dense results
interruption practice hit 32 of 128 interrupted pairs but lost 34
intact wins. An answer can depend on a distant clue even when most
nearby predictions need no such search. Test whether training on
both placements recovers the useful behavior with less interference.

## One change to training

Start at both verified F435 Long checkpoints. Reproduce F446's
training stream, optimizer, 32,768-step schedule and repeated-target
weight. Make two variants per reader. In every consecutive block
of 128 updates use a seeded permutation (PCG64, 4541) to choose 64
examples to interrupt. Keep the remaining examples intact. In the
second variant flip every bit. Across the variants every story appears
in each layout once. Keep each variant separate during scoring.
There is no new example or additional pass through an example per
model. Compare with the two F446 endpoints. No model sees a flag
telling it that the passage was interrupted.

Use the same initial validation guard, optimization checks,
checkpoints, frozen pooling and open report data. Score terminal
models at both lengths and placements, original 512 and the
ordinary report bits per subword. Independently check content
identity for every example, schedule and complement. The same
open questions were examined repeatedly. A mix that works here
will need independent confirmation.

## Decision

Use F446's primary gate unchanged on each reader and variant.
Require 32/128 interrupted 4K wins, ten more than Intact and a
positive lower paired 95% bound. Keep 90% of the original 512
and intact 4K wins and at most .03 added bits on ordinary 4K
text against **both** the starting reader and Intact. The 16K
extension threshold remains 20 wins, ten more than Intact and
a positive paired lower bound.

A separate tradeoff claim needs 80% of Resume's 4K interrupted
wins with at least ten, ten more intact 4K wins than Resume
and a positive lower bound on the intact difference. Require the
same ordinary and intact retention guards as for the primary comparison.
Each claim must pass in both complementary schedules. A failed point
gate is negative, insufficient precision alone inconclusive. Report
all outcomes including both endpoints, without averaging their forecasts.
Resample complete stories or windows exactly as F435 with 5,000
draws, seed 4352. This does not measure variation across initializations.

## Gate and stop conditions

Require the verified checkpoints, exact practice rows and starting
validation, and reproduce F446's 4K controls before admission. Check
one real update in each regime and causal isolation. Stop if a
gradient is nonfinite or either validation exceeds four bits. Require
fresh-process verification of all saved validation points and final
report arrays, plus independent CPU audit of mixtures, costs and
paired thresholds. Stop on failure or insufficient time.
