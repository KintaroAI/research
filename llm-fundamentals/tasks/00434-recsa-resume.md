# F446 · Give the reader a reason to recover distant words

[F435](../00435-recsa-length/README.md) tested training on long
unmodified stories. Three of its four initial evaluations recovered
zero interrupted pairs. [F441](../00441-recsa-locate/README.md)
found usable keys in the words around a name with a separate locator.
Can the ordinary reader itself learn this skill through next-token loss?

## Paired practice

Start with the verified DenseLong and LearnedLong 16,384-update
models from F435. Keep the frozen poolers and the respective dense
and recursive attention. Train each twice. Hold all 4,097 IDs in
each example fixed as a multiset, including the last target and the
position and identity of a supervised repeated word. Use one sequence
per step. Change only the placement of the interrupting fragment.

Use the first 32,768 distinct training stories in F441's repeat file,
in a seeded permutation. The earlier and later mentions may differ
in leading whitespace. Preserve all spelling, spacing, capitalization
and tokenization. Take the segment from 128 positions before the earlier
mention through 127 after the later, crossing surrounding story boundaries
if necessary. Place it within a different ordinary F257 training block
sampled without replacement, starting after the source pool. Fill all
remaining positions in chronological order from that block. Guarantee
the later mention is never the first or last token.

* **Intact** keeps the entire segment contiguous after the random filler.
* **Resume** moves 128 through 3,072 filler tokens uniformly to a random
  split at least 24 tokens past the earlier mention and at least 24 tokens
  before the later. Leave the remaining prefix and suffix untouched.
  Randomize the prefix placement independently within the space that
  remains. No marker, reset flag, special loss on an address or extra
  test input. Use the same number of targets and same answer index.

Use PCG64 seed 4461 and take filler from nonoverlapping 4,097-token
blocks starting at training offset 130 million. Do not use report
examples to choose rows or targets. Some tokens may have been seen
under ordinary language modeling in earlier experiments.

Optimize mean next-token cross entropy over 4,096 targets with an
extra 128 copies of the later mention's cross entropy. Divide by
4,224. Same AdamW and clip 1 as F435. Peak rate .00004 with
512-step linear warmup and 6,144-step terminal linear decay to 1%.
Use 32,768 updates per arm. Monitor ordinary validation bits at
start, 512, 2,048, 8,192, 16,384 and terminal. Save checkpoints
and complete loss and gradient traces. Keep probe evaluations for
the terminal checkpoint. This tests training for a specific problem.
It cannot demonstrate general comprehension.

## Outcomes

Report strict paired wins at 4,096 and 16,384, intact and interrupted,
the original 512 questions, ordinary report bits per ID at both lengths
and last quarter, plus actual final-query group openings for the tree.
Use the same F435 open panels and 5,000 window or story paired bootstrap
samples, seed 4352. Report each reader independently.

For 4K recovery require at least 32 interrupted wins of 128, at least
ten ahead of Intact, positive lower 95% bound, 90% retention of Intact
4K Lead and original 512 wins and at most .03 added bits per ID on
the ordinary 4K report. Also check against the starting reader under
the same three retention limits. A secondary extension to 16K needs
at least 20 interrupted wins, ten more than Intact and a positive
lower bound. A failed point gate is negative. An interval-only miss
is inconclusive. No early selection by panel. Check both boundaries
and blocked outcomes in CPU fixtures.

## Admission and verification

Bind F435 scores, input data, F441 pair positions and code. Require
both starting readers to reproduce F435 validation and 4K paired
scores. Compare all training rows and targets against separately
reconstructed slices, verify paired content identity, update,
future isolation, weights, validation and timing limits. Stop on
nonfinite values, validation above four bits on short or long
ordinary text, any mismatch or timeout. Verify all saved models on
validation, replay terminal evaluation in a fresh process and
audit training schedules, metric arrays and verdicts on CPU.
