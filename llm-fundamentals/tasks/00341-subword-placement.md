# F353 · Where in a recursive Transformer does a category appear?

**Frozen checkpoints · 3090 · open word interventions**

[F350](../00350-subword-grouping/README.md) and [F351](../00351-subword-origin/README.md)
used a small bag encoder. Test the same
64 words through the actual stored message and the head that
searches it. Look separately at the live vocabulary table.

## Frozen runs

Use F340's seven replays. Copy learns to reproduce the text. Unpaired
and Paired add comparison across 16-ID spans with false or true sibling
pairs. Sibling and Mixed add a predictive objective to Copy and Paired
respectively. Fork and Detach separate the two projections. In all seven
cases, read from each model its table, standalone FP16 message and
FP16 128-coordinate search address. The original tree recursively merges
two 8-ID leaves to give this message. Nothing here directly tests
category preservation over deeper merges.

Hold words and averaging fixed. Reproduce F340's fresh and edited F313
keys before using the F330 edits. Use verified F350 cases for all four measurements.

1. **Matched**. Every noun enters all 768 of the same surrounding texts.
   Average independently at the message and key, before centering.
2. **Natural**. Average the same 24 unedited contexts per noun as F350.
3. **Context**. Remove each marked noun before encoding the 24 examples
   as in F351. No passage from the other word bank may overlap.
4. **Table**. Use the raw input word row in isolation.

For each set of 64 summaries use F350's label-free hierarchy, fixed
permutation, average cosine linkage, within-bank label randomization,
224-pair purity and nearest other-bank noun. Include F350 and F351 as
references only. Count how many 16-ID passages can be restored, using
the recorded representation without search, for every natural occurrence
and for the 49,152 matched interventions. For unedited passages recover
the marked noun and all 16 IDs separately. No tuning.

## Decide

Primary is the matched **Paired key**. Require F350's 0.35 purity,
a score above its own 99th permutation percentile, a 0.10 purity
advantage over both Copy and Unpaired and 37.5% cross-bank accuracy,
at least 25% each way and at least six groups above chance. Require
at least 95% natural 16-ID passages intact and 95% intact over all
interventions. Point misses are negative. Percentile miss alone
is inconclusive. Apply the identical thresholds separately to the
matched **Paired message**. A key alone passing cannot establish
the same organization in raw storage. Describe all other comparisons.
The model may use prior lexical information, and finding a category
cannot demonstrate semantics of a sentence.

## Qualify

Check F340, F350 and F351 inputs, old training data exclusions, both
word-bank positions and single substitutions. Require byte-identical
reproduction of F340's F313 raw messages, readouts and keys for
each model. Require exact F350 hierarchy and F351 neutralized panels.
Check at least 32 unique profiles per set before accepting a result.
Test positive synthetic clusters, ties and threshold boundaries.
Verify saved messages and all score tables from original weights.
Independently recount from saved vectors and token arrays. Stop
on mismatches, nonfinite data or after 90 minutes per stage. Keep
all results on open text. No training.
