# 00057 · Can past errors disambiguate identical inputs?

**2026-12-27** · [F00070](../00070-identical-endings/README.md)

[F00062](../00062-private-transformers/README.md) sent the same eight
characters to the same Transformer regardless of source. The spelling
of neighbour and neighbor illustrates the conflict. Keep the frozen
Shakespeare checkpoint S4 and the later stories checkpoint G4. Can the
relative errors of these snapshots on earlier characters change their
next prediction in the right direction, without a source label?

## Freeze the comparison

Use both the 200 and 20,000 Transformer banks from F00062, with the
larger bank primary. Load the original dispatch and all four archived
models. Check their hashes, the original data and pure open scores.
No training, new texts, reranking or tuning. CPU only.

Use the first 65,536 characters of each normalized open probe, keeping
original order within each source. Interleave equal consecutive blocks
of 256, starting once on Shakespeare and once on stories. The short
condition uses 32 characters per block in each order. Burn only the
first eight characters of the whole stream. Every later target uses
the last eight characters actually observed, even at switches. Keep
the same stream-wide state throughout. Feed neither labels, positions
in a block, switch flags, resets nor future answers into prediction.

Each snapshot produces a 27-way distribution. Compare S4 alone, G4 alone,
their fixed equal probability mixture and [F00025](../00025-two-paths/README.md)'s
causal error filter. Start at 50% each, mix using the prior before the
target, observe the target, update the posterior and allow a fixed 1/256
chance of changing branches. Use this same rate even for short visits.
Also show a hard choice by larger prior with ties to S4, and the diagnostic
that selects S4 for Shakespeare and G4 for stories with source labels.
The diagnostic has extra information and is outside the decision. The
hard selector still needs both forecasts to update its evidence.

## Compare identical histories

Define a conflict from training data alone. The same eight-character
history appeared in both training streams and the sets of observed next
characters are disjoint. Use only intact test inputs, at least eight
characters after the start of the block, where the exact history occurs
in both open sources. Keep every target following those inputs, without
selecting by answer or model error. Within each history average first
over occurrences per source, then over sources equally, then over distinct
histories equally. Report history and position counts. As a control, use
the same calculation for histories with identical training answer sets.
Check that each frozen snapshot gives identical predictions for identical
histories. The filter alone can vary.

Show a matched example, the first eligible conflicting history in the
Shakespeare-first primary stream, with predictions, priors and context.
Include F00062's spelling example as a separate illustration if available.
Never fabricate a matching story occurrence. Show the first eight
targets after switches separately from later positions.

## Decision and checks

For 20,000, require the soft filter to save at least 0.02 bits per
character against both the better single and the equal mixture on each
whole 256-character stream. Require at least 20 distinct matched conflict
histories and a saving of 0.05 or more over the equal mixture on these
histories in both orders. If coverage is insufficient, leave this
question unresolved. Report losses on each source. The 200 bank and the
short condition are diagnostics. If the primary filter beats neither
single-model baseline winner in the two long orders, stop before short
visits. Otherwise run both lengths. Do not select a method after scoring.

Stop on identity, alignment, probability or causality failures. Check
that changing a target or future cannot change its own prediction, and
verify the filter independently. Verify the results from scratch, report
storage and compute, and provide an offline example viewer. These are
familiar texts and two starts over the same targets. They cannot test
generalization to new sources.
