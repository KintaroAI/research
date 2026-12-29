# F210 · Which layer needs to see the previous mention?

**29 December 2026** · [F195 original open stories](../00195-tree-recall/README.md)
· [F202 reader comparison](00190-branch-long.md)

One Key checkpoint followed only 13 medium-distance name changes.
Before commissioning a differently trained reader, measure how much
exact access the two F157 Dense readers actually need. This is a
frozen intervention on models trained with full attention.

## Geometry

Keep all queries, weights, positions, F151 normalization and data
fixed. Partition into 128-byte blocks. A width of one gives access
to the current causal block and one complete earlier block. Clip
at the start of the sequence. No synthetic keys and no summary
tokens. Compare full Dense, all layers at 1, 2, 4 or 8 and four
one-layer interventions that allow four earlier blocks at one
layer and just one at the other three. Include a matched maximum-width control
for each widened layer by keeping only the nearest complete block
and three far ones (lags 6–8) wherever the latter exist, excluding
lags 2–5. Report actual available lanes since early prefixes have
fewer distant blocks. No hidden end position, story identity or
answer controls the windows.

## Checks

Use the two frozen F157 checkpoints and the F195 names. Trim only
padding after byte 2048. Check Dense paired counts and per-story
log likelihoods against the stored native 8K results. Require
identical paired outcomes and deviations below 0.001 bit on all 256
stories per start. Verify padded full-width access on pilot cases,
future edits, suffix padding and a second log-softmax implementation.
Test every mask against a direct small dense reference on CPU,
including gradients. Pin weights and inputs. Stop on failed admission,
nonfinite scores or a command over 12 minutes. Keep the closed
exam sealed.

## Decision

Primary outcome is strict complete paired recall at 256–511 bytes,
128 stories. Measure paired gain against all-one by a 5,000-draw
story bootstrap and compare to the matched layer with the far
blocks. Pick one layer on 1461 by most paired recoveries and then
closest to the output. Require the same layer to reach 80% of
Dense on both starts with strictly positive 95% lower bounds versus
all-one and its far-block control. Otherwise report negative for
the single-layer hypothesis. Also report all-four, all-eight and
640+ gap evidence. Use 32 fixed 8K ordinary report windows from F189
to flag changes in bits per byte, including the first 16 positions
of each block. Flag a >0.02 increase over Dense. This exercise
tests access, not speed or learned use of summary tokens. Retrying
on novel text and longer gaps is necessary before generalizing.
