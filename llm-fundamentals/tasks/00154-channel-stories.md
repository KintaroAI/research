# F166 · Do crossed channels learn TinyStories with full attention?

**29 December 2026** · [F165 cost and wiring](../00165-channel-cost/README.md) · [F156 normalized learning](../00156-story-normalized/README.md)

## Question and controls

Can the cheaper maps from F165 train from scratch to within **0.05
bits per byte of Dense** on each of two starts at the **same width**
and the same number of targets? Also ask if cycling the partners
beats fixed wiring at exactly equal parameter count. Keep all earlier
tokens available to every attention head on every layer.

Use the unmodified F165 four-layer Reader at widths 1,024 (3090)
and 2,048 (4090). Keep head width 64, tied byte readout, full causal
attention, query/key normalization, FFN expansion and position codes.
Within width, match all four readers on GPU, initial embeddings,
examples, rates, number of layers and optimizer. Cycle and Fixed
share every initial weight. The choice of GPU makes cross-width
elapsed comparisons invalid. F165 supplies single-device timing.
The four readers differ in parameter count and initialization
fan-in. This test isolates a **design choice at fixed width**.
A smaller dense baseline would answer a separate question.

## Data and measurement

Use the F146 TinyStories corpus with disjoint open validation and
report shards. Split each stream into 512 next-byte targets per row.
Use four rows per update and sample without replacement by taking
the first 80,000 rows of a random permutation of 3,200,000 training
rows. Use CPU generator seeds 1461 and 1462 respectively for draws
and fresh model initialization. Each fit sees 40,960,000 target bytes
in 20,000 updates. No resets inside rows. Recheck data hashes,
held-out overlap, shifted labels and selected indices. This is
short-context training. No closed exam, task labels or replay.

Use the F165 BF16 Flash / FP32 AdamW graph with a 1,000-update
linear ramp to 0.0003, constant through 14k, cosine decay to
0.00003 at 20k. Compare every architecture within start, then
reverse their order on the next start. Evaluate validation loss
on the first 131,072 validation targets before training, at 500,
1k, 2k, 4k, 6k, 8k, 10k, 12k, 14k, 16k, 18k and 20k. Measure
synchronized training time excluding evaluation, setup and saves.
Report the first observed crossing of 1.5 and 1.2 bits per byte.
Record which periodic point each alternative reached at Dense's
20k elapsed time, without extrapolating past the experiment.

Use the first 1,048,576 open report targets for the final compared
score, plus exact next-byte accuracy and per-position loss.
Independently reload final weights, recompute all final scores from
the source stream with FP64 log-softmax, verify numerical agreement
within 0.00001 bits per byte and check a short FP64 prefix against
direct softmax and per-pair multiplication. Publish fixed-prompt
examples for qualitative inspection. Do not select checkpoints using
report scores or judge coherence from next-byte scores alone.

## Admission and stopping

Require verified F165 timing and matching reader code. Requalify
each device and shape using real training inputs. Check shared
starts and disjoint rows, exact label alignment, causal suffix
invariance, response to the first token, all-layer normalization,
eight graph versus eager updates including a fourth zero rate with
the F165 limits. Check uniform, perfect and wrong predictions with
a known answer. Require random-start finite loss and lower loss on
a repeated training batch after 16 positive-rate pilot updates.
Discard every pilot model. Do not train on failed gates.

Stop a fit for nonfinite values or validation regression greater
than 0.5 bits above its previous best at two successive evaluations
after 2k, or if still above the measured training bigram baseline
at 6k. Preserve the failure. Require a completed Dense below 1.5
bits per byte on both starts for a positive claim at that width.
Allow up to 65 minutes of main training per GPU. Keep partial
studies descriptive. Give the primary Cycle versus Dense verdict
separately at each width. Both gaps within +0.05 pass, both larger
fail, and split results are inconclusive. Score Butterfly and Fixed
as planned secondary contrasts. For evidence favoring the wiring
itself require Cycle at least 0.01 better than Fixed on both starts.
Report losses and time even on negative comparisons. A faster
update alone cannot establish faster learning.
