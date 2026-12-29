# F163 · Can four early positions preserve ordinary text prediction?

**29 December 2026** · [F162](../00162-name-landmarks/README.md) · [F158](../00158-normalized-name/README.md)

F162 exact older positions chosen near capital letters retained
106 and 112 of 128 name pairs at 256–511 bytes but damaged ordinary
loss by 0.41 and 1.22 bits per byte. Xiao et al. found that retaining
initial positions can restore performance in windowed inference
([StreamingLLM](https://arxiv.org/abs/2309.17453)). Test that idea
without increasing the budget or training on these examples.

## One change

Repeat F162 on its two frozen F156 normalized Dense checkpoints
and exactly its 512 paired tests, disjoint 32-case pilot, 524,288
validation targets, device and forward timing method. Require the
verified F162 archives. Reproduce all four prior masks and both-correct
counts on all strata. Add three matched budgets.

* Prefix modifies Capitals by guaranteeing positions 0–3.
* Middle modifies Capitals by guaranteeing positions 64–67.
* PrefixRandom modifies Random by guaranteeing positions 0–3.

Each reservation adds a bonus of twice the sequence length to
the existing priorities. There are still 16 exact keys for each
nonempty older range. A reservation affects only the older range
containing the first block. It evicts other keys if necessary.
Within the first two blocks the original local access remains causal.
Use the same masks in all four layers. No next-byte labels, names
or target offsets enter the selectors. No fitting or sealed exams.

## Verification

Reapply F162 admission to all seven readers on both starts. Validate
the independent explicit CPU FP64 implementation, selection by direct
sorting on all inputs, identical selections across variants, suffix
invariance and the near pilot. Check the four guaranteed keys are
present whenever the first block is outside the local window.
Repeat the earlier arms with the original loss within 0.00001 bits
per byte and identical pair counts. Regenerate the full validation
readout for every arm using direct FP64 log-sum-exp. Stop on failed
controls or nonfinite outputs. Budget ten minutes for setup and scoring
including verification, excluding admission and topic tests.

## Decision

Primary question concerns **Prefix** on ordinary text. Require both
starts to be within +0.05 bits per byte of Full, retaining at least
75% of the full 256–511 name count. Require a reduction of at least
0.05 bits per byte versus both Capitals and Middle, with both 95%
lower limits positive. Use the same 5,000 paired bootstrap draws over
64 consecutive blocks of 8,192 validation bytes (NumPy default_rng(163)).
For a distinct test of name selection compare Prefix to PrefixRandom
using F162's requirement of ten percentage points and positive lower
limits on both starts at 256–511. Use the same 5,000 F162 story
resamples. Report all other groups descriptively. Neither an
improvement nor failure here establishes the presence or absence
of an attention sink. No extrapolation to generation or training.
