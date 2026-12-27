# 00085 · How much of a story learner needs to change?

**2026-12-27 · Plan for [F00097](../00097-branch-size/README.md)**

Choose the smallest branch that can learn under matched assignments and keep the earlier
skills accessible. [F27](../00027-private-path/README.md) changed domains with a different
model. [V481](../../visual-motor-agent/00481-second-rule/README.md) learned command reversals.
Our hypothesis is that a symbol map suffices for a fixed spelling switch but falls behind
when letter order depends on the rest of a word. A failure could reflect optimization.
Use a supplied inverse swap to check representability.

## Supplied assignments

Start from [F64](../00064-local-split/README.md)'s seed 2701 final Winner pair in SG
order. Fork before seeing any new text. Supply the story specialist (Live in SG, Saved
in GS) and give the new branch every forecast and update on incoming text. Freeze both
originals, including their optimizers. This isolates writable capacity. We supply the
switch and assignments to the harness. No switch signal, old examples, test results,
spelling table or return labels enter learning.

Use [F87](../00087-smaller-shifts/README.md)'s same 512 excerpts of GPT-3.5 stories H
in permutation 2703 and the matched open H test. Keep plain H to measure domain drift.
Exchange i and o everywhere in the second condition. In the third, reverse letters
within each space-delimited word on the contiguous text **before** cutting and shuffling
excerpts, including words crossing row boundaries. Preserve spaces. Apply each change
to inputs and targets. Check inverse transformations, exact order, training and probe
separation and the fresh first G return from [F89](../00089-parent-returns/README.md).
Keep the four old probes unmodified and the closed exam sealed.

## Alternatives

Use routing alone (no new weights), a tied 27 × 27 map starting at identity over
the frozen space and lowercase embedding rows, all one-dimensional parameters
(biases and normalization), the last Transformer block, and a full copy. Map both
the input embeddings and output weights with the same matrix. Keep all 256 outputs.
Check a supplied i/o row permutation against frozen ordinary H predictions within
0.0001 bits per character. This reference cannot compete for selection.

Each trainable option gets two fresh AdamW trials. Try 0.01 and 0.03 for the map,
0.001 and 0.003 for vectors, 0.0001 and 0.0003 for both block and full copy. These
are prospective scales for unit coefficients, vectors and matrices. Use equal
training horizons, default AdamW settings and unit gradient clipping. Pick the
lower cumulative pre-update loss through update 128, breaking ties toward the lower
rate. Continue that trajectory to 512. Report early readings on the selected path
as retrospective. Charge for both trials. Measure private weights, AdamW tensor
bytes and synchronized time. Smaller storage does not imply faster training.

## Measures and decisions

At 16, 32, 64, 128 and 512 updates report the branch's mean loss before learning
on each incoming excerpt so far and its mean held-out H loss. Use bits per character.
Also evaluate all arms under the same causal three-slot readout with switch rate
1/256 per target. Duplicate the frozen parent for routing alone so the transition
rule is identical. Split the parent's half of initial mass equally with the branch.
Start anew per open probe. Carry the posterior through the incoming pre-update
predictions into the first real G excerpt at 512. Score its 128 targets before any
practice. Measure each old routed probe against the untrained duplicate control.
The readout never changes the supplied learner assignment.

Use the 0.03 margin from [F82](../00082-copy-window/README.md) as a strict pilot
tolerance. Per condition, require the full copy to improve test H over the frozen
specialist by more than 0.03 at 512 while its worst old increase stays at most
0.03. Otherwise record an inconclusive capacity test. A smaller option qualifies
if it trails full by at most 0.03 on **both** assigned incoming scores at 512
and its worst routed old increase is at most 0.03. Report the single first-return
score separately as a diagnostic. Repeat the three conditions in reverse order GS
if a smaller trainable option qualifies on either altered spelling or if the
smallest qualifying option differs between two informative altered conditions,
including cases where only full qualifies. This is a paired check with the same
seed and excerpts. End there. Learned assignment is a later experiment.

Stop on invalid probabilities, nonfinite losses, changed protected weights or
optimizer state, data overlap, control disagreement or failed audit. Check scored
forecasts independently, including the three-slot filter and the selected rates.
