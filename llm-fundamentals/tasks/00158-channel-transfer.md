# F170 · Do readers track a name they have never seen in training?

**29 December 2026** · [F168 familiar choices](00156-channel-names.md) · [F169 wider groups](00157-channel-groups.md)

## Why this matters

A reader could learn that a tiny set of frequent character names
often recurs. Test whether it can also carry an unfamiliar spelling
through the very same story. This is a frozen, open test. Registered
before any name scores for the current readers. Leave context at
512 bytes, with ordinary full causal attention at every layer.

## Matched intervention

Keep all 225 F168 stories testing Lily against Lucy. There are
64, 89 and 72 stories at 0–127, 128–255 and 256–511 intervening
bytes. Use the F168 pair as the familiar condition. In a second
copy change only the two names to a pair of four-letter strings
absent even as case-insensitive substrings in the input and target
rows of both F166 training streams. Each invented pair starts with
the same capital consonant and ends in y. The middle letters are
i followed by one consonant and u followed by a different consonant.
Check neither occurs elsewhere in the prefix. Use 16 distinct pairs
and distribute them within each gap group as evenly as possible
with a fixed seed of 170. No choosing names by model outputs.
Some letters, pronunciations and local frequencies will differ.
The test cannot isolate the causal effect of exposure frequency.

Score on the 4090 with both starts of Dense 2,048, Butterfly,
Cycle, Fixed, compact Dense 512, Cycle256 and Layer256. All wide
readers use 2,048 channels. Take the 20k F166, F167 and F169
checkpoints with verified hashes. Reuse F168 teacher-forced scores
of the two complete names in both story versions. Process both
conditions anew, padding with a duplicate when needed for a batch.
The duplicate never contributes to results. Verify all previously
tested readers against F168 familiar scores and reconstruct both
conditions for independent NumPy scoring. Check all 32 independent
F168 near pilots per model before proceeding. Require both wide
Dense starts to clear 75% balanced accuracy as in F168. Check
causality at each candidate byte and require correct, inverted and
prior-only controls. Stop on any failed gate, unavailable checkpoint
or inconsistent score. Only launch with at least eight minutes left.
Cap evaluation and independent replay at five minutes. No training.

## Decision

Count a success only if changing the earlier spelling changes
the strict preference to the correct whole name in both versions.
The primary test is Cycle 2,048 on all 225 pairs, both starts
separately. First require at least half correct on familiar names
for Cycle and same-width Dense, on both starts. Otherwise call the
control weak. Compare invented minus familiar success, with a paired
95% percentile interval resampling the 16 invented pair identities
as clusters, 5,000 draws with seed 170. Keep both versions and all
stories belonging to each sampled identity together. As in F168
call transfer useful only if at least half the invented cases work
and the lower bound is at or above −10 points on both starts.
An upper bound below −10 on both indicates a deficit. Otherwise
report uncertainty. Give all other readers, gap breakdowns,
median signed effect and balanced accuracy descriptively.
Only 16 clusters and one familiar pair limit inference. This tests
a choice between alternatives. Spontaneous generation remains open.
