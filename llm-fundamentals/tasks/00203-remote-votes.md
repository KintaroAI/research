# F215 · What was lost by cropping the past?

**29 December 2026** · [F210](../00210-span-probe/README.md)
· [Earlier full readers](../00189-search-transfer/README.md)

One wider fourth layer retained most medium-distance paired names
in frozen Dense readers, but ordinary text loss more than tripled.
Do initial keys, missing voting mass or representative content
explain this? [StreamingLLM](https://arxiv.org/abs/2309.17453)
retained initial tokens to restore windowed prediction. Test that
possibility directly in our small normalized byte readers. Retain
the original positions throughout. This is only a test of initial
K/V retention, not a replication of its streaming system.

## Eight old entries

Keep the exact original F210 Wide4 access to the current block
and either one preceding block (layers 1–3) or four (layer 4).
Where a strictly older range exists, add eight entries per head
for the entire excluded past. This range is always a multiple of
128. Use the following five interventions.

* Keep the very first eight original K/V pairs (First).
* Keep the most recent eight excluded pairs (Recent).
* Split the excluded range into eight equal groups. Keep the
  middle pair from each (Middle).
* Keep each group's mean key and mean value (Mean).
* Use eight zero K/V pairs (Zero).

Cross each choice with unit weights or a multiplicity equal to
the number of excluded positions divided by eight. Add the log
multiplicity to each chosen dot product before normalization.
The weighted Zero control adds the softmax mass that zero scores
would have contributed. It supplies no content. First and Recent
with large weights deliberately overrepresent one tiny portion
of the past. No placeholders vote when the entire past is exact.
Compute content means from prefix sums. Measure which layers need
the weighted means by applying the intervention in layer one only,
layer four only, or layers one through three. Include full Dense
and original Wide4.

## Decision

Repeat F210 with the same two frozen models, ordinary 32 report
passages and two 128-story gap groups. Weighted Mean at every
layer is primary. Require it to recover at least 90% of the Wide4
to Dense ordinary loss gap, and reach at least 80% of Dense paired
wins on medium cases on **each** start. Also flag the stronger
0.05 bits/byte Dense margin from F189. Separate this decision from
any mechanism claim. Require 0.005 bits/byte and positive paired
lower 95% bounds on both starts versus weighted Zero to credit
content and versus unweighted Mean to credit multiplicity. Use
5,000 whole-passage draws, seed 215. Report how much of the ordinary
gap First, Recent and Middle recover with either weighting, along
with all longer name counts, edge loss and slot costs. A valid
miss on one start fails the primary test.

## Verification and limits

Reproduce the original Dense and Wide4 ordinary and paired outcomes
before testing changes. Verify a direct FP64 synthetic reference,
edits to future inputs, disjoint ranges and independent whole-name
scores. Check the candidate layer is unchanged wherever all earlier
positions are already available. Replay all saved outcomes and
recompute passage losses by a second normalization. Stop on any
failed admission, nonfinite output or 12 minutes per command.
Reused open texts and a geometry selected on them. No training,
closed exam, throughput or arbitrary-context claim.
