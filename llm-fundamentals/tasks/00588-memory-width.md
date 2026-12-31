# F600 · Does a binary join transfer beyond two choices?

## Decision

The F599 helper trained on two assignments. Its two largest matching
terms for query to item and color to color are negative. With two
objects, ignoring the requested object and then ignoring the matching
color can produce the right person for every assignment. A recovered
answer would then conceal a wrong intermediate choice. Check that
choice and change the number of boxes before using this computation
as a reusable memory operation.

Change only the **initial value of each of the six attention
coefficients**. Keep the exact F599 two-box teacher outputs, objective,
examples, two slot roles, full-batch optimizer, 512 steps and frozen
reader. Compare zero (reproduce F599), +0.1 and −0.1 uniformly.
Measure before training too. The positive start weakly favors
similarity for every slot, without marking a particular channel.
Repeat +0.1 on the three archived label permutations, seeds 599–601.
Use no intermediate labels, test updates or bigger training scenes.
Test only if the original teacher labels and original zero-start fit
replay. No closed exam.

## Independent open probes

Each example is one summarized A and one summarized B. This isolates
the computation after retrieval. No supplied labels or access to the
uncompressed source during prediction. Use the F596 paired596 writer,
F598 changed A wording and original B wording, and F599 insertion of
soft A and peak word IDs for B. K = 2, 3, 4, 8. Use 128 independent
panels per K per vocabulary with fresh RNG seeds 600 and 1600 offset
by K, plus separate 16-panel pilots. Preserve the original split of
held-out word pairs for K=2. For larger K the new compositions can
contain familiar pairs. Each panel has K distinct objects, names and
colors. Shuffle each independently. List A in random color order and
B in an independently chosen derangement relative to A. Opposite
order removes the same-index shortcut. Independently cycle the object
and owner assignments by one place or leave each untouched. Ask about
all K objects in each of those four cases. The selector encodes each
sentence by itself. The retrieval cost of this variable-width
diagnostic is outside the F597 fixed-width claim.

For each query track the probability of the true A clause and whether
it ranks strictly highest, then track the predicted B clause marginal.
Check the second attention conditional at the true A clause too. The
second word of the selected B clause is the proposed answer. Score
exact names and complete 4K panels. Tied maxima fail the relevant
choice. Include these controls on the identical probes.

* Unchanged Qwen with the same compact prompt, unrestricted next
  token and no candidate list. Insert more clauses with identical
  punctuation between them. Report costs separately.
* Join matching object then color by exact ID, abstaining on
  ambiguity. Same-index shortcut and exact join on perfect slots.
* Replace B IDs with the continuous vectors from the same writer in
  the original and positive fits. Compute both attention stages
  directly on the vectors. Evaluate the output name via nearest
  cosine among the 32 spaced name embeddings. No intermediate word
  reconstruction. Report the perfect-clause name ceiling separately.
  Also test the positive fit with B vectors reassigned across clauses
  in the color slot, preserving the entire set of input vectors.
* Reverse the sign of all six F599 fitted coefficients as a
  diagnostic of the symmetry. No fitting in this condition.

## Checks and decision rules

Pilot all widths and both word sets. Require every oracle join and
perturbed control to score as expected, exact rendering against
tokenized compact text with perfect slots, no same-index hits with
correct word selection, at least 98% of the stored role words correct
on original vocabulary and 90% on replacements. Require at least
95% name accuracy when the B pointer is supplied for the soft readout
in every cell. Reject a tied answer, wrong address and stale schedule
in fixtures. Validate the unmodified binary probability computation
exactly on a fixture. Require deterministic reproduction of the
F599 real teacher labels and original final fit. Changes to inputs,
models or measurements require another pilot. Stop on failed gates,
nonfinite results or time. Report failure of upstream word selection
as such.

The main question is on **four familiar choices**. Call the binary
shortcut demonstrated if the original has over 90% binary answers,
under 10% correct first choices and loses at least 20 points by four.
Call the new initialization a repair if it gets at least 90% answers
and first choices at four, loses at most five points on binary answers
and gains at least 20 points at four over the zero fit. Require the
paired 95% lower bound for the four-way gain to exceed zero. Count a
learning advantage only if the lower bound exceeds zero against both
its starting choices and mean shuffled fits. Use paired bootstrap
of 5,000 panels, seed 6000. Interval-only misses are inconclusive.
Report the exact rule even if it wins. Show all counts at the other
widths and on replacements independently. No unbounded extrapolation.
Rebuild and replay all decisions. Audit counts, four assignments,
vocabulary isolation, actual slot picks and comparisons independently
on CPU. Budget one comparison within the two-hour reader study.
