# F222 · Can several short reads recover an old name?

**29 December 2026** · [Index detail](../00218-summary-detail/README.md)
· [Address selection](../00204-summary-query/README.md)
· [Crossed histories](../00200-summary-history/README.md)

F218 recovered 26 of 128 strict pairs with four raw states located
using eight child messages per old block. Looking at all original
states for selection also recovered 26. A known four-state address
recovered 92. Can the same chooser use more reads effectively?
A strong alternative is a habit of opening the first page. It contains
120 names, and the first 64 states alone recovered 87 pairs in F204.

## Changing the number of exact positions

Use the same frozen F157 Dense reader (1461), F190 and F198 Ordered
codecs, 128 medium stories and suffix-erased F218 Child signals. Use
all four crossings of two old and two recent sources. The question
time is supplied. Recent states can already contain name information.

For each crossing, let the score at one old position be the sum
over eight heads of the positive part of final attention minus
mean attention over the preceding 16 queries. Use the archived FP64
probabilities. For each legal start, sum four consecutive position
scores as in F218. Choose the earliest highest-scoring start, exclude
every start less than four positions away, and repeat without changing
the scores. This is greedy, with no alignment constraint. Exhausted
signals give the earliest legal span. All cuts are multiples of 64
and at least 128. At most 105 starts are excluded before pick 16,
leaving a legal choice even in a 128-position prefix.

Use these fixed rules at 4, 8, 16, 32 and 64 positions.

* ChildRise takes the first 1, 2, 4, 8 or 16 choices. Each budget
  contains every position selected by the previous one.
* ChildTransferRise takes the complete ordered lists from the same
  F218 donor, separately for each crossing. Keep the same pairs or
  triples of equal old length. Only addresses move. Reload raw states
  from the receiving prompt, preserving that prompt's recent states.
* Early opens the first consecutive positions regardless of the signal.
* At 16 only, Window16 opens the earliest highest-scoring single
  16-position span by the same sum. Compare directly to ChildRise16.

Build and commit all addresses from cutoffs and signals alone before
any answer scoring. No story labels, earlier mention locations, future
tokens, answers, or scores from other arms enter selection. Replace
only the nominated positions of decoded Ordered roots with original
layer-two states. Keep each choice fixed across candidate spellings
and all their letters. Run both upper layers again using the same
F218 answering path. This is offline access to an archive that still
stores the raw states. No retraining or closed exam.

## Outcomes

Score the complete candidate from preceding logits in bits. A strict
win means both old names win against both recent histories, with ties
failing. Report matched, swapped, strict and strict recent counts,
old and recent signed influence, and fraction of the known-address
score. Old influence is the mean of the four log-odds margins in
favor of the old source, in bits per complete name.

**Primary** is ChildRise16. Require positive lower 95% limits on
strict win-rate gains over Early16 and ChildTransferRise16 separately.
Use 5,000 shared NumPy default_rng(222) bootstrap draws of as many
whole F218 groups as observed, with replacement. Include each story
once per group inclusion and divide by the number of stories in that
draw. Take the 2.5th and 97.5th percentiles. Call either nonpositive
point gain negative, two positive lower limits success, and other
valid outcomes inconclusive. Separately require at least 80% of
Oracle4's strict count (at least 74) and 80% of its positive median
old influence for a practical recovery. Record both conditions for
every arm. Neither other budgets nor Window16 change the primary
verdict. These exploratory intervals reflect the reused stories,
conditional on one reader and donor assignment.

Report strict and coverage contrasts by budget against the two
controls, between adjacent ChildRise budgets, from 4 to each larger
budget, and between ChildRise16 and Window16. Count gained, lost
and retained wins. In particular show how many of the 26 original
wins disappear at 16. Report coverage of the complete earlier spelling
by the union of selected positions in any and all four crossings,
wins despite partial or no coverage, and how many reloaded positions
lie on page one. Break out first starts at zero, 48, elsewhere and
at or beyond 64. These are descriptive, overlapping diagnostics.

## Costs

For each standalone policy count average FP32 storage and reads per
prompt and crossing. Count all raw states at 1,024 bytes each,
one root per 64 and, when using Child, eight child messages per
root. Charge root reads, all child reads for selection, each raw
reload and one uint16 address per span, including one for Early
as in F204. The fixed Early start could be implicit. Report the
donor table separately. Count codec work, the provisional third
layer, query scoring, expanded states, span sums and a full argmax
scan for each greedy pick. A wider contiguous read uses one address.
The transfer control pays for its donor's search. None of these
choices saves the common dense answering work.

Distinguish this standalone cost from actual shared execution.
Reuse the F218 Child attention table. Count it once, make one
64-position selection per crossing, use prefixes and donor copies,
and compute Window16 separately. Count both lower passes, the
shared root write and decode, upper passes for all sixteen arms,
addresses, exact reloads and transfers to score logits. Verification
repeats the run. Exclude preflight, audit and common weights from
these comparisons. No wall-time or asymptotic speed claim.

## Checks and stopping

Pin F204 and F218 inputs, outputs, signals, code and donor assignments.
Rebuild all Child signals from erased prompts and require equality.
Check past-state agreement with unmodified prompts within 0.00001
and explicit FP64 attention within 0.00001 on two pilots. Test ties,
overlap exclusion, transfer and disjoint replacement on synthetic
controls. Recover all 512 ChildRise4 starts and their 512 transfers.
Recover the full scores within 0.000001 bits and strict counts for
F218 ChildRise4 and its transfer, F204 Early4 and Early64, Oracle4,
Ordered and Raw. Check prefix-only routing, both name lengths and
all budgeted positions. Recheck full logits and every address with
an alternative assembly. Independently reconstruct selection, scores,
coverage, costs and the verdict from archived arrays on CPU.

One RTX 3090. Limit each command to eight minutes. Stop on failed
admission, changed inputs, nonfinite scores or disagreement. Failure
to qualify or finish is inconclusive.
