# F443 · Repeat the summed-key tree on different stories

[F439](../00439-subword-timefold/README.md) reported two gains
on the fixed F386 banks. Replacing the final anchor scores with
a single sum of two adjacent key vectors saved an additional
.003139 bits per subword. Rebuilding the tree with those vectors
saved another .003615. Repeat both changes on the **different**
[F376](../00376-subword-width/README.md) stories. Also test a longer
interruption on eligible rows. This is open development evidence.
[F432](../00432-subword-neighbor/README.md) used F376 to set a median
margin on candidate searches without viewing prediction outcomes.
Neither the fitted threshold nor that switch enters this comparison.
F376 used these queries earlier with shorter records. No new training
or closed exam access.

## Keep the questions and targets identical

Use all 3,840 measured F376 windows, the same bank assignments,
address order and query permutations. Each bank contains 1,920
active records and 22,656 real distractors. Each question has a
96-ID observed suffix and 32 next subwords to predict. Its older
record appears in only one bank. Keep every record at 128 IDs.
Use F432's procedure to extend the 22,656 original fillers within
their documents. The privileged reader gets only the true 128 IDs
and the observed suffix, with the intervening words removed.

For gaps 0 and 32 between the earlier record and the observed
suffix, use both banks for every story. To test gap 96 without
moving the question or changing its targets, recover an additional
64 subwords **before** the stored 288-ID active window. Require
that they lie in the same story interior and that there be no
blank paragraph delimiter over the extended window. Check the
rest exactly against the original text. A coverage inspection
before scoring found 1,396 of 3,840 cases, 700 with sources
in the first bank and 696 in the second. Another 86 of 256
setup stories qualify. Require these counts. No substitution
or target selection after measuring scores.

At gap 96 evaluate only these same 1,396 questions in both banks.
Keep other active records as distractors at their gap-32 contents
in their original positions. Keep every shared distractor. Check
that no eligible source anchor occurs in its missing bank. Hide
all timing labels, source identities, actual eligibility and future
text from the search and reader. Preserve the shorter-gap results
for this subset. Longer available histories can select different
stories. Compare the same questions across gaps descriptively,
recognizing that the other active records also change.

## Fixed methods

Keep F439's frozen F370 Random step 4,096 encoder, F258 Dense
reader, F386 two-price rule and F395 Soft posterior. Compare these three searches.

* **Wide**, the anchor tree and final ranking on the last 64
  of the 128 stored IDs.
* **Fold**, the same anchor hierarchy. At a visited leaf score
  the stored FP16 sum of the two unit key directions, retaining
  its magnitude.
* **Regroup**, the same final scores but a fresh hierarchy built
  on the directions of Fold's summed keys.

All arms use the [F426](../00426-subword-indexbatch/README.md)
builder, width 64 and 1,022 internal plus 192 passage scores.
Retain 16,875,008 bytes per bank including exact 16-bit text.
Report the extra half encoding for the sums. Price the best
two anchors on the observed suffix, fix the decision, then read the
winning record plus suffix alongside the suffix alone. The
retrieved view starts at 75% for acceptance and 6.25% otherwise.
Update weights only after the actual next word. Charge 1,302
logical reader positions per prediction. Shared GPU, no timing
claim.

## Decisions

Primary replication requires **both** Fold over Wide and Regroup
over Fold to improve source-present savings by .001 bits per
new subword or more, with positive lower bounds. At each short
gap, require true-source coverage among the two finalists to
remain within one percentage point or better, including lower
bounds. The shorter comparisons use all 3,840 stories. As
in F439 require missing-source savings over the alternative and
over Recent to clear −.001 bits including lower bounds.

The separate longer-gap test compares Regroup with Wide among
the 1,396 eligible cases. Use the same .001 present gain,
positive lower bound, one-point coverage tolerance and both
missing-source guards. Report Fold there too. A point miss
is negative and an interval miss alone is inconclusive. Do not
pool the long-gap cases into the short comparison.

Resample whole stories 5,000 times keeping banks, observed gaps
and methods paired. Use seed 4431 for all shorter cases, 4432
for the eligible subset. Report 95% percentile intervals
conditional on these banks and models. For each gap show true
source visits, finalists, chosen records, recognition changes,
present and missing costs relative to Recent, and the same
reader's privileged estimate.

## Before admission

* Check F439's verified report and code, both frozen weight
  hashes, F376 and F386 input hashes, disjoint documents, source
  reconstruction, counts and all paired assignments. Check all
  supplied contexts contain exactly 224 visible IDs. Change gap
  and future words and require unchanged inputs and first scores.
* Use a single RTX 4090 for all arms. Quantify transfer from the
  archived 4090 using the first 256 F376 anchor keys at gap 96
  and first 256 query vectors, and the original Recent and
  64-ID Located controls on the first 256 measured stories.
  Require minimum paired key cosine .9999, mean absolute
  per-token cost difference at most .01 bits per control and
  absolute signed mean difference at most .005 bits. These are
  setup tolerances below the .02 pilot opportunity floor. Do
  not use between-device differences to infer small effects.
* In separate F376 pilot stories at all three distances require
  the actual 128-ID source to save at least .02 bits against
  both Recent and rotating that source by one question. Damage
  future inputs and require the same first prediction. Check
  current-device scores against an independent ranking and a
  full expansion on real keys at both hierarchy types. Preserve
  tests for magnitude reversal, chronology damage, ties, budgets,
  switch-free rankings and decision boundaries.
* Require exact same-device replay of records, layouts, ranks,
  prices and per-token costs, and an independent CPU audit of
  membership, chronology, rankings, mixtures, budgets, intervals
  and decisions. Stop if setup, coverage, verification or time
  limits fail. No tuning or test substitution after scoring.


## Hardware repair before measuring any method

The original 3090 setup stopped before admission. On the first
256 archived Recent controls the mean absolute cost difference
was .014367 bits, above .01, even though the signed mean changed
by only −.000273 and the 512 checked directions matched exactly.
Keep all limits, samples, code paths and decisions fixed. Restart
with the original 4090 instead. Check both controls before scoring.
The original attempt and its log remain separate.
