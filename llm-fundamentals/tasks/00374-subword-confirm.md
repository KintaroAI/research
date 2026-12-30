# F386 · Confirm two checks on fresh interrupted stories

[F383](../00383-subword-finalists/README.md) found that pricing
two retrieved passages retained 93.75% of the savings from pricing
four while using 41.92% fewer reader positions. Its lower bound
barely cleared the 85% floor. Confirm the result once on a
previously unused open bank. Include a literal lookup with its
own matched acceptance calibration. No adapting this comparison
to the panel. Keep the closed exam sealed.

## New paired stories

Use **only open TinyStories shard 48** as the new source, from
the pinned F235 collection. Apply [F376](../00376-subword-width/README.md)'s
eligibility and checks with fresh seeds. Exclude canonical
duplicates of all other shards 00–47 and 49 and of prior
F228/F235/F242, F325 and F329 cases. Check exclusion of F360,
F370 and F376 explicitly. Reject blank-line windows and exact
F257 training hits for any record, query, or query plus targets.

* Draw a uniform interior 288-subword window from each story of
  length at least 290, and a separate interior 64-subword
  distractor from each of length at least 194. Use seeds 3861
  and 3862. Check all three possible F360 record offsets for
  uniqueness and exact training exclusions. Reject repeated
  documents and queries. Prioritize active stories. Keep the
  first 4,096 qualifying active and 22,912 other distractors.
  Stop for insufficient data. Shuffle each collection with a
  stream seeded 3863.
* Use 256 of each collection in a separate pilot, with two
  groups of 128 active records and the same 256 distractors.
  For the report, split the 3,840 active records in half.
  Make two 24,576-record banks, each with one group of 1,920
  and the same 22,656 distractors. Use seed 3864 for pilot
  assignments and 3865 for report assignments. Shuffle bank
  and trial addresses independently. Every query is asked on
  both banks, once with the source present and once absent.
* As in F383 store the first 64 IDs, omit 96, observe 96 and
  score the following 32. Keep trial order, support labels,
  source IDs, hidden text and future targets out of deployed
  decisions. Do not fit or calibrate on the new stories.

## Match one search budget at a time

Use the F370 step-4,096 Random retriever and F258 BF16 reader
on their original 4090. Build the same balanced cosine trees,
keeping at most 64 branches at each of 13 levels. Check actual
cost of 1,022 internal scores plus 192 record scores. Rank by
cosine and keep four. **Rare** uses F360's bounded lookup of
the 16 rarest matching individual IDs and ordered adjacent pairs,
visiting at most 15 addresses per posting. Rank the union by
summed inverse document frequency of all distinct shared keys.
Use lower address to break record ties. Track actual posting
visits, scored records and storage for both search methods.

Each checked record is priced by the cost of predicting the
observed 96 IDs. Pick the least expensive, breaking ties in
retrieval order. Use **G**, savings on the last 64 observed IDs
against their recent prefix alone, and **P**, price difference
from the cheapest other checked record on the whole query.
Acceptance means reading this passage immediately before the
recent text. Declining keeps just those 96 IDs (Suffix).

| Method | Search | Checks | Accept using |
|---|---|---:|---|
| Two, primary | Tree | First 2 | Frozen F383 Two |
| Four, reference | Tree | All 4 | Frozen F383 Four |
| Rare2 | Literal | First 2 | Matched G, P rule |
| Rare4 | Literal | All 4 | Matched G, P rule |
| Joint4 | Tree | All 4 | Frozen F383 Joint4 |
| Initial4 | Tree | All 4 | Frozen F383 Initial4 |

* Use the F383 main seed 3801 rules unchanged. Joint4 and
  Initial4 add the chosen passage's cosine and its margin over
  the other three, using either trained or step-zero F370 keys.
  Both reuse Four's candidate ranking and chosen record.
* Fit Rare2 and Rare4 only on F360's original gap-96 Rare
  candidates and prices. Use identical seed 3801 splits to F383,
  the first 1,024 questions for fitting and the last 512 for
  calibration. Fit separately for two and four checks. Learn
  whether the winner is correct on both support conditions,
  using the same standardized logistic loss, two slopes, an
  intercept and half the sum of squared slopes as penalty.
  Require absolute gradient under 0.000001. Accept a score strictly
  above the 26th largest score on 512 missing calibration cases.
  Fix both fits before scoring the fresh panel. No future costs
  enter fitting, calibration or refusal.
* Physically check and conditionally read Two, Four, Rare2 and
  Rare4. Bind all choices before scoring the 32 targets, revealing
  earlier true targets only. Compare direct deployed costs against
  forced and Suffix replay. Use those outcomes for Joint4 and
  Initial4. Include Full with all 256 prior IDs and Located with
  the true record and the recent 96. Measure cost and time for
  key preparation, static builds, search, candidate pricing,
  refusal and reading. No single-query speed target.

## Qualification

Authenticate sources, reader and all fixed rules. Require the same
archived tree scores, decisions and outcomes on 32 F376 trials
and check Rare against 32 F360 queries and prices. Verify role
and boundary disjointness, paired shuffles, exact self-matches,
displaced queries, lexical postings, full-width recovery, row
order invariance, rank and price alignment, budgets, rejection
thresholds, first-target causality and physical conditional
reads. Require at least 100 correct Price winners per literal
rule in its fitting set. Require both Full and Located to save
at least 0.02 bits over Suffix on 256 pilot questions. Stop if
a prerequisite fails, any score is nonfinite, model parameters
change or any stage exceeds 30 minutes.

## Confirmatory decision

The primary comparison repeats the four F383 conditions for
Two against Four.

1. On present trials, Two's savings over Suffix exceed 85% of
   Four's savings, including a positive lower 95% bound for
   savings above this floor.
2. Two saves at least 0.010 bits per new ID against Suffix,
   with a positive lower bound.
3. Missing-source extra cost vs Suffix is below 0.005 bits,
   including the upper bound.
4. Reduce total logical reader positions including reference
   and final reads by at least 40%. Charge k × 381 + 158 before
   the final 191 for a read or 127 for a refusal. Also report
   actual padded positions.

Any point miss is negative. An interval miss alone is inconclusive.
Use 5,000 paired bootstrap draws of the 3,840 questions with
seed 3866. Hold banks, policies and assignments fixed. Keep the
old and new panels separate.

**Secondary test.** Compare Two to Rare2 on the same shortlist
budget. Claim added value from learned search only if both
coverage among the two checked records and present prediction
savings increase with positive paired lower bounds, and the
absolute missing-source cost limit still passes. Show the
analogous four-check comparison. Report paired differences in
present utility and missing-source harm for Joint4 against Four
and Initial4. The primary decision stays independent of these
secondary comparisons. No selecting a different rule or budget.
Repeat predictions and independently check sources, path counts,
rankings, calibration, decisions, costs and intervals on CPU.
