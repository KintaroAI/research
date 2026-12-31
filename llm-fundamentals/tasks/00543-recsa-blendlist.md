# F555 · Spend half of each search budget, then alternate proposals

[F553](../00553-recsa-streamrank/README.md) improved prediction
after reranking. Neither 16-place list contained half the sources.
Can both searches together raise coverage and improve predictions
with the same comparison and reader work? Use the same F542 open
stories and frozen models. No new fit or closed exam.

## A fixed budget for each part

Use two banks of 49,152 records and all 3,072 ordered questions
from [F542](../00542-recsa-calibration/README.md). Keep the 128
stored subwords, 96 omitted, 96 visible and 32 causally predicted.
Score both banks before pairing by source availability. All
policies share the two original indexes in memory, on the same
passages. Count the space of each index, keys, raw text, half
vectors and the required builds separately. The mixed policy
needs both indexes even if one of the searches is narrow.

* **Half tree** uses F542's original tree with beam 29, giving
  584 internal scores and 87 leaf scores, exactly half of
  F542's 1,342. Take 16 leaves by the existing raw folded score.
* **Half lexical** takes up to eight lowest-frequency clues
  instead of 16, retaining F542's 16 addresses per clue. This
  halves the worst case to 128 posting visits and 128 candidate
  records scored by exact lexical overlap. Keep the 16 highest.
  Use F542's address fallback to reach 16 if necessary. Count
  these raw text reads **in addition** to the final comparison.
* **Mix** alternates Half tree and Half lexical by rank, tree
  first. Skip duplicates and take exactly 16 distinct records.
  Rankings know only the query and bank. Test this choice
  against each single list from the very same search results.
* **Shift** damages only the lexical proposals in Mix. Rotate
  those lists by 1,536 queries in each bank before alternating.
  Always use the actual question to rerank and read the result.
* **Wide** alternates the full Even and RareKeys lists from F553.
  Compare to those verified single-list results separately.
  A gain only here would require the larger search.

Generate each pair of rankings once per query and compare choices
on identical proposal work. For single-search deployment report
also the work and memory it can skip. The two half ceilings are
separate resources. Dot products and posting reads have different
costs. Report actual visits, lexical record and event scans,
fallback, storage and maximum work. No latency or equal wall-time
claim. Tests use the same capacity, indexes and number of model
calls. They allow changes in how many earlier passages a lexical
search must inspect to nominate candidates.

Use only the 16 nominees per policy for the frozen F548 Found
comparator. Use four cosine and 16 lexical features, the original
training normalization and step 3,072. Preserve nominee order
for ties. Compare two selected records in [F546](../00546-recsa-sharedprice/README.md)
Shared, with the usual key cosines. Never feed rank, record IDs,
other questions' labels, future tokens, outcomes or availability
to either scorer. Shift only swaps proposal sets. Also use
exact cosine instead of Found on Mix as a scoring control. Keep
the verified F553 Exact and Original reference summaries.

## Decisions

Primary is Mix against **both full** Found controls from F553.
Require at least 60 additional sources among 16 and 30 among
two, with positive lower bounds, against each control. Also
require at least .0015 bits saved per subword on present sources
and .00075 balanced equally over present and missing, both with
positive lower bounds against each. On missing sources allow
at most .001 deterioration, lower bound above −.002 and two
percentage points more continuations harmed relative to Recent.
Require positive balanced gains with positive lower bounds over
each half list alone and Shift, on the common proposal budget.
Test the coverage, two-slot and forecast criteria separately.
A point miss is negative for that criterion, a bound miss alone
is inconclusive. The combined decision needs all criteria.
Treat Wide and Exact as diagnostics. Count the first slot too.

Use F553's 5,000 paired whole-stream bootstrap draws, 12 streams
of 128 per shard, seed 5491. Keep banks and all methods together.
Report source overlap, new and lost hits, union coverage before
truncation and present, missing and balanced savings against
Recent. Show how much newly reached and lost records contribute
to the change relative to each full single.

## Before admission

Bind F553 and its source dependencies. Repeat document and fit
exclusions, pilot gain of at least .02 and worse on rotated
records, F548 scores, F549 address and causal controls. Reproduce
F553 Found choices, summary metrics and at least 64 Shared trials
per search across banks. Recover both full searches on at least
32 queries per bank. Verify posting and beam limits, duplicates,
empty postings, permutation, damage and scoring on fixtures.
Stop on setup failures. Rebuild the searches and forecasts in a
fresh process. Independently audit search, candidate ranking,
probabilities, resampling, work and decisions on CPU. No tuning.
