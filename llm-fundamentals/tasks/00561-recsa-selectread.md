# F573 · When does a second reading earn its cost?

[F565](../00565-recsa-mixcost/README.md) found the reader took
64 of Mix's 116 milliseconds per 128 questions. Test whether the
margin between the two winners of [F548](../00548-recsa-admitted/README.md)'s
frozen Found comparison can tell us when to skip the second
passage-conditioned forecast. Compare with simply keeping the first.
No training or closed exam.

## Hold the retrieval path fixed

Replay [F555](../00555-recsa-blendlist/README.md)'s Mix outputs
and recover all 16 candidates, scores, choices and pair inputs
from the frozen F565 and F542 archives. Each question has 96
visible subwords after a 128-subword passage and a 96-subword gap.
Forecast the next 32 subwords, revealing earlier true outcomes.
Resumption is given. Each of 3,072 questions goes to two
49,152-passage banks. Only one has the source. No availability
labels, true address or unobserved future outcomes enter the policy.

* **Both** uses F546 Shared as in F555. **First** always runs
  only the winning passage alongside Recent, with F546's
  duplicate-input correction for a single candidate. This
  charges one older reader call. Duplicate its observed scores
  for the frozen comparator and remove its extra share.
* **Gap** is primary. Read just the first when its Found score
  exceeds the second by more than the natural logarithm of three.
  Otherwise read both. Use raw pre-softmax scores.
* **Half** is a separate batch policy. In each group of 64
  independent requests read both on the 32 smallest margins.
  Prefer earlier rows on ties. This assumes concurrent prompts.
  Gap and First need no other queries to decide.
* **RandomGap** and **RandomHalf** independently reassign each
  conditional policy's second calls within its group of 64,
  preserving exact count and padding. Use one fixed random order
  per bank and group for both controls, seed 5731. No labels.
  Also report expected random assignment by averaging all
  possible assignments within each group using First and Both.

## Charge actual work

Use consecutive groups of 64 in F542 order within each bank.
Every policy runs Recent and the first candidate in full.
Compact the requested second candidates into 32-row batches,
padding the last with duplicates of a requested item. If none
were requested, skip the second call entirely. Count actual
hidden rows and projected rows with F546 meters for every policy,
including all padding. Report logical calls, padded calls and
equivalent counts for groups of 32 and 128 from the same decisions.
Changing group size for accounting does not change the Half rule.
Do not claim wall-clock speed or any savings in retrieval and
ranking. Those stages still process every question.

## Decisions

For **Gap versus Both** require at least 95% of balanced savings
over Recent and a positive lower bound on the margin above 90%.
Allow at most .001 extra bits per missing-source target, with upper
bound below .002, and at most two percentage points more harmed
missing continuations. Require at least 15% less work in **both**
metered hidden and vocabulary rows. Apply the same requirements
separately to Half and First. For conditional policies report
whether selection helps beyond the exact expected matched random
assignment. Require a positive lower bound over this assignment
to claim a routing advantage. Report measured random controls,
First and Both separately. A point miss is negative. A missed
bound alone is inconclusive. Use paired whole streams, 12 per
shard, 128 stories per stream, 5,000 bootstrap draws with F549
seed 5491. Report savings with and without the source, coverage
of the first and second slots and the effect of dropping a true
second-slot source.

## Verification

Before admission reproduce Both and First on 64 actual questions
in each bank. Check the causal readout, changed unused passage
and later outcomes, rank ties, reassignment and meter counts
for 0, 1, 32 and 33 second calls. Require full Both costs within
2 × 10⁻¹¹ bits of the archive. Verify every policy against the
corresponding First or Both prices at the same tolerance and
check the physical counters. Repeat with fresh models and audit
scores, selection, weights, per-target mixture prices, paired
statistics and accounting independently on CPU.
