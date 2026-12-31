# F573 · When does a second reading earn its cost?

[Plan](../tasks/00561-recsa-selectread.md) · [Checks](../tasks/00561-recsa-selectread.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00573/001_selectread/verified.json)
· [Per-request evidence](/home/user/data/research/llm-fundamentals/exp_00573/001_selectread/trace.npz)
· [Reader](../dev/recsa_selectread_read.py) · [Runner](../dev/recsa_selectread.py)
· [Statistics](../dev/recsa_selectread_stats.py) · [CPU audit](../dev/audit573.py)
· Source `f3ef95bd` · `exp/00573`

**Negative.** A large lead for the top passage did not reliably
indicate that we could skip the second reading. Gap kept **88.43%**
of Mix's forecast improvement. Limiting the second read to half of
each group kept **90.14%** and saved **20.02%** of hidden positions
and **18.18%** of output projections. Spending the same quota at
random would keep **89.89%** on average.

The second reading was valuable. Always taking only the winner
kept 79.77% of the gains. Neither way of assigning the second
reading reached the 95% quality target or demonstrated an advantage
over random assignment. Keep both when forecast quality matters.

## One decision after ranking

Use [F555](../00555-recsa-blendlist/README.md)'s Mix lists. The tree
and lexical searches alternated to propose 16 distinct candidates.
[F548](../00548-recsa-admitted/README.md)'s frozen Found gave a
score to each. [F565](../00565-recsa-mixcost/README.md) reproduced
those choices through the final forecast. We replay the same rankings.
Retrieval and candidate scoring work remain unchanged.

Each [F542](../00542-recsa-calibration/README.md) story gives a
128-subword earlier passage, a 96-subword gap, a 96-subword visible
prompt and 32 unseen targets. One bank contains the passage and one
doesn't. Each contains 49,152 passages. Other records differ too.
The time of resumption is given. Let the difference between the
highest two raw scores determine whether to read the second passage.
Decide once per continuation before issuing the first prediction.

* **Both** reads the two highest-ranked passages. **First** only
  reads the highest. The recent prompt alone is always a third
  or second source of predictions respectively.
* **Gap** reads both when the lead is at most ln(3). The threshold
  is a heuristic. We did not calibrate it on these stories.
* **Half** gives a second reading to the 32 smallest leads in each
  group of 64 concurrent prompts. Earlier prompts break ties.
* **RandomGap** and **RandomHalf** spend the same number of second
  calls in each group using a random order with seed 5731. The two
  controls share that order. We also average the prediction savings
  over all such assignments, conditional on each group's quota.

Each [F546](../00546-recsa-sharedprice/README.md) read scores the
visible prompt and the ensuing true answers in one causal pass.
The frozen [F524](../00524-recsa-utility/README.md) comparator
uses only visible scores and similarity to initialize mixture weights.
With one passage it receives duplicate scores and similarities.
We undo the duplicate's probability share before predicting. All
subsequent weights update only from previous true answers.

## Where the savings went

Savings are bits per predicted subword over Recent, which used
2.413565. Balanced gives equal weight to the two source conditions.
Retained is the fraction of Both's balanced savings. Harmed counts
missing-source continuations made more costly than Recent out of 3,072.

| Policy | Present | Missing | Balanced | Retained | Harmed |
|---|---:|---:|---:|---:|---:|
| Both | .044610 | .004770 | .024690 | 100% | 2,066 |
| First | .036372 | .003019 | .019696 | 79.77% | 2,227 |
| Gap | .039262 | .004402 | .021832 | 88.43% | 2,136 |
| RandomGap | .039803 | .004225 | .022014 | 89.16% | 2,144 |
| Half | .040263 | .004246 | .022255 | 90.14% | 2,134 |
| RandomHalf | .039955 | .004252 | .022103 | 89.52% | 2,131 |

The source ranked first in 1,133 cases and second in another 186.
The two conditional policies read more second passages in the
missing-source condition. Gap skipped 84 of the 186 true sources
in second place. On those 84 continuations, Gap spent .130084
extra bits per subword, **349.7 bits in total**. These cases alone
accounted for 62.2% of its net loss against Both across all trials.

| Policy | Second calls present | Second calls missing | Second-place sources read | Skipped | Net extra bits on skipped sources |
|---|---:|---:|---:|---:|---:|
| Both | 3,072 | 3,072 | 186 | 0 | 0.0 |
| First | 0 | 0 | 0 | 186 | 544.2 |
| Gap | 1,196 | 1,660 | 102 | 84 | 349.7 |
| RandomGap | 1,421 | 1,435 | 90 | 96 | 317.5 |
| Half | 1,288 | 1,784 | 113 | 73 | 263.4 |
| RandomHalf | 1,533 | 1,539 | 98 | 88 | 299.8 |

Gap read 12 more second-place sources than its random control
and still suffered a larger loss on skipped sources. The value of
reading a source varied. Counting how often we found it was
insufficient to tell us how many bits the reader would save.

## What the mixed batches actually saved

Run each policy in consecutive groups of 64 per bank. Every
prompt costs 382 hidden rows and 224 vocabulary projections
for Recent and the first passage together. Each second read costs
255 more hidden rows and 128 projections. Gather requested
second passages into batches of 32. Duplicate requested rows to
fill the last batch and discard their outputs. Run no second batch
if none were requested. A call here means one requested passage
for one prompt. Each table entry includes both banks.

| Policy | Requested | Padded to | Hidden rows | Saved | Projections | Saved |
|---|---:|---:|---:|---:|---:|---:|
| Both | 6,144 | 6,144 | 3,913,728 | 0% | 2,162,688 | 0% |
| First | 0 | 0 | 2,347,008 | 40.03% | 1,376,256 | 36.36% |
| Gap or RandomGap | 2,856 | 3,680 | 3,285,408 | 16.05% | 1,847,296 | 14.58% |
| Half or RandomHalf | 3,072 | 3,072 | 3,130,368 | 20.02% | 1,769,472 | 18.18% |

Half requested 216 more calls than Gap and performed 608 fewer
after padding. With the same decisions but grouping 32 requests
at a time, all four conditional policies would need 6,144 second
readings after padding. Grouping 128 would require 3,392 for Gap
and 3,072 for Half, also matching their random controls. These two
regroupings are arithmetic checks. Only groups of 64 were executed.
The counts exclude retrieval and reranking. We did not time these
runs or estimate latency or speedup from the counts.

## Decision checks

Use 5,000 paired bootstrap draws with seed 5491. Resample 12
whole 128-story streams in each of two shards with replacement.
Hold the original decisions fixed. Brackets are 95% percentile
intervals. A positive advantage means more savings. Extra costs and
changes in harm are relative to Both.

| Check | First | Gap (primary) | Half |
|---|---:|---:|---:|
| Margin above 90% of balanced savings, lower bound must exceed zero | −.002525 [−.003254, −.001801] | −.000389 [−.000950, .000153] | .000034 [−.000608, .000634] |
| Extra missing cost ≤.001, upper bound below .002 | .001751 [.000892, .002648] | .000368 [−.000073, .000809] | .000523 [.000087, .000970] |
| Change in harmed missing stories ≤2 percentage points | +5.24 | +2.28 | +2.21 |
| Advantage over expected random savings | — | −.000241 [−.000708, .000217] | .000062 [−.000488, .000607] |
| Advantage over the sampled random control | — | −.000182 [−.000897, .000497] | .000151 [−.000617, .000907] |

All three missed the required 95% point retention and the harm
limit. Gap also missed the 15% projection threshold. The expected
random savings were .022074 for Gap's quotas and .022193 for
Half's. Each story contributed its First and Both results with
weights given by the fraction of second reads in its group.
Neither selection advantage had a positive lower bound.

## Checks and scope

Before admission, 64 real prompts per bank reproduced both the
archived Shared forecasts and a separate implementation of the
one-passage path. Changing the unused passage and its similarity
left First unchanged. Changing the last 16 true outcomes left the
prior and first 16 predictions unchanged. Meter counts matched
0, 1, 32 and 33 second requests on both banks. Ties, the threshold
and randomized quotas passed deterministic tests.

A fresh process reproduced every trace. Both and each routed
forecast exactly matched the corresponding two- or one-passage
costs, within the 2 × 10⁻¹¹ allowance. An independent CPU audit
reconstructed both rankings and source conditions from archives,
the learned prior with manual attention, the per-target prices
from cumulative likelihoods, the meters and all paired intervals.
The development suites passed. All models remained frozen. The
closed exam stayed sealed.

Use the [Makefile](Makefile) with a fresh `OUT`, the pinned
archives under `DATA` and an RTX 4090. Run `make test preflight`,
check admission, then `make run verify`.

This is the existing open Mix panel at known resumption times.
It provides no independent corpus replication or evidence for
uninterrupted reading. A next test could use how well the first
passage predicted the visible prompt to estimate the extra value
of the second read. Fit any such rule on disjoint stories, price
all inputs and keep the same random quota control.
