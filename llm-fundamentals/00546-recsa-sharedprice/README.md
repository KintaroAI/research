# F546 · Reusing visible words halved reader time

**Forecast, missing-source and timing checks passed.**
[Plan](../tasks/00534-recsa-sharedprice.md) · [Checks](../tasks/00534-recsa-sharedprice.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00546/001_sharedprice/verified.json)
· [Timings](/home/user/data/research/llm-fundamentals/exp_00546/001_sharedprice/timings.json)
· [Reader](../dev/recsa_sharedprice_read.py) · [Audit](../dev/audit546.py)
· Source `dc706421` · `exp/00546`

Using each passage's forecast pass to check its fit to the prompt
reduced reader time by **50.91%**. It also improved average predictions
by **.000486 bits per subword** [.000288, .000683]. The complete
system took **5.53% less time**. Looking up the passages took about 1,231 of 1,297 milliseconds per 128 questions.
The main cost is now the Python search implementation.

On average Shared saved .021883 bits per subword over Recent, which
cost 2.411333. Its largest savings were on stories where the earlier
passage was available. The mean still hides many small losses.
**2,046 of 3,072 missing-source trials got worse** than Recent,
two fewer than the original reader. Loss on the worst such trial
rose from 1.87 to 1.91 bits over 32 answers.

## Decision against the exact three-view reader

| Check | Required | Observed |
|---|---|---|
| Retain present savings | ≥95%, lower bound above 90% | 102.31%, margin over 90% of .004527 [.004063, .005015] |
| Retain balanced savings | ≥95%, lower bound above 90% | 102.27%, margin over 90% of .002626 [.002342, .002919] |
| Advantage over exchanging older weights | Positive including lower bound | .016238 [.014900, .017610] |
| Extra missing cost | ≤.001, upper bound below .002 | −.000121 [−.000319, .000077] |
| Change in fraction harmed when missing | At most +2 percentage points | −.065 points [−.586, .456] |
| Median paired reader time ratio | ≤.85 | .491 |
| Median paired total time ratio | Below 1 | .945, faster in all eight rounds |

## Why the change can affect accuracy

The original rule priced each passage using only its **last 64**
subwords. Shared used **all 128**. Both ultimately predicted from
the same full passage. Their three per-view forecasts were identical
on every answer. The weight allocated to each forecast changed.
Swapping the two older weights erased most of Shared's benefit.

Scoring and predicting with just the last 64, called Tail, kept
72.20% of the original gain. Using those scores on full forecasts
restored 99.96%. Shared improved on that control by another .000494
[.000297, .000691]. This suggests a useful distinction. Most of the
benefit of a longer passage came when forecasting. The additional
benefit from scoring with that full passage was smaller.

## One passage can do two jobs

Suppose the reader has two candidates for an earlier passage.
Before trusting either one, it can ask how well that passage
predicted the words already visible in the prompt. A better fit
can raise that passage's initial share of the forecast. In
[F531](../00531-recsa-stream/README.md) these checks required
separate passes through the language model.

**Shared** runs three causal views. One sees only the recent
96-subword prompt. Each of the others also sees one complete
128-subword passage. Each view builds its hidden states once
for the prompt and the next 31 observed answers. Use the states
immediately preceding each visible subword to measure its cost.
The states immediately preceding each of the 32 answers give
the next-subword predictions. The initial weights see only the
prompt costs and key similarities. Changing all answers must
leave those weights unchanged.

For each passage, [F524](../00524-recsa-utility/README.md)'s frozen
1,601-parameter scorer gets six blocks of 16 prompt costs,
comparisons with the rival passage and the last 64 prompt costs
from Recent. It sets the three initial weights, with at least
.25 on Recent. After each true answer, multiply each weight by
that view's probability of the answer and normalize. Reset for
each question.

| Reader | Input and decision |
|---|---|
| Recent | Prompt only |
| Three | Check both passages using their last 64 subwords in separate passes. Use all three forecasts with full passages |
| Two | Same checks as Three. Give all older weight to the preferred passage |
| Quick | Same forecasts as Three with F531's approximate 413-position visible check |
| Shared | Use both full passages for checks and forecasts in a single pass per view |
| Tail | Shared using only the last 64 subwords per passage throughout |
| Cosine | Pick the higher cosine, then use only that full passage alongside Recent |
| Pointer | [F544](../00544-recsa-pointer/README.md)'s selected 65,923-parameter copy head and Recent |

Cosine duplicates its selected features to zero out the comparisons
in the frozen scorer. It normalizes over a single copy and Recent.
Pointer uses both passages as copy slots, summing probabilities at
all slots that match the answer. Its checkpoint was selected at
step 4,096 on F544 validation. The timed task scores targets and
does not require a full-vocabulary top choice.

Two offline controls isolate the contributions. Exchange swaps just
the two older weights assigned by Shared. TailPrior uses Tail's
weights with the full forecasts. Neither control adds a timed reader.

## Data and scoring

Reuse [F478](../00478-subword-lexbank/README.md)'s open RareKeys
questions and two banks of 49,152 passages. Each story starts with a
128-subword passage, skips 96, supplies 96 and scores the following
32, conditioned on preceding true answers. One bank contains the
source and the other lacks it. The banks differ by a group of
passages. Both searches return a literal match and a second passage
selected by key score from the next 15 lexical candidates.

Each reader sees 3,072 paired questions. Larger savings mean fewer
bits per predicted subword against Recent. Balanced gives equal
weight to present and missing trials. Harmed counts trials where
the 32 answers cost more than Recent. First is the savings on the
first answer alone. Retained is the ratio of balanced savings to
Three. Intervals use 5,000 paired story bootstrap draws within
source shard, seed 5462.

## Forecasts

| Reader | Present | Missing | Balanced | Retained | First present | First missing | Harmed present | Harmed missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | 0.000000 | 0.000000 | 0.000000 | 0.00% | 0.000000 | 0.000000 | 0 | 0 |
| Three | 0.036760 | 0.006035 | 0.021398 | 100.00% | 0.048710 | 0.010172 | 1,620 | 2,048 |
| Two | 0.035207 | 0.004621 | 0.019914 | 93.06% | 0.048149 | 0.008310 | 1,722 | 2,192 |
| Quick | 0.036757 | 0.006033 | 0.021395 | 99.99% | 0.048599 | 0.010153 | 1,621 | 2,049 |
| Shared | 0.037611 | 0.006156 | 0.021883 | 102.27% | 0.049206 | 0.009761 | 1,623 | 2,046 |
| Tail | 0.025187 | 0.005710 | 0.015448 | 72.20% | 0.037250 | 0.009522 | 1,635 | 1,919 |
| Cosine | 0.030434 | 0.004167 | 0.017300 | 80.85% | 0.034951 | 0.006056 | 1,816 | 2,232 |
| Pointer | 0.023123 | 0.006334 | 0.014728 | 68.83% | 0.021109 | 0.000233 | 1,850 | 2,160 |
| Exchange | 0.008083 | 0.003209 | 0.005646 | 26.38% | -0.006700 | 0.006390 | 2,027 | 2,122 |
| TailPrior | 0.036750 | 0.006029 | 0.021389 | 99.96% | 0.048638 | 0.010157 | 1,621 | 2,049 |

Loss sums only the trials made worse by reading, in bits over
whole continuations. Worst is the largest such increase. The last
column compares **balanced savings** in bits per subword.

| Reader | Total lost present | Worst present | Total lost missing | Worst missing | Shared minus reader [95% interval] |
|---|---:|---:|---:|---:|---:|
| Three | 615.65 | 1.95 | 648.69 | 1.87 | 0.000486 [0.000288, 0.000683] |
| Two | 679.59 | 1.95 | 729.49 | 1.87 | 0.001970 [0.001407, 0.002570] |
| Quick | 615.67 | 1.95 | 648.83 | 1.87 | 0.000488 [0.000289, 0.000686] |
| Shared | 624.31 | 1.94 | 624.34 | 1.91 | — |
| Tail | 592.93 | 1.98 | 544.45 | 1.89 | 0.006435 [0.005365, 0.007489] |
| Cosine | 385.31 | 1.87 | 312.03 | 1.82 | 0.004583 [0.003635, 0.005586] |
| Pointer | 671.98 | 3.66 | 781.89 | 4.17 | 0.007155 [0.004470, 0.009787] |
| Exchange | 1183.44 | 2.00 | 709.90 | 2.00 | 0.016238 [0.014900, 0.017610] |
| TailPrior | 615.66 | 1.96 | 648.78 | 1.87 | 0.000494 [0.000297, 0.000691] |

The following are absolute changes versus Three. Prompt cost is
the price per visible subword in an older view. Recent weight is its
initial mixture share. Preferred counts changes of the more heavily
weighted older passage out of 6,144 trials.

| Reader | Prompt cost mean | Prompt cost max | Recent weight mean | Recent weight max | Preferred changed |
|---|---:|---:|---:|---:|---:|
| Quick | 0.005903 | 0.33034 | 0.002300 | 0.03563 | 33 |
| Shared | 0.318774 | 19.69415 | 0.043342 | 0.46821 | 732 |
| Tail | 0.017725 | 0.33705 | 0.003354 | 0.07121 | 37 |

## Time

Time is in milliseconds for the same 128 queries, sampled without
replacement, 64 per bank with seed 5461. Numbers in brackets give
the range over eight rounds after warmup. We used 32-row reader batches
and rotated the order of the eight methods. The RTX 4090 was reserved
throughout timing. We checked for other compute users before and after
every round and verified each timed answer cost against offline replay.

Except for Recent, each measurement includes live F370 query encoding,
the capped posting search, reranking, gathering and cosine scores.
Reader time starts after retrieval. Total includes search and reader
work, with synchronized transfers. Ratios are medians of paired
times relative to Three. Faster counts rounds beating Three on
total time. Positions are inputs to F258 per query. Vocabulary
counts hidden states projected onto its 10,000 text IDs per query.
Both counts include the work to price visible subwords.

Times exclude loading and index creation. These results concern batched
scoring at a supplied interruption, using a Python posting index.
They do not measure latency during incremental generation.

| Reader | Positions | Vocabulary | Reader ms | Reader ratio | Search ms | Total ms | Total ratio | Faster rounds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | 127 | 32 | 14.5 [14.3, 14.7] | 0.107 | 0.0 | 14.5 [14.3, 14.7] | 0.011 | 8 |
| Three | 1,367 | 352 | 135.7 [134.9, 137.2] | 1.000 | 1229.2 | 1364.9 [1351.1, 1400.2] | 1.000 | 0 |
| Two | 1,112 | 320 | 121.5 [118.0, 124.8] | 0.895 | 1227.7 | 1348.6 [1342.9, 1371.6] | 0.987 | 6 |
| Quick | 1,050 | 352 | 98.8 [97.2, 102.8] | 0.727 | 1231.4 | 1332.0 [1318.6, 1340.1] | 0.974 | 8 |
| Shared | 637 | 352 | 66.7 [66.1, 67.4] | 0.491 | 1230.6 | 1297.0 [1268.7, 1308.9] | 0.945 | 8 |
| Tail | 509 | 352 | 65.6 [65.3, 66.2] | 0.485 | 1226.4 | 1292.1 [1278.7, 1309.8] | 0.943 | 8 |
| Cosine | 382 | 224 | 45.8 [45.0, 46.5] | 0.337 | 1233.1 | 1278.6 [1269.9, 1303.8] | 0.935 | 8 |
| Pointer | 127 | 32 | 20.8 [20.4, 21.2] | 0.152 | 1225.7 | 1246.3 [1233.0, 1282.4] | 0.913 | 8 |

Shared used 67.33% of Quick's reader time and 97.48% of its
total time. The original exact and shared readers both projected
352 subwords. They differed in how often they recomputed the
same hidden states and how much passage context those states had.

Pointer required only 20.8 ms downstream. Shared took 3.21 times
as long there, yet only 1.039 times as long overall. Shared saved
.007155 more bits per predicted subword [.004470, .009787].
Cosine was also cheap downstream and gave up .004583 [.003635,
.005586] versus Shared. Whichever downstream option is chosen,
all of these implementations still take much longer than Recent.

## Verification and limits

Use the [Makefile](Makefile) in this directory with a clean `OUT`,
the pinned archives under `DATA` and a dedicated 4090. Run
`make test preflight`, check [admission](../tasks/00534-recsa-sharedprice.json)
and run `make run verify`. All weights stayed frozen and the closed
exam remained sealed.

Supplying the correct passage saved .109490 bits per subword on
these stories, above the required .02. Live search reproduced the
128 timing queries. The 64 pilot trials covered both banks,
mutations of future answers, suffixes and visible words, reversal
of the candidate order and damage to just the first 64 subwords
of each stored passage. Changing the hidden answers left the
initial checks and weights unchanged. Altering the earlier half
changed Shared's checks while the short checks stayed fixed.
Counters measured the actual number of hidden positions and
vocabulary projections in both qualification and full replay.

Across all trials the archived predictions matched, including
Pointer's probability of each answer to numerical tolerance.
A fresh process reproduced the decisions, work counts, forecasts
and statistics. The independent CPU audit reconstructed the
mixture priors and prefix probabilities from the saved visible
prices and per-view costs, checked Pointer against F544, and
verified paired intervals, work and timing arithmetic. The
verification reuses the original timing observations.

**Next** repeat the frozen comparison on [F542](../00542-recsa-calibration/README.md)'s
separate story streams. If the result holds, preserve the exact
candidate lists while optimizing retrieval. Include index memory
and build cost in addition to live time. These reused questions
alone do not establish transfer to another corpus or bank size.
