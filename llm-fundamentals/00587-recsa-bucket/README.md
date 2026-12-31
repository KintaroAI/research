# F587 · A hard budget on every prefix of the mixed workload

[Plan](../tasks/00575-recsa-bucket.md) · [Checks](../tasks/00575-recsa-bucket.json)
· [Runner](../dev/recsa_bucket.py) · [Policy](../dev/recsa_bucket_policy.py)
· [Tests](../dev/test_recsa_bucket.py) · [CPU audit](../dev/audit587.py)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00587/001_bucket/verified.json)
· Source `48ffef04` · Tag `exp/00587`

**Passed at one return per 16 jobs.** Saving unused credit for up to eight future lookups kept
**86.15%** of the original gain from access to the displaced passage.
It spent **21.89%** of Original's permissions across the workload and
stayed inside the quarter limit even midway through a job.
When half the jobs involved returns, it kept **70.57%**. When every
job involved a return, it kept **54.39%**. Both missed the 80% target.

The reserve allowed calls to cluster around returns. At one
return per 16 jobs the allocator spent 51.32% of permissions on jobs
with returns and 19.40% of permissions on intact jobs. It had no job labels.
Reducing the reserve to one call kept only 43.24% of the benefit. Blindly
taking every fourth permission spent more than the eight-call reserve
and kept just 25.25%. Even when every job involved a return and both
schedules spent exactly 5,431 calls, the eight-call reserve retained
54.39% against Blind's 23.92%.

## How much predictive value survived?

The reference is the original rule's **0.022583 [0.020313, 0.024937]**
bits saved per returning subword after subtracting savings with the
source missing. At one return in 16, Bucket's gain was 0.020188
[0.018310, 0.022219] with the source and 0.000733 [0.000462, 0.001035]
without it. Every interval in this report is a paired 95% interval.
Detect met the predictive criteria but exceeded the budget on some
prefixes at every cadence.

| Return rate | Rule | Interrupted | Removed | Net [95% interval] | Retained | Margin over 80% [95% interval] | Result |
|---|---|---:|---:|---:|---:|---:|---|
| 1/16 | Bucket | 0.020188 | 0.000733 | 0.019455 [0.017559, 0.021506] | 86.15% | 0.001388 [0.000560, 0.002178] | success |
| 1/16 | Single | 0.010338 | 0.000574 | 0.009764 [0.008394, 0.011242] | 43.24% | −0.008302 [−0.010044, −0.006641] | negative |
| 1/16 | Blind | 0.005849 | 0.000146 | 0.005703 [0.004756, 0.006701] | 25.25% | −0.012364 [−0.013990, −0.010802] | negative |
| 1/16 | Detect | 0.020849 | 0.000736 | 0.020113 [0.018183, 0.022201] | 89.06% | 0.002046 [0.001296, 0.002763] | negative |
| 1/2 | Bucket | 0.016687 | 0.000750 | 0.015937 [0.014232, 0.017896] | 70.57% | −0.002130 [−0.003212, −0.001155] | negative |
| 1/2 | Single | 0.010317 | 0.000597 | 0.009720 [0.008364, 0.011182] | 43.04% | −0.008347 [−0.010111, −0.006697] | negative |
| 1/2 | Blind | 0.006134 | 0.000055 | 0.006079 [0.005080, 0.007117] | 26.92% | −0.011988 [−0.013398, −0.010663] | negative |
| 1/2 | Detect | 0.020849 | 0.000736 | 0.020113 [0.018183, 0.022201] | 89.06% | 0.002046 [0.001296, 0.002763] | negative |
| 1/1 | Bucket | 0.012954 | 0.000671 | 0.012282 [0.010721, 0.013966] | 54.39% | −0.005784 [−0.007052, −0.004551] | negative |
| 1/1 | Single | 0.009740 | 0.000482 | 0.009258 [0.007915, 0.010678] | 41.00% | −0.008808 [−0.010471, −0.007272] | negative |
| 1/1 | Blind | 0.005737 | 0.000336 | 0.005401 [0.004224, 0.006693] | 23.92% | −0.012666 [−0.014285, −0.011084] | negative |
| 1/1 | Detect | 0.020849 | 0.000736 | 0.020113 [0.018183, 0.022201] | 89.06% | 0.002046 [0.001296, 0.002763] | negative |

## Where the budget went

The totals combine all offsets for a given cadence. Calls on returns
cover the entire 512-step returning jobs across those offsets. Removed
gave exactly the same schedule. Counts include intact jobs in the
overall budget even though quality is scored only on the returning
positions.

| Return rate | Rule | Calls / permissions | Share | Calls on returns | Every prefix |
|---|---|---:|---:|---:|---|
| 1/16 | Bucket | 60,881 / 278,059 | 21.89% | 11,148 | Yes |
| 1/16 | Single | 34,324 / 278,059 | 12.34% | 4,205 | Yes |
| 1/16 | Blind | 69,510 / 278,059 | 25.00% | 5,430 | Yes |
| 1/16 | Detect | 64,380 / 278,059 | 23.15% | 12,630 | No |
| 1/2 | Bucket | 9,691 / 38,813 | 24.97% | 7,206 | Yes |
| 1/2 | Single | 6,129 / 38,813 | 15.79% | 4,201 | Yes |
| 1/2 | Blind | 9,703 / 38,813 | 25.00% | 5,427 | Yes |
| 1/2 | Detect | 16,080 / 38,813 | 41.43% | 12,630 | No |
| 1/1 | Bucket | 5,431 / 21,724 | 25.00% | 5,431 | Yes |
| 1/1 | Single | 4,157 / 21,724 | 19.14% | 4,157 | Yes |
| 1/1 | Blind | 5,431 / 21,724 | 25.00% | 5,431 | Yes |
| 1/1 | Detect | 12,630 / 21,724 | 58.14% | 12,630 | No |

The observed demand explains the stress test. On 2,304 intact jobs,
Detect requested 3,450 of 17,089 permissions, leaving 822.25 credits
under a quarter budget. On as many returning jobs, it requested
12,630 of 21,724 permissions, exceeding that budget by 7,199 calls.
A weighted average of those counts exhausts the budget at about
**10.25% returning jobs**. That is the mean demand crossover on these
data. Even below it the reserve can empty during a burst. It gives no
threshold for prediction quality.

This limits the number of learned lookups only. We replay stored outcomes
from F584, including forecasts that a deployed system could skip.
Local scoring, exact phrase search and keeping long histories still
cost work. This study estimates no wall time or end-to-end speedup.
It cannot establish the effect of restricting calls on intact quality.
A useful next test would reserve scarce credit for stronger alarms
when returns cluster, with the same prefix cap and a matched test of
intact quality.

## How to limit every prefix

[Original](../00579-recsa-permute/README.md) permits a lookup based on
earlier local prediction costs. [Detect](../00582-recsa-changeprice/README.md)
requests a subset based on a local evidence threshold or a frozen classifier.
Both see only costs already observed. Neither needs a previous lookup result.

**Bucket** begins empty. Add one quarter of a call for each Original
permission, including the current one. Clip the balance at eight calls.
If Detect requests a lookup and a full credit is available, spend it.
Discard overflow. **Single** clips at one call. **Blind** takes every
fourth permission, ignoring Detect. **Detect** alone is the uncapped control.

After any prefix with A permissions, C issued calls and D discarded
quarter credits, the remaining balance in quarter credits is
`A − 4C − D ≥ 0`. Since D is nonnegative, C never exceeds
`floor(A / 4)`. This allows consecutive calls after quiet periods.
It gives no guarantee for an arbitrary interval starting with a positive
balance or for an individual job. Blind also satisfies the prefix bound
because its count is exactly `floor(A / 4)`.

## What the estimates mean

Reuse all 2,304 [F584](../00584-recsa-transfergate/README.md)
jobs in order. Each predicts 512 subwords with 16 potential lookups
spaced 32 predictions apart. The forecasts reset between jobs. Only
the budget carries forward. For a return every n jobs, run all n
offsets separately from zero credit. Every position returns exactly
once across offsets. The allocator sees two flags at a time, with
no job type, return offset, cadence or future count.

* **Intact** keeps F584's open TinyStories text. **Interrupted** moves
  the preceding 128 subwords 4,096 positions back. **Removed** substitutes
  128 earlier subwords at the distant position while keeping the same local
  history. The first 128 returning subwords are scored, including those
  before the alarm can respond. All 512 steps count against the budget.
* Replay all 512 predictions of every returning job under its actual
  schedule. Denied lookups revert to the adaptive local forecast.
  Update the nested weights after each observed token, including on
  skipped calls. **Never** disables learned lookups while retaining long
  exact continuation votes and the protected local mixture.
* Gains are bits saved per target relative to Never. **Net** subtracts
  the same savings on Removed. Require raw and net gains of at least
  .005, positive Original net benefit, at least 80% of that benefit
  and prefix compliance. Require positive paired lower limits for the
  gains and reference and a nonnegative lower limit for the retention
  margin. A point miss fails. An interval-only miss is inconclusive.
* Intervals use 5,000 paired circular block draws of 36 blocks of 64
  returning positions, seed 5792. They condition on realized schedules.
  The offsets and periods repeat the same evidence. They add no new
  examples. Adjacent jobs have overlapping histories, and edited text
  can cross sentence boundaries. The jobs do not form one continuous
  edited document.

## Checks and reproduction

Preflight matched all three F584 archives and 2,304 return positions.
Reconstructing permissions from visible costs gave the exact Original
and Detect flags. The Original, Detect and Never prices matched exactly,
even when unread blocks had invalid prices in the Detect replay.
Eleven budget cases and seven criterion cases covered future changes,
overflow, gaps without permissions, cold starts and signed thresholds.

Use the [Makefile](Makefile) on CPU with the F582 and F584 archives
under `DATA`, a C++ compiler and a fresh `OUT`. Run `make test preflight`,
inspect the checks, then `make run verify`. The fresh process reproduced
the arrays and scores. An independent implementation computed credits
from the ranks of requests, reconstructed the forecast prices from
cumulative probabilities and checked prefix compliance, retained gains,
intervals and decisions. Both development suites passed.
