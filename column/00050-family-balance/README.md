# c/00050 · Does balancing practice explain the gain from disagreement?

**Complete · 2026-12-27** · Source `c/00050` (`a0593db6`) · [Plan](../tasks/00041-family-balance.md) · [Selector](../dev/family_balance.py) · [Controls](../dev/practice_selection.py) · [Reproduce](Makefile)

**Balancing practice helped, and choosing where explanations disagreed
helped more.** At 32 and 64 useful observations on both logs, Novelty
beat Random and lost to Disagreement on mean forecast error. Novelty
visited all seven available families in its first seven queries. That
coverage alone could not reproduce the gain from Disagreement.

[Interactive comparison](/home/user/data/research/column/exp_00050/001_balance/comparison.html) · [Scores](/home/user/data/research/column/exp_00050/001_balance/summary.json) · [Query sequences](/home/user/data/research/column/exp_00050/001_balance/evidence.json) · [Coverage](/home/user/data/research/column/exp_00050/coverage.log) · [Verification](/home/user/data/research/column/exp_00050/verify.log)

## The question

In [C49](../00049-practice-selection/README.md), a learner that chose
examples where its explanations disagreed also saw more patterns.
Could we get the same benefit just by keeping a count for each pattern?

Consider seed 0, shuffle 49000 in the viewer. All three policies start
with `BAAAABABAAAAAB`. On their second question Random stays in the
most common family. Novelty takes `ABABBAAAABABAB`, the first usable
member of another family. Disagreement chooses `BABAAABAABBABA`, where
its competing explanations give more widely separated probabilities.

### What counts as a family

A string of moves has two legal readings. For each word in the
dictionary `AB BA AAA AAB BAB`, count how many times it occurs in
the second reading and subtract its count in the first. Proportional
differences and their reversals belong to one family. For example,
`1,-1,0,0,0` and `2,-2,0,0,0` belong together. The simulator uses
the number of `BAB` groups. When the counts tie, either reading is
equally likely. Otherwise a preceding event order favors one reading
with probability 75%. The two logs reverse which reading it favors.

We kept [C47](../00047-ambiguous-context/README.md)'s two logs of 429
practice strings each. Each has 14 moves and a requested edit. Using
the frozen [C44](../00044-variable-count/README.md) Infer operations
at 1,278 trials, the learner can check whether the edit produces
different boards under the two readings. Only then can one match bit
reveal which reading worked. This left 273 and 269 usable candidates.

### What changed

- **Random** asks about the next usable item in the shuffle.
- **Disagreement** asks where the six explanations have the largest
  variance in predicted probabilities, weighted by their current
  probabilities given the answers so far.
- **Novelty** asks about the least sampled family with examples left.
  It can prepare the entire sequence in advance. Take each family's
  first usable example in shuffle order, then each family's second
  example in shuffle order, and so on. Exhausted families drop out.

All three use the same shuffle to resolve ties and sample without
replacement. Only after selection do they see the earlier event
order, logged exploratory choice and match bit. All three update the
same [C48 estimator](../dev/cue_reliability.py), which considers one
explanation per word plus a sixth predicting even odds. No new
experience was collected.

## Primary comparison

We froze forecasts before seeing each test edit. We scored the same
839 longer strings as C49. Both readings passed 9,404 equivalent edits.
For the other 12,685 edits we averaged squared probability error for
reading 2 over eight equally likely cases. The resulting Brier score
is lower for better forecasts. Even odds score 0.25000 and the true
probabilities score 0.20479.

Each row averages 32 paired permutations of one log, numbered 49000
through 49031. The two right columns count Novelty wins, ties and
losses on those shuffles. They measure sensitivity to presentation
order. There are only two distinct logs.

| Seed | Bits | Random | Disagreement | Novelty | vs Random | vs Disagreement |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0.22936 | 0.22787 | 0.23568 | 11/0/21 | 10/0/22 |
| 0 | 16 | 0.22674 | 0.21772 | 0.22474 | 19/0/13 | 4/0/28 |
| 0 | 32 | 0.22356 | **0.21642** | 0.21985 | 19/0/13 | 11/0/21 |
| 0 | 64 | 0.21320 | **0.20996** | 0.21240 | 18/0/14 | 11/0/21 |
| 1 | 8 | 0.23092 | 0.22700 | 0.24199 | 10/0/22 | 7/0/25 |
| 1 | 16 | 0.23372 | 0.22932 | 0.23003 | 18/0/14 | 16/0/16 |
| 1 | 32 | 0.22467 | **0.21931** | 0.22362 | 16/0/16 | 14/0/18 |
| 1 | 64 | 0.22015 | **0.21461** | 0.21739 | 21/0/11 | 10/2/20 |

At eight bits Novelty was worst on both logs. It beat Random in
all four planned later comparisons, although seed 1 at 32 split
the shuffles evenly. At 32 Novelty lost to 64 Random on both logs.
We cannot claim a halving of feedback.

At 64 bits all three beat their own Fixed control, which pools
votes after reversing YX and predicts the majority direction with
75% confidence. Fixed scored 0.22208 in all six cases. Below, the
informative column gives the mean probability of the favored reading
on 9,176 conflicts. The neutral column gives the larger probability
on the 3,509 conflicts where both readings were equally likely.

| Seed | Policy | Informative Brier | Neutral Brier | Informative, target 75% | Neutral, target 50% | Weight on BAB |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Random | 0.19770 | 0.25372 | 68.95% | 54.63% | 50.96% |
| 0 | Disagreement | 0.19443 | 0.25059 | 68.89% | 51.86% | 69.75% |
| 0 | Novelty | 0.19755 | 0.25124 | 67.37% | 52.56% | 60.80% |
| 1 | Random | 0.20741 | 0.25347 | 63.24% | 54.12% | 29.73% |
| 1 | Disagreement | 0.20059 | 0.25127 | 64.32% | 52.66% | 54.68% |
| 1 | Novelty | 0.20333 | 0.25417 | 63.36% | 55.11% | 42.02% |

Novelty put the two confidence measures on opposite sides of 62.5%
on both logs. It failed the replacement criterion because Disagreement
had lower mean Brier at both later budgets on both logs.

## Where the queries went

The most common family (`1,2,0,-1,-1`) supplied 172 and 174 usable
items. The neutral family (`1,-1,0,0,0`) supplied 68 and 64. The other
five families together supplied only 33 and 31. Two of those had just
one usable example each and never occurred in testing. We included
them because learners do not know the test distribution.

Each cell below gives the mean query counts for **common / neutral /
other five**. For each shuffle, count the corresponding families in
the first 32 or 64 IDs of each unrestricted trajectory, then average.

| Seed | Bits | Random | Disagreement | Novelty |
|---:|---:|---|---|---|
| 0 | 32 | 20.09 / 8.13 / 3.78 | 9.63 / 3.78 / 18.59 | 6 / 6 / 20 |
| 1 | 32 | 20.28 / 8.13 / 3.59 | 6.56 / 6.47 / 18.97 | 6 / 6 / 20 |
| 0 | 64 | 39.81 / 16.56 / 7.63 | 23.50 / 16.78 / 23.72 | 16 / 16 / 32 |
| 1 | 64 | 40.53 / 16.47 / 7.00 | 16.13 / 18.97 / 28.91 | 17 / 16 / 31 |

Novelty spent about half its 64 queries on the five rarer families.
It visited more families than Disagreement, which averaged 6.47 and
6.72 at 64. Both policies reached all five families shared by
practice and test in every shuffle at 64. Disagreement still made
better forecasts. The two policies
also differ in which families they revisit and how often. We have yet
to isolate the effect of adapting to feedback from the effect of a
different allocation of queries.

Both policies screened all 429 candidates once. Novelty assigned each
usable item a position within its family, requiring 273 or 269 count
increments, and grouped items by that position. It used no forecast
for selection. At 64 Disagreement averaged 383.28 and 377.88 variance
calculations, sharing each calculation across identical count
differences. Random screened 103.50 and 102.69 candidates on average.
The harness shared precomputed eligibility. These are logical counts
per fit, with no timing comparison.

## When an entire family is unavailable

For each of seven test families we removed its practice examples
before choosing queries and started all three policies afresh. Each
test string contributed only to its own exclusion. Each fit used its
own budget. Novelty and Disagreement screened an average of 368
candidates per fit. Count differences can be unfamiliar even when
their signs are familiar to the predictor.

| Seed | Bits | Random | Disagreement | Novelty | vs Random | vs Disagreement |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0.23982 | 0.23099 | 0.23868 | 14/0/18 | 10/0/22 |
| 0 | 16 | 0.23906 | 0.22654 | 0.22705 | 23/0/9 | 15/0/17 |
| 0 | 32 | 0.23421 | **0.22235** | 0.22611 | 23/0/9 | 8/0/24 |
| 0 | 64 | 0.22834 | **0.22149** | 0.22321 | 21/0/11 | 10/0/22 |
| 1 | 8 | 0.24150 | 0.23357 | 0.25616 | 4/0/28 | 6/0/26 |
| 1 | 16 | 0.24000 | 0.22000 | 0.23849 | 17/0/15 | 0/0/32 |
| 1 | 32 | 0.23477 | **0.22317** | 0.23007 | 20/0/12 | 7/0/25 |
| 1 | 64 | 0.22928 | 0.22748 | **0.22722** | 18/0/14 | 21/0/11 |

Novelty again beat Random in all four later comparisons. Disagreement
won three of four against Novelty. With the planned criterion this
leaves their relative performance on excluded families unresolved.
On seed 1 at 64 both lost to their own Fixed control (0.22668).

When neutral examples were unavailable, both selection policies made
worse neutral forecasts than Random at 32 and 64 on both logs. At 64
Novelty gave 59.83% and 56.83% confidence versus Random's 57.27% and
53.78%. Better coverage of the remaining families cannot make up for
the missing distinction between `BA` and `BAB` in [C48](../00048-cue-reliability/README.md).

## Verification and next test

We used CPU Python 3.12.3. Run `make test verify` against the archive
or `make run verify OUT=/tmp/c50-fresh` with a new output directory
and the C44 and C47 archives under `~/data/research/column/`.
All 14 [focused tests](/home/user/data/research/column/exp_00050/test.log)
passed. Removing the new policy from the results reproduced both
[C49 archive hashes](/home/user/data/research/column/exp_00050/run.log).
The [independent verifier](../dev/verify_family_balance.py) rebuilt the
outcomes from board geometry and used a direct search for the least
sampled family at every step. It checked 98,304 choices across 1,536
trajectories, the forecasts, costs and exact paired comparisons.
A [fresh run](/home/user/data/research/column/exp_00050/repeat.log)
reproduced both JSON files byte for byte. Rebuilding the final page
from each set of outputs gave identical HTML and checksums.
[Offline browser checks](/home/user/data/research/column/exp_00050/browser.log)
covered six widths, 768 control states and all 32,768 aligned query positions.
The closed exam remained sealed.

**Next proposal.** Is the gain specific to the feedback that *this*
learner received? Give a second selector the same pool and shuffle
but independent simulated answers drawn under the same cue rule.
Use its chosen sequence to train a predictor on the original logged
answers. Compare with ordinary Disagreement, counting the extra
simulated answers separately. This preserves the selector's strategy
while breaking its connection to the predictor's own observations.
