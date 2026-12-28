# c/00053 · How much practice can two predictors choose together?

**Complete · 2026-12-27** · Source `c/00053` (`baafffb0`) · [Plan](../tasks/00044-shared-questions.md) · [Experiment](../dev/shared_questions.py) · [Reproduce](Makefile)

**Independent selection gave the lowest mean forecast error with
the full practice pool.** Sharing the first 56 questions and choosing
the last eight privately reduced distinct question IDs per pair by
10.2%. Each learner still needed 64 answers. The
average error rose by 0.000608 Brier. We could not establish that
this cost was within our 0.0005 tolerance. In the separate transfer
test both ways of sharing met the tolerance.

[Interactive comparison](/home/user/data/research/column/exp_00053/001_shared/comparison.html) · [Aggregate results](/home/user/data/research/column/exp_00053/001_shared/aggregate.json) · [Individual results](/home/user/data/research/column/exp_00053/001_shared/summary.json) · [Trajectories](/home/user/data/research/column/exp_00053/001_shared/evidence.json.gz)

## What the predictors shared

[C52](../00052-fresh-pairs/README.md) found that two learners choosing
their own practice examples requested 77.60 distinct questions for
128 answers on average. Swapping lists raised mean prediction error.
Here the two learners could jointly choose questions using what
each had learned so far. The question was whether they could reduce
the number of distinct requests while keeping forecasts as good.

All three policies started from the same two private, equally
weighted sets of [six explanations](../dev/cue_reliability.py).
Each learner ranked available questions by [disagreement](../dev/practice_selection.py)
among its explanations, measured as the posterior variance of the
predicted probabilities. Each received exactly 64 useful answers
without replacement.

| Policy | Who chose the next question? |
|---|---|
| Independent | Each learner chose its own highest-scoring question. This reproduces C52's two own lists. |
| Shared | The coordinator averaged the two scores for each available question and chose the highest mean for both. |
| Hybrid | Both followed Shared for 56 questions. For the last eight each chose independently from its remaining items. They could still choose the same question. |

The same shuffle broke ties in every arm. Each learner committed
to the next request before either saw the outcome. Each updated
only from its own event order, exploratory choice and match bit.
A common question can indirectly convey information about a partner's
earlier answers. The two learners never pooled answers or model weights.

### Matched experience

We reused C52's 32 independent pairs of answer tables, 16 per fixed
pool. We regenerated every table with the original seeds 52000–52063
and used the same 32 tie-breaking orders 49000–49031 per pair.
This comparison reuses C52's experience, so it cannot independently
confirm the choice of 56 or the tolerance on new tasks.

Each of [C47's](../00047-ambiguous-context/README.md) 429 practice
strings contains 14 moves and has two legal readings. The specified
edit on a string lets the frozen [C44](../00044-variable-count/README.md)
operations predict a board for each reading. A match bit distinguishes
the readings on 273 examples in pool 0 and 269 in pool 1. Only these
are eligible. The order of two events favors one reading with
probability 75% when the readings have different counts of `BAB`.
Equal counts give even odds. The two pools reverse the cue convention.

After 64 answers the predictors made frozen probability forecasts
before the test edits on 839 strings of 15 moves. Both readings passed
9,404 edits with equivalent effects. We measured expected Brier error
on 12,685 conflicts. Lower is better. The true probabilities score
0.204789 and even odds score 0.250000.

The primary comparison used the full pool. The transfer diagnostic
withheld each of seven families in turn, grouping proportional
differences in word counts and their reversals. Two families were
already absent. Each fit had its own 64 answers per learner. We
combined scores over disjoint test edits and averaged costs per fit.

## Results at 64 answers per learner

Distinct questions count the union of both lists, regardless of order.
The two learners still used 128 answers per fit. Each screened 429
items with the full pool, or 368 on average with a family excluded.
The last column counts the two learners' variance calculations
together, one per remaining signed count difference per learner
per step.

| Practice | Policy | Mean Brier | Distinct questions per pair | Variance calculations per pair |
|---|---|---:|---:|---:|
| Full | Independent | **0.211950** | 77.60 | 814.47 |
| Full | Shared | 0.212712 | 64.00 | 818.90 |
| Full | Hybrid | 0.212557 | 69.66 | 818.37 |
| Excluded | Independent | 0.223011 | 74.01 | 666.38 |
| Excluded | Shared | 0.223091 | 64.00 | 668.64 |
| Excluded | Hybrid | **0.222977** | 68.39 | 668.22 |

With full access, sharing all 64 reduced distinct requests by 17.5%.
Hybrid saved 7.33 questions per pair in pool 0 and 8.55 in pool 1.
Neither policy reduced the number of variance calculations. Sharing
might help if acquiring a new input is expensive and both learners
can reuse it. We did not measure runtime savings.

### How much did the last eight choices change?

Allowing eight private choices replaced only **2.98 questions per
learner** on average compared with the fully shared set. In the 1,024
full-pool pair and shuffle combinations, the set changed for both
learners 711 times, for one learner 302 times and for neither 11 times.
With families excluded, each learner replaced 2.28 questions on
average. These are descriptive counts over repeated fits.

### Paired differences

Each difference is the first policy's Brier minus the second's,
calculated before rounding. Negative favors the first. We averaged
32 shuffles within each pair. The descriptive 95% intervals resample
the 32 pairs with replacement, 16 per pool, using the same 20,000
draws as C52. They describe variation under the fixed pools and rule.

| Practice | Comparison | Pool 0 | Pool 1 | Mean difference | 95% interval | Planned decision |
|---|---|---:|---:|---:|---:|---|
| Full | Hybrid − Independent | +0.000514 | +0.000701 | +0.000608 | +0.000321 to +0.000896 | Inconclusive |
| Full | Shared − Independent | +0.000615 | +0.000910 | +0.000763 | +0.000369 to +0.001158 | Inconclusive |
| Full | Hybrid − Shared | −0.000101 | −0.000209 | −0.000155 | −0.000336 to +0.000032 | Inconclusive |
| Excluded | Hybrid − Independent | −0.000176 | +0.000108 | −0.000034 | −0.000219 to +0.000104 | Preserved |
| Excluded | Shared − Independent | −0.000031 | +0.000192 | +0.000081 | −0.000102 to +0.000229 | Preserved |
| Excluded | Hybrid − Shared | −0.000145 | −0.000084 | −0.000114 | −0.000168 to −0.000063 | Hybrid better |

We set the tolerance before running at 0.0005 Brier, about one
quarter of C52's full-pool advantage over swapping. We required
both pool means and the entire interval below that limit to call
average quality preserved, or above it to call the cost too large.
Both full-pool intervals against Independent were above zero but
straddled the tolerance. The direction of the loss is clearer than
whether it is acceptable.

Against Shared we asked whether Hybrid helped at all, using zero
as the threshold. Private choices recovered about a fifth of the
observed gap to Independent with full access, but the interval
included zero. In the secondary transfer test, Hybrid had a small
advantage over Shared, with no clear advantage over Independent.

### Who paid the cost?

The next two count columns show how often the first policy had
lower, equal or higher error. A split means one partner gained
and the other lost. The threshold for individual counts is 0.0005
against Independent and zero against Shared.

| Practice | Comparison | Pairs of 32 | Learners of 64 | Split pairs | Learners above threshold | Worst individual increase |
|---|---|---:|---:|---:|---:|---:|
| Full | Hybrid − Independent | 10/0/22 | 24/0/40 | 18 | 31 | 0.004949 |
| Full | Shared − Independent | 10/0/22 | 20/0/44 | 16 | 33 | 0.005932 |
| Full | Hybrid − Shared | 22/0/10 | 41/0/23 | 13 | 23 | 0.002936 |
| Excluded | Hybrid − Independent | 16/0/16 | 29/0/35 | 23 | 6 | 0.001162 |
| Excluded | Shared − Independent | 10/0/22 | 23/0/41 | 17 | 13 | 0.001524 |
| Excluded | Hybrid − Shared | 26/0/6 | 44/0/20 | 16 | 20 | 0.000335 |

For example, in pair 30 with full access Hybrid helped A, reducing
error from 0.210666 to 0.209520. B's error rose from 0.222752 to
0.227701, the largest increase against Independent for this policy.
Even when average transfer quality met the tolerance, six learners
exceeded it under Hybrid and 13 under Shared.

### Informative and neutral cases

On the 9,176 informative conflicts, the favored reading has true
probability 75%. For the 3,509 neutral conflicts, confidence is the
larger predicted probability and should be 50%.

| Practice | Policy | Informative Brier | Neutral Brier | Favored reading | Neutral confidence |
|---|---|---:|---:|---:|---:|
| Full | Independent | 0.196818 | 0.251518 | 71.23% | 52.39% |
| Full | Shared | 0.197559 | 0.252338 | 70.74% | 52.70% |
| Full | Hybrid | 0.197419 | 0.252143 | 70.76% | 52.65% |
| Excluded | Independent | 0.207531 | 0.263490 | 65.28% | 60.81% |
| Excluded | Shared | 0.207610 | 0.263575 | 65.20% | 60.84% |
| Excluded | Hybrid | 0.207488 | 0.263480 | 65.23% | 60.81% |

With full access the independent learners had lower error in both
groups. The transfer comparison has an important limit. All three
policies remained overconfident on neutral examples and performed
worse overall than with full access.

## Verification

Run `make test verify` from this directory to audit the archive,
or `make run verify OUT=/tmp/c53-fresh` for a clean reproduction.
Use a new output directory, Python 3.12.3 and the C44, C47 and C52
archives under `~/data/research/column/`. The main run used 16 CPU
workers. The closed exam stayed sealed.

- [All 28 tests](/home/user/data/research/column/exp_00053/test.log) passed, including opposite answers under shared selection, symmetry, exact ties in selection and the decision margins.
- [Coverage](/home/user/data/research/column/exp_00053/coverage.log) left at least 95 usable examples. [All 16,384 independent learner paths](/home/user/data/research/column/exp_00053/run.log) matched C52 in requests, disagreement scores and final predictions. The averaged scores matched exactly.
- The [independent verifier](../dev/verify_shared_questions.py) rebuilt the boards, answer tables and posteriors, then [checked all 8,192 comparisons](/home/user/data/research/column/exp_00053/verify.log), the private choices, costs, scores, intervals and decisions.
- A [clean rerun with 32 workers](/home/user/data/research/column/exp_00053/repeat.log) reproduced the numerical files, [offline viewer](../dev/shared_view.py) and manifest byte for byte. [Browser checks](/home/user/data/research/column/exp_00053/browser.log) covered 1,536 settings at each of eight display widths.

## Decision and next proposal

Keep Independent as the baseline. When inputs are costly, test
whether the timing of the eight private choices matters. Let each
learner choose separately on every eighth step, then return to
joint selection from questions neither learner has used. Compare
against reserving eight choices for the end. This would let early
private answers influence later shared requests. Track the size
of the remaining common pool, distinct requests and individual
losses alongside the mean. This schedule is untested.
