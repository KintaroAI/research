# c/00052 · How often do learners benefit from choosing their own questions?

**Complete · 2026-12-27** · Source `c/00052` (`1883f9b9`) · [Plan](../tasks/00043-fresh-pairs.md) · [Experiment](../dev/fresh_pairs.py) · [Question exchange](../dev/borrowed_curiosity.py) · [Reproduce](Makefile)

**At 64 questions, 31 of 32 pairs made better probability forecasts
on average when each learner chose its own questions.** The improvement
was small. Mean Brier fell from 0.213915 to 0.211950. Of the 64
individual learners, 54 gained and 10 did better borrowing. When
whole families of examples were missing from practice, the average
gain fell to about a third of its original size.

[Interactive comparison](/home/user/data/research/column/exp_00052/001_pairs/comparison.html) · [Aggregate scores](/home/user/data/research/column/exp_00052/001_pairs/aggregate.json) · [Pairs](/home/user/data/research/column/exp_00052/001_pairs/summary.json) · [Feedback and trajectories](/home/user/data/research/column/exp_00052/001_pairs/evidence.json.gz)

## Why repeat the swap?

[C51](../00051-borrowed-curiosity/README.md) found an advantage for
choosing one's own practice questions in two pairs. Yet in one pair
both learners did better with the **same** learner's questions. We
tested whether matching questions to the learner's past answers has
a repeatable benefit and how often individuals would prefer to borrow.

For each pair, learners A and B had the same question pool and
independent experience. Each chose a sequence of questions, adapting
to its own answers. We then repeated each learner's fit with the
other's question IDs while keeping its own answers.

| Learner | Own | Borrowed |
|---|---|---|
| A | AA uses A's questions and A's answers | AB uses B's questions and A's answers |
| B | BB uses B's questions and B's answers | BA uses A's questions and B's answers |

The pair comparison uses each sequence exactly once on each side.
Total exposure to questions and families is identical. The borrower
receives no predictions, fitted parameters or answers from the donor.

## What the learner can see

A question is a string of 14 moves with two legal readings and a
specified edit. We kept [C47's](../00047-ambiguous-context/README.md)
429 strings and the two sets of edit addresses. The frozen
[C44](../00044-variable-count/README.md) Infer operations at 1,278
trials let the learner check whether the readings lead to different
boards. Only these edits can distinguish the readings from a single
match bit. This left 273 eligible questions in pool 0 and 269 in pool 1.

Two events occur in order XY or YX. If the readings differ in their
counts of `BAB`, event order favors one reading with probability 75%.
The two pools reverse the convention. Equal counts give even odds.
The [learner](../dev/cue_reliability.py) starts with six equally
weighted explanations, one per dictionary word plus even odds.
At each step it asks where their predictions disagree most, using
[C49's](../00049-practice-selection/README.md) weighted variance
without replacement. Only then does it see the order, the exploratory
choice and whether that choice matched the intended board.

Pairs 0–15 used pool 0 and 16–31 used pool 1. For pair `p` we drew
fresh hidden readings, cue noise and exploratory choices on all items
with Python Random seeds `52000 + 2p` and `52001 + 2p`. No archived
answers entered a fit. Each pair used 32 common tie-breaking orders
49000–49031, keeping the two answer tables fixed across shuffles and
exclusions. We averaged shuffles within each pair before counting
wins or estimating uncertainty.

## Forecasts on longer strings

We froze predictions before the test edit on 839 strings of 15 moves.
Both readings passed the 9,404 edits with equivalent effects. On
12,685 conflicts we measured expected squared probability error
(Brier score) over the eight equally likely cases per edit. Lower
is better. Always predicting 50% scores 0.250000. Knowing the true
probabilities scores 0.204789. This measures how well the predictor
handles ambiguity. Either reading can be correct.

**Gain** is borrowed minus own Brier before rounding. Positive favors
own questions. Wins count lower mean error with own questions out of
32 pairs or 64 learners. No pair or learner tied after averaging.
**Split** counts pairs whose two members benefited from different
strategies. **Shared** is the fraction of question IDs in common at
each budget regardless of order.

### Full practice pool

| Answers | Own | Borrowed | Mean gain | Median gain | 95% interval for mean | Pair wins | Learner wins | Split | Shared |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.229208 | 0.231845 | +0.002638 | +0.002556 | +0.001534, +0.003686 | 27 | 46 | 12 | 65.70% |
| 16 | 0.222081 | 0.225419 | +0.003338 | +0.002931 | +0.002507, +0.004156 | 29 | 51 | 13 | 66.20% |
| 32 | 0.216872 | 0.218925 | +0.002052 | +0.002459 | +0.001539, +0.002549 | 29 | 54 | 10 | 72.89% |
| 64 | 0.211950 | 0.213915 | +0.001965 | +0.001853 | +0.001454, +0.002515 | 31 | 54 | 10 | 78.75% |

At 64, both learners benefited from their own questions in 22 pairs.
The other 10 pairs split. In **pair 31** A's error rose from 0.213368
to 0.217273 after swapping. B's fell from 0.226366 to 0.219284.
B's larger gain made this the only pair where swapping won on average.
Across pairs, gains ranged from −0.001588 to +0.006536.

The same number of learners benefited at 32 and 64, but their
identities changed. Fifty favored their own questions at both budgets,
six favored borrowing at both and eight changed direction.

### Leaving out the test family

A family groups proportional differences in word counts and their
reversals. We withheld each of seven families from practice in turn
and evaluated only the corresponding test cases. Two families were
already absent from practice, so those fits kept all 429 candidates.
Each fit had its own budget. Each test case contributes once to the
combined score. Shared questions are averaged equally across fits.

| Answers | Own | Borrowed | Mean gain | Median gain | 95% interval for mean | Pair wins | Learner wins | Split | Shared |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.231136 | 0.232981 | +0.001844 | +0.001701 | +0.000966, +0.002788 | 23 | 45 | 15 | 68.54% |
| 16 | 0.225263 | 0.227718 | +0.002456 | +0.002859 | +0.001757, +0.003139 | 27 | 46 | 16 | 69.83% |
| 32 | 0.223113 | 0.224315 | +0.001201 | +0.001378 | +0.000536, +0.001819 | 25 | 42 | 18 | 76.64% |
| 64 | 0.223011 | 0.223630 | +0.000619 | +0.000552 | +0.000446, +0.000798 | 29 | 45 | 19 | 84.35% |

The advantage at 64 was smaller and less consistent across individuals.
Nineteen of 64 did better borrowing. In a [trace check](/home/user/data/research/column/exp_00052/verify.log),
excluding the largest family (`1,2,0,-1,-1`) produced identical sets
of 64 questions for 751 of 1,024 pair and shuffle combinations. Only
one combination had identical sets with the full pool. The learner
depends only on counts given the set. An identical set leaves no
way for swapping to change the forecast for that recipient.

### Planned decision

| Practice | Answers | Pool 0 gain | Pool 1 gain |
|---|---:|---:|---:|
| Full | 32 | +0.002311 | +0.001794 |
| Full | 64 | +0.001988 | +0.001943 |
| Excluded | 32 | +0.001028 | +0.001375 |
| Excluded | 64 | +0.000673 | +0.000565 |

Both settings passed the planned test for an **average advantage**
of choosing one's own questions. Each pool's mean and both endpoints
of the interval were positive at both 32 and 64. The earlier budgets
were diagnostic. We resampled 16 pairs per pool with replacement
20,000 times, using the same draws for all rows (seed 52999). The
intervals use sorted positions 499 and 19499 counting from zero.

The 64 streams were drawn independently. Since each learner can
borrow its partner's questions, the **32 pairs** are the independent
units for estimating gains. The intervals apply to new answers on these two fixed pools
with this cue rule. The experiment did not vary the dictionary,
task, tie-breaking scheme or candidate sets across replications.

## What improved at 64?

The cue is informative on 9,176 conflicts and neutral on 3,509.
For informative cases the table shows mean probability on the more
likely reading. For neutral cases it shows mean confidence in the
more probable prediction. The ideal values are 75% and 50%.

| Practice | Questions | Informative Brier | Neutral Brier | Favored reading | Neutral confidence | Weight on BAB | Fixed Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Full | Own | 0.196818 | 0.251518 | 71.23% | 52.39% | 68.73% | 0.223756 |
| Full | Borrowed | 0.198405 | 0.254472 | 70.15% | 53.90% | 58.68% | 0.223844 |
| Excluded | Own | 0.207531 | 0.263490 | 65.28% | 60.81% | 61.27% | 0.230004 |
| Excluded | Borrowed | 0.208362 | 0.263555 | 64.89% | 60.80% | 54.17% | 0.230846 |

With full access, learners put more weight on the correct explanation
and improved on both kinds of cases. With families excluded, neutral
predictions remained overconfident under either schedule. The Fixed
control pools votes after reversing YX and assigns 75% to the majority
direction. Weight on `BAB` averages equally over fits.

## Costs and verification

At 64 with full access each selector screened 429 candidates once and
averaged 407.24 variance calculations, one per distinct remaining
signed difference per step. The corresponding exclusion averages
were 368 and 333.19 per fit. The two full schedules requested 77.60
distinct questions on average. Common tie-breaking can increase
overlap. Each learner still needed 64 answers. A standalone borrower
also needs a donor state and 64 donor answers. The reciprocal control
reused both schedules. The simulator generated 27,456 entries in
advance, including skipped questions. These counts describe the
protocol, with no timing comparison.

Use Python 3.12.3 on CPU with the C44 and C47 archives under
`$HOME/data/research/column/`. From this directory run `make test verify`
against the archive or `make run verify OUT=/tmp/c52-fresh` with a
new output directory. The default is 16 workers.

- All 23 [focused tests](/home/user/data/research/column/exp_00052/test.log) passed. [Coverage](/home/user/data/research/column/exp_00052/coverage.log) exceeded 64 in every fit.
- [Removing archived answers](/home/user/data/research/column/exp_00052/streams.log) left all 64 streams unchanged. The [C51 controls](/home/user/data/research/column/exp_00052/controls.log) still matched.
- The [independent verifier](../dev/verify_fresh_pairs.py) rebuilt both pools from board geometry, reproduced all 64 streams and [checked](/home/user/data/research/column/exp_00052/verify.log) all 8,192 reciprocal comparisons, costs, scores, intervals and decisions. The closed exam stayed sealed.
- A [fresh run](/home/user/data/research/column/exp_00052/repeat.log) reproduced the three numerical files, viewer and checksum manifest byte for byte.
- [Browser checks](/home/user/data/research/column/exp_00052/browser.log) covered 1,024 control settings at each of seven display widths. The viewer opens on pair 31 so the exception is easy to inspect.

## Next proposal

Can two learners share most questions without losing the advantage
of choosing their own? Compare independent selection with a common
sequence chosen by averaging their two disagreement scores, then try
56 common questions followed by eight private choices each. Keep
answers private and give each learner 64. Record distinct questions
requested, individual losses and mean forecast error. The mixed
policy needs at most 72 distinct questions. Its effect on prediction
is untested.
