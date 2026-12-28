# c/00051 · Does a predictor benefit from choosing its own questions?

**Complete · 2026-12-27** · Source `c/00051` (`cc015ed1`) · [Plan](../tasks/00042-borrowed-curiosity.md) · [Experiment](../dev/borrowed_curiosity.py) · [Selector](../dev/practice_selection.py) · [Reproduce](Makefile)

**With the full practice pool, both pairs made better forecasts on
average when each learner chose its own questions.** This held at
32 and 64 observations using exactly the same two schedules on each
side of the comparison. The advantage was modest. One learner did
better borrowing at both budgets. With entire families excluded the
result was mixed.

[Interactive comparison](/home/user/data/research/column/exp_00051/001_curiosity/comparison.html) · [Scores](/home/user/data/research/column/exp_00051/001_curiosity/summary.json) · [Queries and forecasts](/home/user/data/research/column/exp_00051/001_curiosity/evidence.json) · [Coverage](/home/user/data/research/column/exp_00051/coverage.log) · [Audit](/home/user/data/research/column/exp_00051/verify.log)

## What changed

[C50](../00050-family-balance/README.md) compared two ways of choosing
examples. Asking where plausible explanations disagreed beat spreading
questions evenly across families. The learner also asked a different
mix of questions. Could a second learner simply borrow that mix?

For each of the two original logs we paired two identical learners.
**A** received the archived [C47](../00047-ambiguous-context/README.md)
outcomes. **B** received independently simulated outcomes under the
same rule. They shared all 429 practice strings of 14 moves, the edit
requested on each string and the shuffle used to break ties.

Take seed 0, shuffle 49000. Both learners asked about
`BAAAABABAAAAAB` and then `BABAAABAABBABA`. After accounting for the
event order, their first answers agreed and their second answers
disagreed. At question three A chose `BABAAABAAAABAB` and B chose
`BABBABAABABAAB`. Over 64 questions A sampled the neutral family 22
times and B sampled it seven times.

### Exchange the questions

Each string has two legal readings. Both learners can use the frozen
[C44](../00044-variable-count/README.md) Infer operations at 1,278
trials to check whether the edit yields different boards. A single
success bit identifies the intended reading only on these edits. This
left 273 eligible items on seed 0 and 269 on seed 1.

For B, Python Random(51000 + seed) supplied independent draws for
the hidden reading, event order noise and exploratory choice at each
practice item. The simulator used the selected edit to produce a
match bit. After selection each learner saw only its own event order,
exploratory choice and match bit. The same two streams per seed were
reused across all shuffles and exclusions.

[The estimator](../dev/cue_reliability.py) starts with six equally
weighted explanations. Five consider how a word count changes between
readings. The sixth predicts even odds. The simulator uses the count
of `BAB`. When counts tie, either reading is equally likely. Otherwise
the order favors one with probability 75%. The seeds reverse the
direction of the cue.

Each learner chose without replacement by the posterior variance of
the six explanations' forecasts, as in [C49](../00049-practice-selection/README.md).
Only the chosen indices were exchanged. Fresh fits used the recipient's
answers for the indices in each prefix.

| Recipient | Own questions | Borrowed questions |
|---|---|---|
| A, original outcomes | AA · A chooses, A answers | AB · B chooses, A answers |
| B, independent outcomes | BB · B chooses, B answers | BA · A chooses, B answers |

The primary comparison is AA against AB. The reciprocal check compares
the average error of AA and BB against the average of AB and BA within
each shuffle. Both sides use both schedules exactly once. This matches
the total number of questions from each family while changing which
learner receives each schedule. Donor answers and predictions never
enter the recipient's fit.

## Forecasts with the full pool

We froze forecasts before the test edit on 839 longer strings. Both
readings passed 9,404 equivalent edits. For each of 12,685 conflicts
we integrated squared probability error over the same eight equally
likely cases as C50. Lower Brier scores are better. Even odds score
0.25000 and the true probabilities score 0.20479.

Each row averages 32 paired permutations, numbered 49000 through
49031. **Shared** counts the fraction of question IDs common to both
prefixes, regardless of order. The last column counts reciprocal Own
wins, ties and losses across permutations, using unrounded scores.

| Seed | Bits | A own | A borrows | B own | B borrows | Pair own | Pair swaps | Shared | W/T/L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0.22787 | 0.23556 | 0.23343 | 0.23565 | 0.23065 | 0.23561 | 65.2% | 19/1/12 |
| 0 | 16 | 0.21772 | 0.22331 | 0.22640 | 0.22555 | 0.22206 | 0.22443 | 68.2% | 19/0/13 |
| 0 | 32 | 0.21642 | 0.21907 | 0.21836 | 0.21883 | **0.21739** | 0.21895 | 79.6% | 20/1/11 |
| 0 | 64 | 0.20996 | 0.21390 | 0.21427 | 0.21729 | **0.21212** | 0.21559 | 83.8% | 25/0/7 |
| 1 | 8 | 0.22700 | 0.23368 | 0.23209 | 0.23545 | 0.22954 | 0.23456 | 67.2% | 21/2/9 |
| 1 | 16 | 0.22932 | 0.23388 | 0.23607 | 0.23620 | 0.23270 | 0.23504 | 65.6% | 17/0/15 |
| 1 | 32 | 0.21931 | 0.22924 | 0.23548 | 0.23214 | **0.22739** | 0.23069 | 71.0% | 22/0/10 |
| 1 | 64 | 0.21461 | 0.22041 | 0.22563 | 0.22384 | **0.22012** | 0.22213 | 83.3% | 18/0/14 |

Both the primary and reciprocal comparisons favored Own in all four
planned later comparisons. A won 21 and 21 shuffles on seed 0, and
25 and 24 on seed 1, at 32 and 64 respectively. On seed 1, B improved
by borrowing in the mean at both checkpoints. At 64 it won with its
own schedule on just 11/32 shuffles. On this pair, A's questions
served both learners better. A's larger loss from swapping explains
the overall advantage for keeping each learner's own questions.

The first difference between the two schedules always appeared
between questions three and seven. By question 64 they shared about
53–54 items per shuffle on average. The frequent overlap limits how
different the learned predictions can become. The estimator depends
only on counts once the set of examples is fixed.

### Confidence and costs at 64

The informative column gives probability on the favored reading
across 9,176 conflicts. Neutral confidence is the larger forecast
probability on 3,509 conflicts where either reading is equally likely.
The last column counts variance calculations, one per distinct
remaining word-count difference at each step. Each schedule
screened all 429 items once.

| Seed | Path | Informative Brier | Neutral Brier | Informative, target 75% | Neutral, target 50% | Weight on BAB | Scores |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | AA | 0.19443 | 0.25059 | 68.89% | 51.86% | 69.75% | 383.28 |
| 0 | AB | 0.19916 | 0.25244 | 67.25% | 52.76% | 59.34% | 373.34 |
| 0 | BB | 0.20044 | 0.25044 | 65.65% | 51.66% | 60.42% | 373.34 |
| 0 | BA | 0.20401 | 0.25199 | 64.47% | 52.57% | 51.87% | 383.28 |
| 1 | AA | 0.20059 | 0.25127 | 64.32% | 52.66% | 54.68% | 377.88 |
| 1 | AB | 0.20831 | 0.25205 | 61.72% | 53.36% | 39.41% | 394.78 |
| 1 | BB | 0.21571 | 0.25158 | 58.59% | 52.92% | 25.54% | 394.78 |
| 1 | BA | 0.21086 | 0.25778 | 61.13% | 56.47% | 20.12% | 377.88 |

At 64 the Fixed control scored 0.22208 for all eight paths. It pools
votes after reversing YX and assigns 75% to the majority direction.
Both versions of B on seed 1 lost to Fixed. Borrowing improved B's
informative forecasts at the expense of worse neutral forecasts.

At a budget of n, each recipient sees n useful answers. Generating a
borrowed schedule from scratch takes another learner state and n donor
answers, including **64 extra simulated answers** for AB at 64. The
reciprocal comparison reuses schedules already generated. Our offline
harness generated one table of 429 outcomes for B per seed, including
skipped candidates. Only requested answers entered each fit. These
are logical costs, with no timing comparison.

## Excluding each test family

As in C50, a family groups proportional differences in word counts
and their reversals. We excluded each of seven test families in
turn, refitted all paths and scored only that family's longer strings.
Each string contributes once. The mean pool size was 368 candidates
per fit. Each fit has its own feedback budget.

| Seed | Bits | A own | A borrows | B own | B borrows | Pair own | Pair swaps | Shared | Pair W/T/L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0.23099 | 0.23365 | 0.22588 | 0.22674 | 0.22843 | 0.23019 | 68.6% | 21/0/11 |
| 0 | 16 | 0.22654 | 0.22988 | 0.21682 | 0.22202 | 0.22168 | 0.22595 | 70.8% | 26/0/6 |
| 0 | 32 | 0.22235 | 0.22535 | 0.21598 | 0.21777 | **0.21916** | 0.22156 | 82.5% | 23/0/9 |
| 0 | 64 | 0.22149 | 0.22352 | 0.21646 | 0.21686 | **0.21897** | 0.22019 | 87.3% | 26/0/6 |
| 1 | 8 | 0.23357 | 0.23436 | 0.25664 | 0.25711 | 0.24510 | 0.24573 | 67.6% | 20/0/12 |
| 1 | 16 | 0.22000 | 0.22993 | 0.24603 | 0.24977 | 0.23301 | 0.23985 | 69.5% | 24/0/8 |
| 1 | 32 | 0.22317 | 0.22696 | 0.25223 | 0.24745 | 0.23770 | **0.23720** | 77.6% | 17/0/15 |
| 1 | 64 | 0.22748 | 0.22816 | 0.26138 | 0.26102 | **0.24443** | 0.24459 | 88.1% | 18/0/14 |

A favored Own in all four later comparisons, but the reciprocal
result reversed at 32 on seed 1. Transfer remains inconclusive.
Both B scores on seed 1 at 64 were worse than even odds.

Two observations from the archived traces help interpret this result.

- When the largest test family (`1,2,0,-1,-1`) was excluded, both
  schedules selected the same **set** of 64 questions within every
  shuffle on each seed. Their sets contained all 33 or 31 remaining
  informative examples interleaved with the same neutral items. The resulting forecasts matched within each
  recipient for this family, which accounts for 7,469 conflicts.
- With the neutral family excluded, B on seed 1 gave the `AB`
  explanation 80.50% of its weight on average at 64 when choosing
  its own questions. Its neutral confidence was 68.31% when the
  correct value was 50%. Borrowing barely changed it, to 68.16%.
  Selection could not supply the missing evidence.

## Verification and next test

Run `make test verify` against the archive or `make run verify
OUT=/tmp/c51-fresh` with a new output directory and the C44 and C47
archives under `~/data/research/column/`. CPU Python 3.12.3.
All 19 [focused tests](/home/user/data/research/column/exp_00051/test.log)
passed. AA matched the C50 Disagreement [traces and scores](/home/user/data/research/column/exp_00051/run.log)
exactly. The [independent verifier](../dev/verify_borrowed_curiosity.py)
rebuilt both streams from board geometry, checked 512 paired schedule
comparisons including the exclusions, replayed all four paths and
verified scores, costs, overlap and paired decisions. A [fresh run](/home/user/data/research/column/exp_00051/repeat.log)
reproduced both JSON files, the offline viewer and checksums byte
for byte. [Browser checks](/home/user/data/research/column/exp_00051/browser.log)
covered 2,304 control states at six widths and 61,440 aligned question
positions across budgets. The closed exam remained sealed.

**Next proposal.** Test how often matching a predictor to its own
questions helps on fresh pairs of outcomes. Hold the pool and cue
rule fixed, redraw both streams for each pair, and report the
distribution of reciprocal gains across pairs. The 32 shuffles in
C51 rearrange the same answers. They cannot tell us how often the
reversal seen for B on seed 1 would recur.
