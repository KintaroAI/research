# c/00049 · Can choosing where to ask save feedback?

**Complete · 2026-12-27** · Source `c/00049` (`25e3311f`) · [Plan](../tasks/00040-practice-selection.md) · [Selection](../dev/practice_selection.py) · [Estimator](../dev/cue_reliability.py) · [Reproduce](Makefile)

**Choosing examples where plausible explanations disagree improved
forecasts at the same feedback budget.** On both logs the mean Brier
score was lower than random practice at 32 and 64 useful bits. Only one
log supported halving the feedback budget. Selection required screening
all 429 candidates, about four times as many inspections as random
practice at 64.

[Interactive comparison](/home/user/data/research/column/exp_00049/001_selection/comparison.html) · [Scores](/home/user/data/research/column/exp_00049/001_selection/summary.json) · [Queries and forecasts](/home/user/data/research/column/exp_00049/001_selection/evidence.json) · [Coverage](/home/user/data/research/column/exp_00049/coverage.log) · [Verification](/home/user/data/research/column/exp_00049/verify.log)

## What the learner chose

Two valid readings of the same moves can respond differently to an
edit. An earlier event order, XY or YX, sometimes helps predict which
reading will work. In [C48](../00048-cue-reliability/README.md),
withholding every neutral example left two explanations tied across
205 usable observations per log. C49 asks what happens when the
learner can choose which observations to request.

The viewer opens on seed 0, shuffle 49000. Both policies first ask about
`BAAAABABAAAAAB`. Select **First difference**. Random takes
`BABBABAABABAAB`, another example with the same difference in word
counts. Disagreement takes `BABAAABAABBABA`, where some word counts
now point in opposite directions. At this point neither policy knows
which word governs the simulator.

We reused [C47](../00047-ambiguous-context/README.md)'s two logs of
429 shorter strings with opposite cue conventions. The candidate shows
the 14 moves and the edit address. Both policies can parse the string
with the supplied five-word dictionary and apply the edit to both
readings using [C44](../00044-variable-count/README.md)'s frozen Infer
operations at 1,278 trials. If the resulting boards agree, the outcome
cannot identify the intended reading. We skipped those candidates,
leaving 273 and 269 usable items. Only after selection did the learner
receive the event order, random exploratory choice and one match bit.

Both policies start with the same six explanations. Five each suggest
a word whose count affects how strongly XY favors the second reading,
with the direction reversed for YX. The sixth always gives even odds.
The [C48 estimator](../dev/cue_reliability.py) updates the weight and
prediction of each explanation from the requested observations alone.
The simulator actually uses `BAB`. When its counts tie, the order
provides no information. Otherwise one reading has a 75% chance.

- **Random** takes the first remaining usable item in a shuffle.
- **Disagreement** ranks the remaining items by the weighted variance
  of the six forecasts for XY. If explanation i has weight wᵢ and
  probability pᵢ, the score is Σwᵢpᵢ² − (Σwᵢpᵢ)². Complementing every
  probability for YX leaves the score unchanged. Equal scores use the
  same shuffle. All forecasts start at 50%, so the first query matches.

We sampled without replacement and rescored after each bit. For each
log we used 32 paired shuffles, numbered 49000 through 49031. These
reuse the same outcomes and measure sensitivity to query order. The
experiment has only two distinct logs.

## Forecasts at equal budgets

At each budget the learner predicted the two probabilities before the
test edit. We used all 839 longer strings. Both readings worked on
9,404 edits. We scored the other 12,685, integrating over C47's eight
equally likely cases per edit. The Brier score is the mean squared error
for the probability of reading 2. Lower is better. Even odds give
0.25000 and the true probabilities give 0.20479. We averaged scores
over shuffles within each log. Wins count paired shuffles with lower
error for Disagreement. There were no ties.

| Bits | Random 0 | Disagreement 0 | Wins 0 | Random 1 | Disagreement 1 | Wins 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.22936 | 0.22787 | 15/32 | 0.23092 | 0.22700 | 19/32 |
| 16 | 0.22674 | 0.21772 | 24/32 | 0.23372 | 0.22932 | 16/32 |
| 32 | 0.22356 | 0.21642 | 20/32 | 0.22467 | 0.21931 | 21/32 |
| 64 | 0.21320 | 0.20996 | 21/32 | 0.22015 | 0.21461 | 24/32 |

The primary comparison passed on both seeds. With half the feedback,
32 selected examples lost to 64 random ones on seed 0 (0.21642 versus
0.21320) and narrowly won on seed 1 (0.21931 versus 0.22015).

The table below uses 64 bits. Fixed pools votes from
the same prefix after reversing YX votes. It assigns 75% to the
majority reading for XY and the other reading for YX.
On the 9,176 informative conflicts we measured probability assigned
to the favored reading. On the 3,509 neutral conflicts we measured
the larger probability. The last column gives the weight assigned
to the simulator's actual rule, averaged over shuffles.

| Seed | Policy | Fixed Brier | Informative, target 75% | Neutral, target 50% | Weight on BAB |
|---:|---|---:|---:|---:|---:|
| 0 | Random | 0.22208 | 68.95% | 54.63% | 50.96% |
| 0 | Disagreement | 0.22208 | 68.89% | 51.86% | 69.75% |
| 1 | Random | 0.22208 | 63.24% | 54.12% | 29.73% |
| 1 | Disagreement | 0.22208 | 64.32% | 52.66% | 54.68% |

Disagreement beat Fixed on both logs and put the two confidence
measures on the intended sides of 62.5%. It passed the planned
adoption checks for this setting. The average weight on `BAB`
still left substantial room for other explanations.

## What selection bought and what it cost

We grouped proportional word-count differences and their reversals
into families. Seven families occurred in practice. Five also occurred
in the test. By bit 32, Disagreement had queried all five in **30/32**
shuffles on seed 0 and **27/32** on seed 1. Random did so in **7/32**
on each seed. These counts come from taking the set of families in
the first 32 query IDs and checking whether it covers the intersection
of practice and test families.

The most common family supplied 172/273 and 174/269 usable items.
At 64 bits Random used 39.81 and 40.53 examples from it on average.
Disagreement used 23.50 and 16.13, leaving more opportunities to
examine less frequent patterns. At that budget it covered all five
shared families in every shuffle. The two families missing from
practice account for just 47/12,685 conflicts.

| Seed | Bits | Random inspections | Disagreement inspections | Disagreement scores computed |
|---:|---:|---:|---:|---:|
| 0 | 32 | 52.34 | 429 | 227.56 |
| 1 | 32 | 52.47 | 429 | 228.31 |
| 0 | 64 | 103.50 | 429 | 383.28 |
| 1 | 64 | 102.69 | 429 | 377.88 |

The harness precomputed eligibility once. We counted logical candidate
inspections per fit. Random needs the prefix ending at its last usable
item. Disagreement needs the entire pool once, then one score for each
distinct remaining signed difference per step. Initially there are
eight such differences. Random computes no disagreement scores. These
counts estimate the work each policy requires beyond feedback. We did
not measure wall time per policy.

## Transfer to excluded families

We repeated the selection from scratch after removing each of seven
test families in turn. Each longer string contributed only to the fit
that excluded its family. Even the smallest remaining pool had 95
usable items. The viewer reports costs per fit, averaged over seven
fits, each with its own feedback budget.

| Bits | Random 0 | Disagreement 0 | Wins 0 | Random 1 | Disagreement 1 | Wins 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.23982 | 0.23099 | 21/32 | 0.24150 | 0.23357 | 21/32 |
| 16 | 0.23906 | 0.22654 | 23/32 | 0.24000 | 0.22000 | 28/32 |
| 32 | 0.23421 | 0.22235 | 25/32 | 0.23477 | 0.22317 | 30/32 |
| 64 | 0.22834 | 0.22149 | 23/32 | 0.22928 | 0.22748 | 16/32 |

The planned comparison with Random passed on both logs at 32 and 64.
On seed 1 at 64, however, Disagreement won just 16 shuffles and lost
to its own Fixed control (0.22668). Its mean score also worsened
between 16 and 64 on that seed.

**Neutral forecasts suffered when no neutral examples were available.**
At both later budgets their Brier scores were worse than Random's on
both logs. At 64, neutral confidence rose from 57.27% to 59.68% on
seed 0 and from 53.78% to 57.07% on seed 1. Better forecasts on
informative conflicts outweighed that loss. Choosing observations
cannot resolve C48's tie when every available example makes the rules
agree.

An unseen count family can still have familiar signs. For example,
`1,2,-1,1,-2` and `2,1,-1,1,-2` are distinct families with identical
signs. The predictor uses only whether each count increases, decreases
or stays equal. These exclusions measure transfer across families.
They leave open transfer to entirely new combinations of signs.

## Verification and next test

Run `make test verify` here against the archive or `make run verify
OUT=/tmp/c49-fresh` in a fresh output location with the C44 and C47
archives under `~/data/research/column/`. We used CPU Python 3.12.3.
All ten [focused tests](/home/user/data/research/column/exp_00049/test.log)
passed. The [independent verifier](../dev/verify_practice_selection.py)
rebuilt the boards and logged outcomes, updated likelihoods sequentially,
computed disagreement from pairwise differences and checked all
65,536 choices across 1,024 trajectories, forecasts, costs and
summaries. A [clean run](/home/user/data/research/column/exp_00049/repeat.log)
reproduced both JSON files, viewer and checksums byte for byte.
[Offline browser checks](/home/user/data/research/column/exp_00049/browser.log)
covered three screen widths and all 32,768 paired query positions.
The closed exam remained sealed.

**Next proposal.** Test whether broader coverage alone explains the
gain. Add a policy that picks from the least sampled available family,
breaking ties by the same shuffle. It can screen the same pool with
no predictions. Compare it with Disagreement and Random on the same
prefix budgets, including neutral cases and excluded families.
