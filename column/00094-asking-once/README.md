# c/00094 · Which ninth report is worth asking for?

**Complete · 2026-12-28** · Source `c/00094` (`7b876f8f`) · [Plan](../tasks/00085-asking-once.md) · [Runner](../dev/asking_once.py) · [Reproduce](Makefile)

**Ask where the best explanations disagree most, provided
the messages can express the answer.** Across all tasks, test
error was **11.40%** after eight reports, **9.40%** after one
random question and **7.50%** after one chosen by disagreement.
The same prediction rule served all three. Switching to a
majority vote over explanations gave no further gain overall.

The largest gain came when an old route and the new route
from [C91](../00091-crossed-pairs/README.md) both fit all eight
reports, yet priority favored the wrong grouping. Error there
fell from **30.51%** with a random question to **5.69%** with
disagreement. Where no route could express the answer, asking
by disagreement raised error from **36.04%** to **38.64%**.
Skipping that question altogether gave **35.02%**.

[Try the questions](/home/user/data/research/column/exp_00094/001_asking_once/comparison.html) · [Scores](/home/user/data/research/column/exp_00094/001_asking_once/summary.json) · [Evidence](/home/user/data/research/column/exp_00094/001_asking_once/evidence.json)

## One question, four separate test rows

Start with [C86](../00086-shared-pairs/README.md)'s two
frozen networks. Each of 48 readers has four relevant inputs.
The Demand and Shuffled networks group them into two pairs
and report the parity of each pair up to sign. Where the
groupings differ, C91's supplied connections use the old
tables to make both messages for the third grouping. This
works on 35 readers. The other 13 have the same grouping twice.

Give each reader 24 tasks as in [C88](../00088-transfer-pairs/README.md).
Try all three pairings and all eight nonlinear rules with one
rare output among the four parity combinations. For every
set of eight of the 16 raw patterns, practice once in increasing
binary order. Start a fresh four-entry table per available
route. After each guess, recover the answer from one correctness
bit and update all tables. Only original senders see raw values.
The learner gets no hint about the task, its grouping or its
class frequencies.

Offer four of the remaining eight patterns without answers.
Choose one, predict, learn from one correctness bit and freeze.
Test on the other four patterns outside the offer, identical
across policies. Also check whether the resulting function is
right on all 16 inputs. Every continuation starts from the
same eight reports. No replay. No answer crosses branches.

All 1,152 tasks × 12,870 practice sets × 70 offers give
1,037,836,800 splits and 4,151,347,200 test answers per policy.
Many splits share practice. These are exact averages over a
small family of functions, with no independence assumption.

## What decides the question?

**Priority** predicts with C91's least-conflicted route,
breaking ties in order of Demand, Shuffled, then composition.
Sum the smaller count of zeros and ones in each entry to
measure conflicts. Predict each entry's majority, falling back
to the overall observed majority and finally zero on ties.
The first eight guesses reproduced C91 on every task, with
29.10% error during practice.

**Split** keeps every combination of a route and a four-entry
binary table with minimum practice error. Keep all exact fits
whenever possible. Count each combination once, even when two
routes give identical functions. For each offered row count
how many predict each bit. Ask where the smaller count is
largest. **Leaders** uses the same score with only Priority's
single table completion per best route. **Vote** changes the
forecast to the majority over all retained combinations,
using the same fallback. It leaves question selection unchanged.

| Question | Priority error | Vote error | Priority exact on 16 | Priority wrong on question |
|---|---:|---:|---:|---:|
| None | 11.40% | 11.83% | 71.80% | — |
| First or last | 9.35% | 9.61% | 77.08% | 11.68% |
| Uniform | 9.40% | 9.67% | 76.88% | 11.40% |
| Leaders | 7.77% | 7.84% | 79.81% | 14.36% |
| Split | 7.50% | 7.55% | 81.15% | 17.13% |
| Split, first or last tie | 7.52% | 7.57% | 81.15% | 17.19% |

Uniform, Leaders and Split average over all 24 orders of the
four candidates. Choosing uniformly among the highest scores
gives the same result. We use 12 integer units per offer to
weight ties exactly. Shuffling Split's scores across candidates
at equal screening cost also gives Uniform in expectation.
First and last in binary order matched each other here.

Split beat Uniform on all six layouts under both forecasts.
It also beat taking the first or last row in each fixed order.
With Priority it saved **78,882,048** expected errors over
Uniform. Expected errors fell on 93,605,376 offers and rose
on 36,082,304. Against spending nothing, the corresponding
counts were 111,212,352 and 40,801,536.

Split tied all four rows on 70.28% of offers and found a
unique best row on 94,602,240 offers. It distinguished rows
on 191,519,040 offers where Leaders tied all four. Including
tied completions beat Leaders overall and on representable
tasks under both forecasts. Leaders still beat Split on
layouts 8403 and 8602 under both forecasts.

## Which routes helped?

Entries are Priority test error unless marked. Reverse gives
the composed route first choice, then Shuffled, then Demand.

| Target grouping | Tasks | None | Uniform | Leaders | Split | Split with Reverse | Split with Vote |
|---|---:|---:|---:|---:|---:|---:|---:|
| Demand | 280 | 2.33% | 1.10% | 1.10% | 0.20% | 1.15% | 0.77% |
| Shuffled | 280 | 7.27% | 4.20% | 1.69% | 0.77% | 0.77% | 0.77% |
| Composed | 280 | 10.42% | 6.19% | 2.01% | 1.15% | 0.20% | 0.77% |
| Same routes, both fit | 104 | 2.33% | 1.10% | 1.10% | 0.06% | 0.06% | 0.06% |
| All representable | 944 | 6.20% | 3.53% | 1.54% | 0.64% | 0.64% | 0.70% |
| Same routes, neither fits | 208 | 35.02% | 36.04% | 36.04% | 38.64% | 38.64% | 38.64% |

Reversing route preference swapped the advantage of Demand
and the composition, leaving the overall Split error unchanged.
Split with Priority recovered the whole function on **99.04%**
of representable cases. It still lost to Uniform on 1,527,680
offers in that group.

Within the composed tasks, 731,640 practice sets left at least
one old route with zero conflicts. Here Priority had **50.02%**
test error before asking. It got the Split question wrong
95.90% of the time, then recovered the whole function 91.37%
of the time. Leaders left 9.90% test error and Split 5.69%.
These cases were identified only for evaluation.

**A useful disagreement.** In the viewer choose 8602, R1,
2 + 10 / 16 + 18, rule 0001, Priority beats Uniform. All
eight practice answers are zero. The leaders all say zero
on every question. One of four optimal tables predicts one
on 0101, 0110 and 1001. Asking about any of those reveals
a one and fixes 1010 on the test. The fourth choice, 1100,
leaves that mistake intact.

**A harmful disagreement.** Choose 8403, R5, 5 + 17 / 7 + 22,
rule 0010, Priority loses to Uniform. Both routes have two
conflicts. Four of eight best tables vote one on 1000. All
agree elsewhere in the pool. Asking about 1000 reveals a
one. The same message pair stands for 1011, which needs
zero. Test mistakes increase from one to two. Every other
question leaves just one.

On unavailable tasks, **86.01%** of practice sets exposed
the problem through a conflict on every route. An
[exploratory breakdown](/home/user/data/research/column/exp_00094/detail.log)
shows Split raised error there from 32.57% without asking to
36.67%. Even on the remaining 374,608 sets where a table
still fit practice, error rose from 50.03% to 50.80%. These
groups use knowledge of the target for analysis. A conflict
can show that a route is inadequate in this clean setting.
An exact practice fit cannot certify that it is adequate.

## Cost and limits

Each route stores four signed vote margins and its conflict
count. All routes share one overall margin. A tied entry doubles
the number of optimal tables on that route and divides their
votes evenly at that entry. This computes the complete vote
using only the margins. Across practice sets the mean was
2.00 retained combinations. The checker tries all 16 tables
per route explicitly.

With three routes, screening one row takes four frozen sender
lookups, two frozen upper lookups and three readout lookups.
With two routes the total is six. Split and Leaders screen
all four candidates, paying 36 or 24 lookups and reusing the
chosen guess. Uniform and fixed choices need just nine or
six for the same one report. None spends zero. Serving one
Priority prediction takes three lookups on an old route or
six on the composition. Vote can require all routes.

The runner caches frozen messages and independent predictions
shared across offers. It evaluates every possible continuation
after ranking. Learning and forecasting took 158.48 CPU seconds
and scoring 438.06 across six workers. All 768 old responses
per network stayed correct with old task access supplied.
The clean, deterministic task and the supplied connections
limit what this says about noisy feedback or learning to
build a missing route.

[CPU](/home/user/data/research/column/exp_00094/001_asking_once/resources.json) · [Metrics](/home/user/data/research/column/exp_00094/metrics.log)

## Reproduce

Plan `3321b7df` preceded code. CPU, Python 3.12.3, NumPy 2.4.2.
Run `make run verify OUT=/tmp/c94-new` with pinned C86 and C91.
[Twenty-one tests](/home/user/data/research/column/exp_00094/tests-after.log)
passed before and after. Self-review used
[separate reconstruction](../dev/check_asking_once.py)
to [verify](/home/user/data/research/column/exp_00094/verify.log)
the starts, 216 distinct partition and target combinations,
choice masks, all forecasts, examples and counts. A
[repeat](/home/user/data/research/column/exp_00094/compare.log)
matched summary, evidence and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00094/browser.log)
checked 24 aggregate views and all four choices in 5,936
examples at three widths.
