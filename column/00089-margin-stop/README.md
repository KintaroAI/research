# c/00089 · Can a cell safely stop when its lessons contain mistakes?

**Complete · 2026-12-28** · Source `c/00089` (`08b28e38`) · [Plan](../tasks/00080-margin-stop.md) · [Runner](../dev/margin_stop.py) · [Reproduce](Makefile)

**All 188 early stops preserved the correct inputs and table.**
Reassigning the same stop times to other cells froze 26 wrong
rules. Local stopping saved 58–68% of lower training and 19–23%
of total pair evaluations across three kinds of walks. It
matched the final predictions of continued practice exactly.

Four cells never qualified. All were on walks with four
simultaneous flips. Each had the right table on the right pair,
but a different pair led. Three of those misses came from the
two new layouts. Stopping saved work and prevented temporary
mistakes without fixing those final choices.

[Inspect the stop times](/home/user/data/research/column/exp_00089/001_margin_stop/comparison.html) · [Scores](/home/user/data/research/column/exp_00089/001_margin_stop/summary.json) · [Histories](/home/user/data/research/column/exp_00089/001_margin_stop/evidence.json)

## Two local checks

[C87](../00087-agreeing-readers/README.md) learned from
changes reported by two upper readers. A false change on a
repeated input pattern adds one error to **every** candidate
function. That blocks [C80](../00080-local-readiness/README.md)'s
perfect consistency test even though the preferred fit is
unchanged. Conversely, three clean-walk readiness declarations
were false. At four flips one cell had a good table but the
wrong leading pair.

Keep the current leader. Every 128 scenes, starting at 128
and ending at 896, require 32 accepted checks, coverage of
all four patterns and four definite votes. Then check two
[predeclared margins](../tasks/00080-margin-stop.md).

1. The best Boolean rule must have at least four fewer errors
   than the next best. Compare all functions that use both
   inputs, grouping complements. Repeated patterns cancel.
2. The leading pair must contain the two highest ranked inputs.
   The second input must beat the third by at least four
   counts of changes coinciding with both readers changing.

Four is twice the largest swing in either difference from
correcting one observation. This heuristic used the C87
failures above. No threshold search or statistical guarantee.

## What stopped and when

Use the six C87 layouts and add new lower inputs, random
XOR/XNOR signs, starts, walks and probes on 8901 and 8902.
They inherit C80 upper readers and message positions from
8003 and 8004. One, two or four distinct raw bits flip per
step. Each layer predicts before the eight upper correctness
bits arrive. Lower cells have no direct labels.

Use C87's first-scene sign agreement, two pair checks and
abstention when just one reader changes. **Never** repeats C87
Agree for all 1,024 scenes. **Margin** freezes separately at
each cell's first pass, before revising its inputs. Keep its
pair, table and sign. Drop its learning state and stop sending
it reports. **Yoked** uses a random reassignment without fixed
points within each layout. It needs a completed Margin run.
Equal active time and reads still permit different numbers of
accepted lessons.

| Flips | Margin stops / 64 | Median stop | Active training saved | Wrong Margin | Wrong Yoked | Yoked with missing votes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 384 | 59.2% | 0 | 7 | 2 |
| 2 | 64 | 256 | 68.2% | 0 | 5 | 2 |
| 4 | 60 | 384 | 57.6% | 0 | 14 | 0 |

At two flips 54 stopped leaders had contradictions. None was
on a changed pattern. At four flips all 60 had contradictions,
including 48 with errors on changed patterns. The median stop
there used 25.5 checks with changed patterns.

Of the 26 wrong Yoked freezes, 25 came earlier than the cell's
own release time or before a cell that never qualified finished.
On 8901, L6 at two flips, Margin stopped correctly at 128.
Yoked waited until 256 and froze a different, wrong pair.

## Prediction quality

| Flips | Method | Live errors | Last 256 | Test errors | Exact rules | Paths | Joint swaps |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Never | 8,796 | 0 | 0 | 64 | 64 | 16,330 |
| 1 | Margin | 8,796 | 0 | 0 | 64 | 64 | 16,330 |
| 1 | Yoked | 12,810 | 1,430 | 3,272 | 57 | 50 | 13,828 |
| 2 | Never | 8,568 | 630 | 0 | 64 | 64 | 16,330 |
| 2 | Margin | 6,862 | 0 | 0 | 64 | 64 | 16,330 |
| 2 | Yoked | 9,478 | 924 | 2,088 | 59 | 54 | 14,730 |
| 4 | Never | 17,896 | 2,680 | 2,018 | 60 | 56 | 14,776 |
| 4 | Margin | 13,492 | 980 | 2,018 | 60 | 56 | 14,776 |
| 4 | Yoked | 18,284 | 3,126 | 6,134 | 50 | 40 | 11,765 |

The first three columns of scores count actual upper mistakes
out of 65,536 live, 16,384 late and 32,768 frozen answers.
Test 512 fresh fair scenes per layout outside its walks and
inherited history. Allow either common lower sign per cycle.
A path needs both exact lower rules with compatible signs.
Joint swaps require both answers right on 16,330 disagreements
with 512 donor scenes per layout. Noise swaps changed nothing.

At four flips, [comparing every live prediction](/home/user/data/research/column/exp_00089/transitions.log)
found 3,348 changed lower messages. Every one coincided with
Never temporarily using a different pair. Freezing fixed 4,885
upper answers and lost 481 where two lower errors had canceled
under XOR. By the end, every leader and probe output matched
Never.

Both the savings and timing criteria passed on the six replays
and two fresh layouts separately at every flip count. **At four
flips, neither fresh layout passed the absolute transfer limits.**
Margin stopped 13/16 cells there and saved 43.8% of active
training, against 47/48 and 62.2% on replays. Fresh upper test
errors were 1,516/8,192 for both Never and Margin and 2,520 for
Yoked. Only five of eight layouts met the full reliability
limits at four flips. All eight passed at one and two flips.

## Why four cells kept training

At 1,024, each [unfinished cell](/home/user/data/research/column/exp_00089/details.log)
had complete votes and its leader passed the function margin.
All four failed the input check. The top two senders were the
right pair and had the right table in every case.

| Cell | Leader's rule gap | Second input over third | Updates on leader | Updates on intended pair |
|---|---:|---:|---:|---:|
| 8402 L8 | 28 | 36 | 373 | 89 |
| 8901 L4 | 4 | 28 | 289 | 49 |
| 8901 L8 | 16 | 36 | 384 | 58 |
| 8902 L8 | 17 | 32 | 255 | 49 |

A large gap between functions on one pair says little about
the choice of inputs. Test whether a well-supported top-ranked
pair can safely replace a conflicting leader.

## Cost and reproduction

Every method used 65,536 upper reads and correctness bits per
flip count, plus 256 six-bit sign packets and 128 closure bits.
Never used 131,072 lower training checks and endpoint deliveries.
Margin and Yoked pay one continuing prediction read per saved
training scene. Counts below cover all eight layouts.

| Flips | Margin training checks | Frozen reads | Actual updates | Updates avoided | All pair evaluations |
|---:|---:|---:|---:|---:|---:|
| 1 | 53,504 | 38,784 | 44,550 | 64,298 | 157,824 |
| 2 | 41,728 | 44,672 | 29,656 | 63,704 | 151,936 |
| 4 | 55,552 | 37,760 | 31,612 | 43,004 | 158,848 |

Never used 196,608 pair evaluations at each count. Margin
performed 209, 163 and 217 additional sorts of the five costs
and 24 input scores for readiness. Peak active storage was 48
histories per layout. Final sampled learning and signaling
state occupied 4–15 kB for Margin and 37–39 kB for Never.
Training and logging across the three counts took 2.38 CPU
seconds for Margin, 4.00 for Never and 1.81 for Yoked, excluding
its prerequisite Margin run. The four inherited C80 networks
cost 65,536 earlier labels and 183,296 pair evaluations.
[Counts](/home/user/data/research/column/exp_00089/metrics.log) · [Resources](/home/user/data/research/column/exp_00089/001_margin_stop/resources.json)

CPU, Python 3.12.3, open probes. Plan `c6d1b3b4` preceded
implementation. Run `make run verify OUT=/tmp/c89-new` with
pinned C80 and C87. [92 focused tests](/home/user/data/research/column/exp_00089/tests-after.log)
passed. Self-review with [separate reconstruction](../dev/check_margin_stop.py)
[verified](/home/user/data/research/column/exp_00089/verify.log)
C87 replay, 694,784 training checks, 242,432 frozen reads,
488,272 updates, 1,474,560 probe forecasts and decisions.
A [repeat](/home/user/data/research/column/exp_00089/compare.log)
matched histories, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00089/browser.log)
checked 576 views at three widths.
[Source hashes](/home/user/data/research/column/exp_00089/source.sha256) · [Results](/home/user/data/research/column/exp_00089/results.sha256)
