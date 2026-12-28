# c/00092 · Can a supported input pair replace the current leader?

**Complete · 2026-12-28** · Source `c/00092` (`23d69350`) · [Plan](../tasks/00083-ranked-stop.md) · [Runner](../dev/ranked_stop.py) · [Reproduce](Makefile)

**All six replacements corrected a wrong rule immediately.
Only one changed the final result.** On the eight layouts
that motivated this test, that one repair prevented 506 upper
test mistakes. On four new layouts, the original learner
caught up after every replacement. Both methods missed the
same 524 answers there. The safety checks passed. The
predeclared test of a repeatable transfer gain failed.

[Inspect the six replacements](/home/user/data/research/column/exp_00092/001_ranked_stop/comparison.html) · [Scores](/home/user/data/research/column/exp_00092/001_ranked_stop/summary.json) · [Histories](/home/user/data/research/column/exp_00092/001_ranked_stop/evidence.json)

## What changed

[C89](../00089-margin-stop/README.md) left four wrong leaders
in place on noisy walks. Each learner already held the right
table on the two highest ranked inputs. Could those inputs
earn a stop even while another pair led?

Keep [C87](../00087-agreeing-readers/README.md)'s lower learners
and [C80](../00080-local-readiness/README.md)'s learned, frozen
upper XOR readers. Each lower target combines two hidden inputs
among 24 by XOR or XNOR. All cells predict before feedback.
Only the upper readers get correctness bits. Each recovers its
true answer and sends changes back to both lower cells.
Lower learners use the first answers to align signs around two learned cycles and
skip a lesson when only one of two readers reports a change.

Each active lower cell checks its leader and the least observed
alternative among six pairs. For each pair, compare five Boolean
functions that use both inputs, grouping complements. Count
disagreements with the inferred change and orient the table to
zero on the first scene. Rank inputs by how often they change
when both readers report changes.

Every 128 scenes through 896, before revising the four retained
inputs, check whether the two highest ranked inputs beat the
competition. Require the second to lead the third by at
least four counts. Require 32 or more accepted checks on the pair,
all patterns seen, a complete table and at least four fewer errors than the next
function. **Margin** requires this pair to lead already.
**Ranked** can freeze it whenever it is present and qualifies.
It uses only checks already paid for. Otherwise practice
continues unchanged. Scene 1,024 is diagnostic only.

## Four flips per step

Replay C89 exactly and add layouts 9201–9204 with new lower
wiring, signs, starts, walks and probes. These reuse the same
four inherited upper networks. After the first scene, flip
four distinct uniformly chosen inputs at each step. Live, late
and test errors count upper mistakes over 1,024 practice scenes,
the final 256 and 512 fresh fair scenes, respectively. Exclude
the layout's walks and inherited history from tests.

| Layouts | Method | Live | Last 256 | Test | Exact lower rules | Intact paths | Joint swaps |
|---|---|---:|---:|---:|---:|---:|---:|
| Eight replays | Margin | 13,492 | 980 | 2,018 | 60 | 56 | 14,776 |
| Eight replays | Ranked | 13,194 | 786 | 1,512 | 61 | 58 | 15,148 |
| Four new | Margin | 5,682 | 274 | 524 | 31 | 30 | 7,887 |
| Four new | Ranked | 5,636 | 274 | 524 | 31 | 30 | 7,887 |

Each layout supplies 8,192 live, 2,048 late and 4,096 test
answers, eight rules and eight paths. Allow a common sign
reversal per cycle. A path needs both rules with compatible
signs. Lower test errors fell from 1,009 to 756 on replays
and stayed at 262 on new layouts. Joint swaps require both
answers right on 16,330 replay and 8,288 new disagreements
with 512 donors per layout. Swapping noise never changed a vote.

Ranked froze 92/96 rules, all correctly. No replacement lost
an exact rule, intact path or correct test answer. Both methods
passed the [absolute quality checks](../tasks/00083-ranked-stop.md#decisions)
on the same eight layouts. Even after repair, 8901 missed
498/4,096 upper tests and exceeded the 10% limit. The other
three failing layouts each missed 502–524.

With **one or two flips**, neither arm made a replacement.
Both froze 96/96 rules at each count, preserved every path
and joint swap, and made zero lower or upper test mistakes.
Live upper mistakes were 12,770 and 10,584 respectively out
of 98,304. Neither made a mistake in the last 256 scenes.

## What improved and what held it back

| Cell | Ranked stop | Margin stop | Accepted checks on replacement | Function lead | Input lead |
|---|---:|---:|---:|---:|---:|
| 8404 L7 | 512 | 640 | 49 | 5 | 10 |
| 8901 L8 | 640 | — | 58 | 6 | 20 |
| 9202 L8 | 512 | 640 | 117 | 8 | 9 |
| 9203 L1 | 384 | 512 | 36 | 4 | 12 |
| 9203 L2 | 256 | 384 | 39 | 5 | 6 |
| 9204 L2 | 384 | 512 | 39 | 6 | 8 |

Of these six, only 8901 L8 stayed wrong under Margin. At 640
its leader had 215 accepted checks. The correct pair had 58,
with five errors against eleven for its next best function.
Replacing the leader corrected 253 lower test answers and both
readers benefited each time. On the other five cells Margin
recovered one block later.

Across all walks, [comparing every prediction](/home/user/data/research/column/exp_00092/errors.log)
found 201 changed lower messages. All were corrections under
the agreed signs. They fixed 373 upper answers and lost 29
where two wrong lower messages had previously canceled.

[Four Ranked learners](/home/user/data/research/column/exp_00092/details.log)
still used the wrong pair at the end. All four ranked the
right inputs first by scene 384 and kept them there. On 8402
L8 the function lead rose from three at 896 to seven at 1,024,
after the final stop opportunity. The other three collected
only one, zero and zero accepted checks on that pair over
the final 256 scenes. On 8901 L4 and 8902 L8 the correct table
led by just one. On 9202 L6 the best functions tied and left
three entries unresolved. A next test could direct the second
check to a strongly ranked pair still short of function evidence,
measuring whether other useful alternatives lose practice.

## Cost and reproduction

| Flips | Method | Active scenes | Lower checks | Frozen reads | Pair updates | All pair evaluations |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Both | 39,040 | 78,080 | 59,264 | 64,954 | 235,648 |
| 2 | Both | 31,488 | 62,976 | 66,816 | 44,872 | 228,096 |
| 4 | Margin | 40,320 | 80,640 | 57,984 | 45,608 | 236,928 |
| 4 | Ranked | 39,296 | 78,592 | 59,008 | 44,458 | 235,904 |

Totals include 98,304 upper reads per method and flip count.
Each run across 12 layouts costs 98,304 upper correctness bits,
384 six-bit sign packets and 192 closure bits. Endpoint
deliveries equal lower training checks. Each active scene scores
24 inputs per learner. Each pair update reads a previous
pattern and tests five functions. At four flips Ranked saved
1,024 active scenes, 512 in each group. It paid for 307 readiness
sorts and 307 extra pair lookups, sorting five costs 202 times.
Margin paid 315 sorts of each kind. Peak storage stayed at 48
pairs per layout. Sampled learning and signaling state reached
38–39 kB across the runs. Training and logging across all
counts took 3.39 CPU seconds for Margin and 3.11 for Ranked.
Four inherited networks cost 65,536 earlier labels and 183,296
pair evaluations. [Counts](/home/user/data/research/column/exp_00092/metrics.log) · [Resources](/home/user/data/research/column/exp_00092/001_ranked_stop/resources.json)

CPU, Python 3.12.3, open probes. Plan `67f02cbc` preceded code.
Run `make run verify OUT=/tmp/c92-new` with pinned C80 and C89.
[97 tests](/home/user/data/research/column/exp_00092/tests-after.log)
passed. [Separate reconstruction](../dev/check_ranked_stop.py)
[verified](/home/user/data/research/column/exp_00092/verify.log)
all active prefixes, 441,344 checks, 369,152 frozen reads,
309,718 updates, 1,474,560 probe forecasts and decisions.
A [repeat](/home/user/data/research/column/exp_00092/compare.log)
matched summary, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00092/browser.log)
checked 288 views at each of three widths.
[Source hashes](/home/user/data/research/column/exp_00092/source.sha256) · [Results](/home/user/data/research/column/exp_00092/results.sha256)
