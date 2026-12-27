# c/00024 · Can a few local comparisons discover the right branch?

**Complete · 2026-12-27** · Source `c/00024` · [Plan](../tasks/00015-sparse-discovery.md) · [Model](../dev/sparse_discovery.py) · [Makefile](Makefile)

**Testing a second cue helped when a reliable shortcut broke.** Challenge
settled on the right cue and inputs after 1–4 more scenes. Greedy took
35–296. With both inputs visible, Challenge made one mistake in the last
512 scenes of each run. Greedy made 129 and 128. Both eventually made
perfect predictions on the visible puzzle.

[Explore the shortcut and swap markers](/home/user/data/research/column/exp_00024/001_sparse/comparison.html) · [Scores and timelines](/home/user/data/research/column/exp_00024/001_sparse/summary.json) · [Scenes, messages and tests](/home/user/data/research/column/exp_00024/001_sparse/evidence.json)

In the viewer, compare the same puzzle at scenes 1,280 and 1,288. Try
swapping E/F. The target stays put. At 1,280 both learners follow the
irrelevant order. Eight scenes later Challenge follows A/B.

## Learning from one answer

[Column 23](../00023-find-the-cue/README.md) trained all candidate connections
and reserved scenes for ranking and validation. Here we learn continuously
on the same 1,792 scenes per seed. Six markers appear once each in varying
orders with blank gaps. A before B means AND of cells 1 and 2. Otherwise
the target is NAND of cells 3 and 4. In the hidden version, an independent
invisible bit replaces cell 2 in the target. All input bits are fair.

Each of the 15 temporal comparisons has two directions. Each direction
has 15 possible pairs of visible cells. A pair sends a two-bit symbol.
Its receiver records the answer for each of the four possible symbols.
A contradictory answer retires that receiver forever. A complete table
that ignores either input also retires. A cue leads by having the most
directions with surviving pairs, then the most with complete pairs. Within
a direction prefer the most filled entries, then the most observations.
Ties use reverse lexicographic order, putting E/F first and A/B last.

* **Greedy** asks the leading cue's observed direction for its best pair and
  up to seven least observed alternatives.
* **Challenge** asks for the leading pair and up to three least observed
  alternatives on each of two cues. The second cue rotates through the other
  surviving cues. Unused capacity stays idle.

The leading pair predicts. An unseen patch or empty bank uses that direction's
majority, defaulting to zero. One external correctness bit and the deployed
guess reveal the binary answer. Each consulted bank updates its majority
once and passes the answer to the queried receivers. Diagnostic tests see
the true rules. Their results never enter learning.

## When the shortcut was imperfect

E/F agreed with A/B with probability 7/8 for 1,280 scenes. All permutations
were then equally likely. Stable is the first completed update after which
the selected cue and parents stayed correct, including refusal of a hidden
parent. Unique counts when A/B became the only cue with any viable direction.
Errors count all 1,792 predictions before learning.

| Seed | Input 2 | Stable Challenge | Stable Greedy | Unique Challenge | Errors Challenge | Errors Greedy |
|---|---|---:|---:|---:|---:|---:|
| 0 | Visible | 350 | 315 | 447 | 133 | 153 |
| 1 | Visible | 325 | 298 | 455 | 135 | 145 |
| 0 | Hidden | 340 | 348 | 340 | 314 | 341 |
| 1 | Hidden | 355 | 360 | 355 | 316 | 339 |

Greedy settled sooner on both visible runs. Challenge made fewer mistakes
and was the only method to eliminate all alternative cues. It passed all four
cases by checkpoint 512 and at the end, opening the planned second test.

## When the shortcut was perfect for 1,280 scenes

Swap E and F whenever necessary to make their order agree with A/B in
the first 1,280 scenes. Keep the last 512 unchanged. Both methods preferred
E/F at the end of the perfectly correlated period. Challenge had two viable
cues left, A/B and E/F. Greedy still had all 15. The table measures delays
and mistakes from that point. Recovery allows unresolved alternatives.

| Seed | Input 2 | Recovery Challenge | Recovery Greedy | Unique Challenge | Errors Challenge | Errors Greedy |
|---|---|---:|---:|---:|---:|---:|
| 0 | Visible | 2 | 296 | 3 | 1 | 129 |
| 1 | Visible | 1 | 279 | 4 | 1 | 128 |
| 0 | Hidden | 2 | 41 | 2 | 69 | 82 |
| 1 | Hidden | 4 | 35 | 4 | 73 | 84 |

Challenge recovered strictly sooner on all four comparisons. In the two
visible runs it had already queried A/B on 585 and 640 scenes before the
shift. Greedy's first A/B observations came at scenes 1,535 and 1,524.
The alternative had learned while another cue was making every prediction.
With H hidden, even Greedy had queried A/B on 45 and 30 earlier scenes.
The hidden rule leaves irreducible uncertainty when cell 1 is on.

## Exhaustive checks

At seven checkpoints we crossed 720 orders under longer blank gaps with all
64 visible rows and both hidden values where applicable. In the perfect
shortcut test, the visible learners already got 31,680/46,080 at scene 1,280
on this uniform test. A/B and E/F agree on only half the orders. By 1,288
Challenge passed all four tests including unique cue and parent identification.

At the end both methods scored 46,080/46,080 with both inputs visible in
every condition. With H hidden both refused the A-first pair and got
34,560/46,080 there, the 75% ceiling. B-first remained perfect at
46,080/46,080. Greedy still had 7–15 cues with some surviving direction
and failed the ambiguity test in all eight runs. A surviving direction
alone does not imply a competing cue can solve the entire puzzle.

## Cost and limits

Counts in each cell are Challenge / Greedy. The retirement columns separate
contradictions from complete tables using fewer than two inputs. Switches count
changes in the cue used to predict consecutive scenes.

| Shortcut | Seed | Input 2 | Cue comparisons | Pair messages | Conflicts | Partial | Switches |
|---|---:|---|---:|---:|---:|---:|---:|
| 7/8 | 0 | Visible | 2,239 / 1,792 | 3,783 / 3,481 | 384 / 335 | 64 / 38 | 29 / 14 |
| 7/8 | 1 | Visible | 2,247 / 1,792 | 3,752 / 3,383 | 399 / 325 | 49 / 34 | 35 / 14 |
| 7/8 | 0 | Hidden | 2,132 / 1,792 | 2,864 / 2,644 | 387 / 378 | 62 / 29 | 35 / 24 |
| 7/8 | 1 | Hidden | 2,147 / 1,792 | 2,959 / 2,810 | 402 / 363 | 47 / 42 | 35 / 25 |
| Perfect | 0 | Visible | 3,075 / 1,792 | 4,691 / 3,482 | 395 / 336 | 53 / 38 | 1 / 14 |
| Perfect | 1 | Visible | 3,076 / 1,792 | 4,704 / 3,536 | 383 / 341 | 65 / 46 | 1 / 14 |
| Perfect | 0 | Hidden | 3,074 / 1,792 | 3,407 / 2,690 | 405 / 338 | 44 / 34 | 33 / 22 |
| Perfect | 1 | Hidden | 3,076 / 1,792 | 3,435 / 2,764 | 396 / 357 | 53 / 31 | 32 / 22 |

Each run used 1,792 external bits. Each pair message led to one internal
answer delivery. Challenge averaged 1.60–2.63 pairs per scene, 0.71–1.17%
of the 225 possible in the current directions. Both peaked at eight.
Challenge used more messages in every comparison. Column 23 used 308,224
two-bit messages and 461,824 one-bit messages on each original stream.
The learning and acceptance rules changed too. These counts exclude the
global ranking of cue summaries and storage for all 450 receivers.

The search space and tie priority are supplied. Testing the true cue last
deliberately makes serial search costly. This is a two-seed stress test.
It shows rapid recovery from a misleading correlation under reliable feedback.
A single bad answer could permanently eliminate the correct pair.

## Reproduce

Run `make test run verify OUT=/tmp/column24` in this directory with Python 3.10+
on a CPU and a new or empty output directory. All [12 tests](../dev/test_sparse_discovery.py)
passed. The [independent verifier](../dev/verify_sparse_discovery.py) reconstructed
activity by filtering possible Boolean functions and checked 28,672 scenes,
54,385 messages, 7,200 final receiver states and 7,741,440 test answers.
Repeated runs produced identical artifacts. Archive checksums passed.
The [offline viewer](../dev/sparse_discovery.html.in) was checked at four
widths against 12,544 recorded answers.
