# c/00025 · Can a local receiver survive occasional bad feedback?

**Complete · 2026-12-27** · Source `c/00025` · [Plan](../tasks/00016-noisy-feedback.md) · [Model](../dev/noisy_feedback.py) · [Makefile](Makefile)

**With 18 wrong feedback bits in 1,792 scenes, the original learner lost
every receiver in all eight noisy runs.** Counting local votes protected
every true pair and passed both gates. The tradeoff appeared when a reliable
shortcut broke. With clean feedback, recovery took 68–153 scenes with votes,
up from 1–4 with the original learner.

[Inspect a bad bit and replay the votes](/home/user/data/research/column/exp_00025/001_noise/comparison.html) · [Scores and decisions](/home/user/data/research/column/exp_00025/001_noise/summary.json) · [Messages, counts and tests](/home/user/data/research/column/exp_00025/001_noise/evidence.json)

At scene 853 in the default view, both learners answer correctly. Both
receive the opposite feedback. The same patch on cells 3 and 4 had returned
zero 58 times for Immediate and 13 times for Votes. Immediate now discards
its last receiver. Votes keeps the connection after just one disagreement
in 80 observations across the four patches.

## Experiment

Use the Challenge allocation from [Column 24](../00024-sparse-discovery/README.md).
The leading marker pair and a rotating challenger each ask up to four
local pairs of cells. A before B calls for AND of cells 1 and 2. Otherwise
the answer is NAND of cells 3 and 4. In the negative control a fair hidden
bit replaces cell 2 in the target. The learner sees six fair bits and
the six markers, makes one prediction, then gets one correctness bit.
That bit together with its binary guess identifies the reported answer.
Only the consulted banks and queried pairs receive that answer.

For each seed we drew 18 scene numbers without replacement and flipped
feedback there in every noisy run. The observations and true targets
stay fixed. All reported errors compare pre-update predictions with the
true targets. No test scores influence learning.

* **Immediate** retires a receiver at the first conflicting answer for
  a patch or when a complete table ignores either input.
* **Votes** stores zero and one counts for each of four patches. A strict
  majority fills an entry. A tie uses the bank's majority for prediction.
  For each of the ten Boolean functions that use both inputs, compute the
  number of observations it contradicts. Retire the receiver when the best
  function still contradicts at least `3 + floor(n / 32)` observations, for
  n local messages. This allows two early errors. We chose the long-run
  3.125% margin knowing that the experiment would flip about 1% of the bits.

Both methods retain the same order and pair priorities, with E/F preferred
over A/B in a tie. Neither can revive a retired connection. As the surviving
pairs change, their opportunities to receive a bad bit change too. Across
the eight noisy runs, the true pairs on Votes received 1–11 of the 18 flips
per run. The comparison measures the entire resulting learning process.

## Which connections survived?

The first 1,280 scenes use either a shortcut E/F matching the true cue
A/B with probability 7/8 or a perfectly matching shortcut. The last 512
use uniform marker orders. Every true receiver on Immediate retired on
a flipped bit in the noisy runs. A dash means cell 2 is hidden and no true
visible pair exists for that direction.

| Early shortcut | Seed | Input 2 | Cells 1 + 2 lost | Cells 3 + 4 lost | All 450 retired |
|---|---:|---|---:|---:|---:|
| 7/8 | 0 | Visible | 299 | 853 | 853 |
| 7/8 | 0 | Hidden | — | 853 | 853 |
| 7/8 | 1 | Visible | 482 | 377 | 482 |
| 7/8 | 1 | Hidden | — | 377 | 377 |
| Perfect | 0 | Visible | 797 | 853 | 853 |
| Perfect | 0 | Hidden | — | 853 | 853 |
| Perfect | 1 | Visible | 519 | 377 | 519 |
| Perfect | 1 | Hidden | — | 377 | 377 |

Immediate then fell back to the directional majority on E/F. It scored
50% on the final uniform test in every noisy run. In seven of those eight,
A/B had previously been the only cue with any surviving direction. That
alone did not guarantee a working pair for each rule.

Votes uniquely identified A/B and the correct visible pairs at the end of
all 16 runs. It scored 46,080/46,080 with both inputs visible. With one
hidden it declined the incomplete first rule and got 34,560/46,080 there,
the 75% ceiling, and 46,080/46,080 in the intact direction. Immediate reached
the same ceilings with clean feedback.

## Gate 1 · Intermittent shortcut

Votes passed all four clean and four noisy final checks, admitting the
second test. Stable is the first update from which the right cue and input
tables stayed selected and any hidden direction stayed empty. Unique is
the first update with just A/B left. For the last three columns the two
numbers are **Immediate / Votes**. Errors count all 1,792 scenes.

| Seed | Input 2 | Flips | Votes stable | Votes unique | Errors | Pair messages | Cue switches |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 774 | 1,112 | 133 / 248 | 3,783 / 6,592 | 29 / 62 |
| 0 | Visible | 18 | 752 | 861 | 594 / 296 | 2,531 / 6,326 | 40 / 69 |
| 0 | Hidden | 0 | 868 | 868 | 314 / 427 | 2,864 / 5,689 | 35 / 65 |
| 0 | Hidden | 18 | 820 | 820 | 598 / 442 | 2,424 / 5,671 | 34 / 65 |
| 1 | Visible | 0 | 864 | 986 | 135 / 263 | 3,752 / 6,523 | 35 / 60 |
| 1 | Visible | 18 | 776 | 860 | 638 / 294 | 2,287 / 6,454 | 27 / 58 |
| 1 | Hidden | 0 | 715 | 719 | 316 / 434 | 2,959 / 5,547 | 35 / 61 |
| 1 | Hidden | 18 | 704 | 704 | 671 / 466 | 2,112 / 5,427 | 37 / 82 |

Clean Immediate stabilized in 325–355 scenes. Its noisy runs never
stabilized. On this stream Votes made no mistakes during the final 512
scenes with both inputs visible, for either seed or feedback condition.

## Gate 2 · Perfect shortcut

E/F led Votes at scene 1,280 in all eight runs. Every Votes run recovered
within the 256-scene limit. Recovery and unique delays start at that shift.
The paired columns again show **Immediate / Votes**. A dash marks no recovery.

| Seed | Input 2 | Flips | Votes unique delay | Recovery | Last 512 errors | Total errors | Pair messages | Cue switches |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 222 | 2 / 142 | 1 / 39 | 12 / 69 | 4,691 / 7,222 | 1 / 1 |
| 0 | Visible | 18 | 231 | — / 151 | 261 / 35 | 499 / 63 | 3,012 / 7,200 | 25 / 2 |
| 0 | Hidden | 0 | 68 | 2 / 68 | 69 / 90 | 300 / 444 | 3,407 / 6,031 | 33 / 68 |
| 0 | Hidden | 18 | 57 | — / 57 | 266 / 85 | 562 / 430 | 2,421 / 5,856 | 39 / 63 |
| 1 | Visible | 0 | 212 | 1 / 153 | 1 / 50 | 10 / 73 | 4,704 / 7,312 | 1 / 2 |
| 1 | Visible | 18 | 191 | — / 139 | 258 / 38 | 574 / 61 | 2,449 / 7,235 | 30 / 2 |
| 1 | Hidden | 0 | 103 | 4 / 103 | 73 / 101 | 316 / 449 | 3,435 / 6,002 | 32 / 50 |
| 1 | Hidden | 18 | 91 | — / 91 | 241 / 95 | 614 / 439 | 2,187 / 5,967 | 35 / 52 |

## Limits and reproduction

Votes made more mistakes in **every clean run**. It spent more messages in
all comparisons. Each run received 1,792 bits and sent at most eight pair
messages per scene. The smaller message count on noisy Immediate partly
reflects running out of receivers. Protecting consistent connections also
protects a shortcut after a long period of agreement. The true rule was fixed
throughout. Two seeds and one known corruption rate leave open whether the
same tolerance works with other noise patterns or a changing true rule.

Run `make test run verify OUT=/tmp/column25` with Python 3.10+ on a CPU and
a new or empty directory. The [12 tests](../dev/test_noisy_feedback.py)
include ties, threshold boundaries and a collapsed learner. Every clean
Immediate result and trace matched its Column 24 digest. The [independent
check](../dev/verify_noisy_feedback.py) accumulated errors separately for
each candidate function, reproduced the decisions and checked 57,344
scenes, 14,400 receiver states, 150,072 messages and 15,482,880 test answers.
The [offline page](../dev/noisy_feedback.html.in) was checked at four widths
against 1,152 receiver snapshots. Two runs produced identical artifacts.
Checksums and a fresh replay from the archived evidence passed.
