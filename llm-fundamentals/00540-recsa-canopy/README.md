# F540 · Learned parent summaries on 49,152 passages

**Negative** · [Plan](../tasks/00528-recsa-canopy.md) ·
[Checks](../tasks/00528-recsa-canopy.json) ·
[Previous search](../00538-recsa-chain/README.md)

The learned recursive summary reached two more sources than averaging
at 1,342 comparisons per question. It placed eight fewer correct
sources first. Both effects were uncertain. Reducing the search
budget from 2,684 to 1,342 cost **41 first hits** relative to the
wide average tree, beyond the allowed loss of 30.

## Results

For each open story the archive contains a record of 128 earlier
subwords. Skip 96, then use 96 as the question. Each leaf holds
the sum of the two directions for consecutive halves of one
record. Reuse F538's 14-level layout, leaf keys and final scores.
Only the operations above the groups of three records change.
Local corrects the underlying means at every level. Recursive
passes its corrections to the next merge. Both have 49,536 shared
parameters. Each of the 3,072 questions runs on both banks.
The address test uses only the bank containing its true record.

| Comparisons | Summary | Reached | Among eight | First | Reached full scan's winner |
|---:|---|---:|---:|---:|---:|
| 398 | Mean | 1,113 | 972 | 587 | 1,625 |
| 398 | Local | 1,109 | 977 | 600 | 1,622 |
| 398 | Recursive | 1,098 | 968 | 600 | 1,573 |
| 734 | Mean | 1,449 | 1,185 | 684 | 2,035 |
| 734 | Local | 1,436 | 1,169 | 677 | 2,041 |
| 734 | Recursive | 1,424 | 1,154 | 665 | 2,003 |
| 1,342 | Mean | 1,783 | 1,314 | 745 | 2,400 |
| 1,342 | Local | 1,782 | 1,313 | 734 | 2,382 |
| 1,342 | Recursive | 1,785 | 1,314 | 737 | 2,364 |
| 1,342 | Exchanged siblings | 944 | 711 | 442 | 1,246 |
| 2,684 | Mean | 2,132 | 1,412 | 778 | 2,707 |
| 2,684 | Local | 2,134 | 1,431 | 790 | 2,718 |
| 2,684 | Recursive | 2,131 | 1,424 | 794 | 2,717 |
| 49,152 | Score all leaves | 3,072 | — | 816 | 3,072 |

At the primary width of 64, Recursive gained 87 and lost 85 on
reach, a net +2 [−23, 29]. It gained 35 and lost 43 first
positions, a net −8 [−25, 9]. The corresponding differences
for Local were −1 [−27, 26] and −11 [−28, 5]. The targets were
+60 and +30. Recursive versus Local was +3 [−11, 18] first
choices. At half the cost of Mean Wide, Recursive lost 41
[−61, −21] and Local lost 44 [−63, −25]. Brackets give paired
95% bootstrap intervals across 5,000 resamples within shard.

The gains at the smallest and largest widths were secondary
observations. Swapping siblings hurt strongly, so message content
does matter. The wide average tree already reaches **2,132** true
sources. In 1,354 of these cases a different record then outranks
the answer. Scoring every leaf finds only 816 correct first
choices. A different ranking rule could matter more here. Full
scan need not dominate a search which can omit a distractor.

## Training and costs

Each model saw 64 training banks of 3,072 records constructed from
four permutations of 49,152 separate training windows. The two
held-out banks together contain another 6,144. Neither records nor
questions overlap the test by exact sequence. Both ran 8,192
updates with the same minibatches. Evaluation used terminal weights.
Mean validation cross entropy over the nine trained levels fell from
2.19774 to 2.06099 Local and 2.05119 Recursive. The evaluation tree
asks the same operation to propagate through four additional levels.
Across both test banks, Recursive mean vector lengths were about
.69 just above the triples and .50–.52 at the last split. Local
went from .67 to .31. All messages remained finite.

Each bank stores 32,766 internal 128-vectors at two bytes per
component, 8,388,096 bytes alongside the unchanged leaf storage.
Each learned operation replaces 16,382 of those vectors. It adds
198,144 bytes of shared FP32 weights and 49,280 linear multiply-adds
per merge plus normalization, gating and nonlinearities. Writing
those replacements on one CPU thread took .139–.160 seconds
Local and .133–.144 Recursive across the two banks. These are single
observations excluding partition construction. Every lookup still
uses one 128-dimensional comparison per listed score. No time for
live updating or next-word prediction was measured.

## Reproduction

Use the [Makefile](Makefile) on the RTX 3090 and a fresh OUT.
Run `make test preflight`, check setup and admit, then `make run verify`.
Both initial and final development suites passed. The original Wide
choices and accessed records matched F538. Fresh replay checked all
checkpoints and recovered both score files exactly. The separate
[CPU audit](../dev/audit540.py) checked memberships, fitted messages,
all beams, scores, costs and paired decisions. One initialization,
reused open questions and a fixed scorer limit the conclusion.
