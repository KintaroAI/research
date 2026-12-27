# F00056 · Can the count tree shrink tenfold?

**Complete · 2026-12-27** · [Plan](../tasks/00043-prune-counts.md) · [Code](../dev/prune_counts.py) · [Makefile](Makefile)

**The tree fit the budget and missed all 15 quality limits.** Keeping only
endings seen at least 29 times reduced the packed counts from 37.04 to
3.67 MiB. The average cost was 0.14139 bits per character for the tree and
0.13031–0.13299 with a frozen pair of Transformers. We allowed 0.03.

[Explore the results](/home/user/data/research/llm-fundamentals/exp_00056/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00056/summary.json) · [Retained counts](/home/user/data/research/llm-fundamentals/exp_00056/retained.npz) · [Audit](/home/user/data/research/llm-fundamentals/exp_00056/audit.json)

## Choose using only training counts

Take [F00048](../00048-suffix-tree/README.md)'s pooled tree after one
pass over Tiny Shakespeare (S) and GPT-4 TinyStories (G). For each ending
of zero to eight characters, count how often it appeared before an answer.
Keep all answers and their counts for every surviving ending. The shorter
endings retain their original counts even if longer ones disappear.

Each ending costs 13 bytes for its ID, total and number of distinct answers.
Each observed successor costs another 12 bytes for its ID and count.
The root counts toward the budget. Before loading the evaluation scores,
[the size calculation](/home/user/data/research/llm-fundamentals/exp_00056/selection.json)
set the cap at 3,883,640 bytes, one tenth of 38,836,401 rounded down.

* **Frequency cutoff.** At 28 observations we still needed 3,942,441
  bytes. At 29 we needed 3,849,393 bytes, the first cutoff that fit.
* **Depth control.** Keeping all endings through length four took
  1,636,551 bytes. Length five needed 4,984,568. The two methods have
  the same cap but spend different amounts.

## What did pruning cost?

Positive values are increases in bits per character against the corresponding
full tree. The mean gives all four open tests equal weight. The allowed
increase was 0.05 on each test and 0.03 on each mean.

| Test | Tree alone | Tree + SG pair | Tree + GS pair |
| --- | ---: | ---: | ---: |
| Original S | +0.12686 | +0.12911 | +0.12971 |
| Original G | +0.15631 | +0.13718 | +0.13126 |
| Later S | +0.13438 | +0.13477 | +0.13510 |
| Later G | +0.14802 | +0.13090 | +0.12517 |
| Mean | +0.14139 | +0.13299 | +0.13031 |

The pairs are the final Winner branches from [F00053](../00053-long-absence/README.md).
SG learned Shakespeare first and GS learned stories first. They contributed
25% of the probability, with 75% from the tree. The same frozen neural
forecasts were used for every version of the tree.

### Size and mean loss

Lower loss is better. The 2, 4 and 8 cutoffs were diagnostics fixed in
advance. None qualified for the size budget.

| Endings kept | Packed bytes | Retained | Tree alone | Tree + SG pair | Tree + GS pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 38,836,401 | 100.00% | 1.84785 | 1.79271 | 1.78384 |
| ≥2 | 22,399,951 | 57.68% | 1.85842 | 1.80325 | 1.79379 |
| ≥4 | 14,128,430 | 36.38% | 1.87667 | 1.82120 | 1.81128 |
| ≥8 | 9,124,720 | 23.50% | 1.90464 | 1.84839 | 1.83814 |
| ≥29 · budget choice | 3,849,393 | 9.91% | 1.98924 | 1.92570 | 1.91415 |
| Depth 4 · control | 1,636,551 | 4.21% | 2.05864 | 1.99793 | 1.97790 |

Keeping endings seen four or more times used 36.38% of the original
storage. Its largest mean cost was 0.02882, and its worst individual
cost was 0.03471. This gives a useful reference for a less aggressive
budget. The tenfold test still failed.

For the tree alone, keeping all endings through length four beat the
29 cutoff by 0.03105 and 0.03747 on the two Shakespeare tests. It cost
0.15850 and 0.18762 on stories. This suggests the value of a long match
varies by source. The comparison changes both the retained endings and
the amount of storage, so it cannot isolate the effect of length.

## What disappeared?

The longest available match shortened on 133,140 of 185,856 targets
(71.64%). Mean length fell from 7.37 to 5.72 characters. An eight-character
match was available on 71.58% of targets before pruning and 23.22% after.
These counts pool positions across tests, so the larger original tests
contribute twice as many positions as the later ones.

Group each target by how often the preceding **eight characters** appeared
in training, using the full counts. Each cost compares the 29 cutoff with
the full tree on that group. A repeated ending can contribute many targets.

| Seen in training | Targets | Shorter match | Tree cost | SG mix cost | GS mix cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Never | 52,828 | 43,273 | +0.16058 | +0.15468 | +0.15295 |
| Once | 17,500 | 17,500 | +0.24128 | +0.21537 | +0.21210 |
| 2–3 | 19,043 | 19,043 | +0.21859 | +0.20261 | +0.19931 |
| 4–7 | 19,941 | 19,941 | +0.21060 | +0.19299 | +0.18801 |
| ≥8 | 76,544 | 33,383 | +0.06823 | +0.06636 | +0.06392 |

The prespecified rare group, endings seen once, had the largest cost.
Mean length there fell from eight to 4.87. Even when the eight-character
ending was absent before pruning, 43,273 targets lost a shorter match.
Dropping only singletons across the tree cost 0.04723 on the once-seen
group, compared with 0.24128 at the budget cutoff. The extra cost came
from losing shorter matches on the way back to a surviving ending.

### Retained records by length

| Characters | Endings | Successors | Bytes |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 27 | 337 |
| 1 | 27 | 517 | 6,555 |
| 2 | 418 | 4,608 | 60,730 |
| 3 | 2,700 | 18,893 | 261,816 |
| 4 | 7,157 | 46,901 | 655,853 |
| 5 | 10,025 | 62,146 | 876,077 |
| 6 | 9,284 | 56,827 | 802,616 |
| 7 | 7,855 | 49,855 | 700,375 |
| 8 | 5,682 | 34,264 | 485,034 |
| Total | 43,149 | 274,038 | 3,849,393 |

## Controls and limits

[F00049](../00049-cautious-branches/README.md)'s smoothing starts from a
uniform distribution on lowercase letters and space. At each matching
length the shorter prediction receives weight eight times the number of
distinct answers. Missing contexts leave that prediction unchanged.

We reused [F00054](../00054-tree-after-learning/README.md)'s exact
rows, including [F00040](../00040-short-returns/README.md)'s later
passages. We scored targets 8 through 128 in each row of 129 characters.
Original tests contribute 61,952 targets each and later tests 30,976
each. Neither model reads across row boundaries. The neural mixture
weights carry across rows. Each probe starts with equal weights. Past
answers update those weights, including the first seven in each row,
with a 1/256 chance of switching branches at each step. The neural
probabilities use the same 27 possible answers as the tree.

This was a one-time reduction of a completed tree. Building the full
tree still required the original storage. Sizes cover the packed prediction
arrays and exclude workspace, file compression and the additional 4.29 MiB
of neural weights for a pair. We measured neither speed nor future learning.
Both orders use the same open texts. The results leave open whether another
selection rule could preserve more useful contexts within this budget.

## Reproduce and check

Run `make test run verify page OUT=/tmp/F00056` here on CPU with a fresh
output directory and the F00048, F00049, F00053 and F00054 archives under
`ROOT`. All 18 tests passed. The full-tree scores and neural predictions
reproduced F00054's digests and row means. Two verification passes,
including one using the published inputs, matched the recorded scores
and every retained array.

The [independent audit](../dev/check_prune_counts.py) checked the byte
thresholds by frequency histogram, checked every retained record and
recounted literal strings for all 185,856 targets. It checked normalization of 768
full distributions and reproduced all individual losses across the six
trees and three predictors to within 0.000000000001 bits. Browser checks
covered 75 views at each of three widths.
