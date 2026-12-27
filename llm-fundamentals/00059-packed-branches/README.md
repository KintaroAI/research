# F00059 · How much can the same ranking buy with fewer bytes?

**Complete · 2026-12-27** · [Plan](../tasks/00046-packed-branches.md) · [Code](../dev/packed_branches.py) · [Direct lookup](../dev/packed_counts.py) · [Makefile](Makefile)

**90,535 more endings fit the same budget. All 15 quality checks passed.**
Repacking [F00057](../00057-branch-value/README.md)'s existing set left
every forecast unchanged. Spending the saved space on the next endings in
its ranking reduced the mean cost against the full tree to **0.00870 bits
per character** alone and **0.01903–0.01964** with the neural pairs.

[Inspect the tests and decode real records](/home/user/data/research/llm-fundamentals/exp_00059/comparison.html) · [Packed tree](/home/user/data/research/llm-fundamentals/exp_00059/retained.bin) · [Selection](/home/user/data/research/llm-fundamentals/exp_00059/selection.json) · [Results](/home/user/data/research/llm-fundamentals/exp_00059/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00059/audit.json)

## The same ranking and budget

We kept F00057's exact order of 1,200,872 nonroot contexts. It ranked
endings by divergence from the shorter forecast, weighted by training
count and divided by the **original** byte cost. We loaded those archived
scores, kept the original tie order and checked the order digest. We
never adjusted the ranking for the new encoding.

| Set including root | Contexts | Successors | Original bytes | Compact bytes |
| --- | ---: | ---: | ---: | ---: |
| Full | 1,200,873 | 1,935,421 | 38,836,401 | 22,152,236 |
| F00057 | 72,574 | 245,007 | 3,883,546 | 1,850,992 |
| Extended | 163,109 | 481,564 | 7,899,185 | 3,883,640 |

The original full tree set the cap at 3,883,640 bytes. We stored the root
and took ranked entries until the budget was exactly full. The next
entry would cost another 20 bytes. Against the **compact full tree**, the
extended set uses **17.53% of the bytes**, a factor of **5.70**. The
original format would need 7,899,185 bytes for the same extended set,
calculated from its original field sizes.

## Prediction quality

Each of four tests carries equal weight. Lower loss in bits per character
is better. **Cost** is the extended set's loss minus the full tree's loss.
**Saved** is F00057's loss minus the extended set's loss. The budgeted
tree had to stay within 0.03 on each mean and 0.05 on each test.

| Predictor | Full | F00057 | Extended | Cost | Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tree | 1.84785 | 1.88323 | 1.85655 | +0.00870 | 0.02668 |
| Tree + SG | 1.79271 | 1.84160 | 1.81235 | +0.01964 | 0.02924 |
| Tree + GS | 1.78384 | 1.83018 | 1.80287 | +0.01903 | 0.02731 |

S is Tiny Shakespeare and G is GPT-4 TinyStories. SG and GS identify the
order in which the frozen Winner pairs learned the sources. Each mixture
uses 75% tree and 25% neural probability. The pair's weights between its
two branches depend only on earlier answers.

| Test | Tree cost | SG cost | GS cost | Tree saved | SG saved | GS saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original S | -0.00005 | +0.01779 | +0.01735 | 0.02332 | 0.02782 | 0.02555 |
| Original G | +0.01861 | +0.02289 | +0.02184 | 0.03275 | 0.03241 | 0.03117 |
| Later S | -0.00158 | +0.01726 | +0.01712 | 0.02281 | 0.02808 | 0.02573 |
| Later G | +0.01780 | +0.02062 | +0.01983 | 0.02784 | 0.02866 | 0.02679 |

The extended set improved on F00057 in every comparison. The worst cost
against the full tree was 0.02289 on original stories with the SG pair.
The tree alone slightly outscored the full tree on Shakespeare. The
neural mixtures still gave better absolute means than the tree alone.

## What did the extra space preserve?

The mean length of the longest available match rose from 5.47 characters
in F00057 to 6.08 here, versus 7.37 for the full tree. The eight-character
match rate rose from 11.03% to 22.99%. The full tree reached 71.58%.
The extended tree lost some length on 121,240 of 185,856 targets.
Retaining the average score did not preserve the original paths.

The table groups targets by how often the preceding eight characters
occurred in training. The first three loss columns are tree alone. Costs
compare the extended set with the full tree for each predictor. These
slices pool positions, so the original tests carry twice the weight of
the later ones.

| Seen | Targets | Full | F00057 | Extended | Tree cost | SG cost | GS cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Never | 52,828 | 2.42359 | 2.46529 | 2.43165 | +0.00805 | +0.01953 | +0.01887 |
| Once | 17,500 | 1.82037 | 1.90314 | 1.86952 | +0.04914 | +0.06075 | +0.05922 |
| 2–3 | 19,043 | 1.69517 | 1.77308 | 1.72727 | +0.03211 | +0.04549 | +0.04404 |
| 4–7 | 19,941 | 1.63631 | 1.69150 | 1.64530 | +0.00899 | +0.02135 | +0.02085 |
| ≥8 | 76,544 | 1.58017 | 1.58618 | 1.57464 | -0.00553 | +0.00401 | +0.00371 |

**The rare group still suffered.** Among the 17,500 targets after an ending
seen just once, the extended tree kept that exact ending on only 356.
Costs exceeded 0.05 for both mixtures in this group. The quality checks
applied to entire probes. The mean result leaves an important limitation
for remembering rare examples.

| Length | Full contexts | F00057 contexts | Extended contexts | Extended successors | Extended bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 1 | 27 | 124 |
| 1 | 27 | 27 | 27 | 517 | 2,396 |
| 2 | 517 | 479 | 489 | 4,743 | 24,844 |
| 3 | 4,792 | 3,882 | 4,204 | 21,883 | 137,984 |
| 4 | 22,758 | 12,440 | 15,942 | 64,753 | 450,320 |
| 5 | 77,849 | 18,861 | 32,565 | 110,988 | 834,736 |
| 6 | 194,665 | 17,225 | 41,012 | 113,836 | 947,492 |
| 7 | 356,887 | 11,937 | 37,907 | 95,421 | 836,572 |
| 8 | 543,377 | 7,722 | 30,962 | 69,396 | 649,132 |

Level sizes include one final offset apiece. Add 40 bytes for the file
header. The extended tree has 17,258 contexts whose immediate parent
is absent. On 17,690 targets the lookup reached a retained context
after a missing parent. A missing length leaves the shorter prediction
unchanged and the search continues.

## What occupies the bytes?

The little-endian binary is directly searchable. The 40-byte header
stores the format marker and nine context counts. Sorted 64-bit keys
come first, then 32-bit offsets including a final offset for each length,
then the 32-bit successors. Each successor stores its character in the
low five bits and its count in the other 27. For example, a packed value
of 129 means four observations of character 1, the letter a.

Two adjacent offsets give the number of observed answers. Summing their
counts gives the total. The code reads only matching intervals in batches
of 512 without expanding a count table. The largest observed count,
319,253, fits 27 bits. Across all three trees the largest offset was 734,549. Encoding rejects
counts or offsets that would overflow.

[F00048](../00048-suffix-tree/README.md)'s full tree had already counted
both training texts once. The readout uses [F00049](../00049-cautious-branches/README.md)'s
fixed rule. Start uniform over 27 symbols. At each matching length,
give the preceding forecast weight eight times the number of distinct
answers. All retained counts are unchanged.

### Try the archived model

From this directory run `PYTHONPATH=../dev ../dev/venv/bin/python -B`
and paste the following. It needs only NumPy, the binary and the direct
lookup module. For the eight characters `once upo`, the longest retained
ending has length four and the highest-probability next letter is n.

```python
from pathlib import Path
import numpy as np
from packed_counts import validate, predict

blob = (Path.home()/'data/research/llm-fundamentals/exp_00059/retained.bin').read_bytes()
validate(blob)
symbols = ' abcdefghijklmnopqrstuvwxyz'
rows = np.array([[symbols.index(c) for c in 'once upo'+a] for a in symbols])
loss, depth, _ = predict(blob, rows)
print(symbols[loss.argmin()], np.exp2(-loss).sum(), depth[0])
```

## Scope and verification

We repeated [F00054](../00054-tree-after-learning/README.md)'s exact four
open probes and [F00056](../00056-prune-counts/README.md)'s decision rule
with no training. Scores cover targets 8 through 128 inside each 129-character
row. Each original test contributes 61,952 targets, each later test
30,976. The neural predictions use [F00053](../00053-long-absence/README.md)'s
final Winner branches, restricted to letters and space. The mixture starts
neutral on each probe. It observes every answer, including the first seven
in each row, and allows a 1/256 chance of switching after each answer.

The count budget excludes working space, training and ranking the complete
tree, and 4.29 MiB of neural weights per pair. This measures frozen
prediction storage on familiar open texts. We did not measure speed,
learning under a memory cap or retention on a new source.

Run `make test run verify page OUT=/tmp/F00059` here on CPU with a fresh
output directory. The Makefile locates the F00048, F00049, F00053,
F00054 and F00057 archives under `ROOT`. All 30 tests passed. Two full
verification passes, including one on the archived inputs, reproduced
the selections, bytes and results. Both the full tree and F00057's
retained set matched their previous loss digests exactly.

An [independent check](../dev/check_packed_branches.py) ranked with explicit
tie keys, counted bytes and compared every packed key, offset and successor
against the training table. A scalar reader walked all 185,856 targets
for each tree, checked 1,092 complete distributions and reproduced tree
and mixture losses within 0.000000000001 bits. Browser checks covered
15 predictor and test combinations and all 47 example successor records
at each of three widths.
