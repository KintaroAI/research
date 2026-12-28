# c/00059 · Does an early lead survive a switch to random practice?

**Complete · 2026-12-28** · Source `c/00059` (`cf3fe4fb`) · [Plan](../tasks/00050-practice-timing.md) · [Code](../dev/practice_timing.py) · [Reproduce](Makefile)

**Switching to random practice after 64 steps preserved an accuracy
lead at 256 on both seeds. Random then caught up.** At 4,096
Early trailed Random by three and four correct pairs out of 4,096.
It still beat continuing Periodic by 27 and 40 pairs and had much
lower Brier. Keep Random as the long-run reference.

[Explore each checkpoint](/home/user/data/research/column/exp_00059/001_timing/comparison.html) · [Scores and matched cases](/home/user/data/research/column/exp_00059/001_timing/summary.json) · [Decisions and snapshots](/home/user/data/research/column/exp_00059/001_timing/)

## What changes after 64?

Revisit [C58](../00058-live-practice/README.md)'s seeds 44 and
45 with original votes. **Random** takes the first of eight fresh
noisy scenes. Each group sums the variance of the cells' votes
over four labels. **Periodic** takes the scene with highest mean
score across groups, using the first tie, and switches to Random
every fourth step. **Early** uses Periodic only on steps
1–64. **Late** uses it only on steps 4,033–4,096. Otherwise they
take the same examples as Random.

All policies score every scene before feedback. Each run uses
4,096 requests, 8,192 local answers and 32,768 cell updates.
At each checkpoint the two groups of four cells vote on the
same 4,096 held-out scenes. Multiply the two local distributions.
Lower joint Brier is better. A pair is correct if both choices
are right. Differences below are Early minus Random.

| Seed | Step | Early correct | Random correct | Difference | Brier difference |
|---|---:|---:|---:|---:|---:|
| 44 | 64 | 3,453 | 2,958 | +495 | +0.04011 |
| 44 | 256 | 3,824 | 3,164 | +660 | −0.00992 |
| 44 | 1,024 | 3,853 | 3,854 | −1 | −0.02236 |
| 44 | 4,096 | 3,850 | 3,853 | −3 | −0.00202 |
| 45 | 64 | 3,993 | 3,889 | +104 | +0.05470 |
| 45 | 256 | 4,051 | 4,047 | +4 | −0.00265 |
| 45 | 1,024 | 4,056 | 4,053 | +3 | +0.00053 |
| 45 | 4,096 | 4,046 | 4,050 | −4 | +0.00207 |

## Did Early lose what it had learned?

**Most of the original wins became shared successes.** Track the
scenes where just one of Early and Random was right at 64. The
middle four columns partition those scenes at 4,096. The last
counts cases the initial winner got right at 64, 256, 1,024
and 4,096. We cannot see intervening mistakes.

| Seed | Right at 64 | Both | Early only | Random only | Neither | Right at all four |
|---|---|---:|---:|---:|---:|---:|
| 44 | Early only | 823 | 0 | 0 | 85 | 798 / 908 |
| 44 | Random only | 344 | 0 | 1 | 68 | 12 / 413 |
| 45 | Early only | 139 | 1 | 2 | 12 | 140 / 154 |
| 45 | Random only | 42 | 0 | 1 | 7 | 40 / 50 |

**Different examples accounted for the lead at 256.** On seed 44 at
256, Early alone was right on 769 scenes and Random alone on 109.
Just 11 of the 769 had been Early-only successes at 64. Random
lost 889 correct pairs while gaining 1,095. Looking back at its
right field, recognition of label 1 jumped from 36 to 1,075 of
1,086 while label 3 fell from 933 to 80 of 990. Label 3 had
received 40 more examples. By 1,024 it was back to 918 correct.

## Does timing matter at the end?

Each window allows 48 guided choices. Changed counts actual
selections different from Random. Minimum is the least practice
of any pattern on each side. Worst is the lowest accuracy among
the eight patterns.

| Seed | Policy | Changed | Brier | Correct | Min left / right | Worst |
|---|---|---:|---:|---:|---|---:|
| 44 | Random | 0 | 0.11448 | 3,853 | 1,008 / 998 | 87.75% |
| 44 | Periodic | 2,663 | 0.20738 | 3,823 | 576 / 496 | 84.62% |
| 44 | Early | 40 | 0.11246 | 3,850 | 1,014 / 1,001 | 87.75% |
| 44 | Late | 40 | 0.12201 | 3,782 | 1,000 / 993 | 78.08% |
| 45 | Random | 0 | 0.02147 | 4,050 | 954 / 993 | 98.04% |
| 45 | Periodic | 2,698 | 0.11107 | 4,006 | 330 / 822 | 92.95% |
| 45 | Early | 42 | 0.02355 | 4,046 | 960 / 994 | 98.14% |
| 45 | Late | 46 | 0.02155 | 4,039 | 945 / 984 | 96.48% |

Early missed the planned zero-cost match against Random on both
seeds, by less than 0.1 percentage point in accuracy. Brier moved
in opposite directions. Early got 68 and seven more pairs right
than Late but had higher Brier on seed 45, leaving the timing
preference inconclusive. These are two stationary streams reused
from C58. The early lead is a control check on known data.

**Next proposal.** Use [C56's swaps](../00056-prototype-swaps/README.md)
at 64 and 256 to check whether label votes or changes in winning
prototypes explain the temporary loss of right label 3. Inspect
all labels and both seeds because we noticed this case after scoring.

## Checks

Use Python 3.12.3 and PyTorch 2.10.0 in the column environment, one
CPU thread per run. Run `make test verify` here against the archive
or `make run verify OUT=/tmp/c59-fresh` with an unused path. Set
`CONTROL` to the [C58 directory](/home/user/data/research/column/exp_00058/001_live/)
if relocated. The closed exam stayed sealed.

- The [15 tests and run](/home/user/data/research/column/exp_00059/run.log) checked both controls against C58, including original scores and states. Early matched Periodic through 64. Late matched Random through the extra unscored snapshot at 4,032.
- A [separate reconstruction](../dev/verify_practice_timing.py) using the C54 audit cell [verified](/home/user/data/research/column/exp_00059/verify.log) all 32,768 choices, 56 states, 48 tests and matched outcomes. This was a self-review.
- A [fresh run](/home/user/data/research/column/exp_00059/repeat.log) matched all files byte for byte. [Offline browser checks](/home/user/data/research/column/exp_00059/browser.log) covered the [viewer](../dev/timing_page.py) at seven widths and all 48 settings.
