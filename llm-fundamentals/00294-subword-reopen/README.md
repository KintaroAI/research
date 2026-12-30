# F294 · Can a reader tell which part of a summary to reopen?

**Complete · Routing passed, equal-cost comparison lost**
· [Plan](../tasks/00282-subword-reopen.md) · [Reader](../dev/subword_reopen.py)
· [Measures](../dev/subword_reopen_score.py) · [Tests](../dev/test_subword_reopen.py)
· [Audit](../dev/audit294.py) · [Viewer code](../dev/subword_reopen_view.py)
· Source `85cd3084` · `exp/00294`
· [Results](/home/user/data/research/llm-fundamentals/exp_00294/001_reopen/verified.json)
· [Explore eight passages](/home/user/data/research/llm-fundamentals/exp_00294/001_reopen/reopen-v1.html)

**The reader knew where to look.** After reading a 256-ID root,
opening the quarter with the most predicted mistakes raised accuracy
from 71.24% to 79.60%. Choosing randomly reached 78.01%. But if we
could decide how to spend both reads from the start, opening the two
halves immediately reached 92.46%.

## One extra packet

Freeze [F279 Trained](../00279-subword-depth/README.md). Start each
of the 512 open report passages from just the two-vector root and
generate every level down to text. At each text position estimate
the chance of an error as one minus the probability of the top
choice. Sum across each quarter. Rank before seeing the original
detail, the true text or any labels. Open the retained 64-ID packet
for the chosen quarter, replacing just that part of the text.

This added 21.41 correct IDs per passage on average while spoiling
0.023 previously correct positions. The ranking captured 79.35%
of the improvement available over uniform choice from an oracle
that sees true net gains. The lead over choosing uniformly was
1.59 points [1.48, 1.70]. It also beat each fixed quarter by 1.52
to 1.68 points and rankings from a different passage by 1.58.
All required lower bounds were positive on 5,000 paired resamples
of whole passages. No whole passage survived one extra opening.

## What if we can afford more?

The ranking stays fixed. Each packet below costs 1,024 bytes read.
Uniform averages over every eligible subset. Fixed coverage spends
the same number of packets to partition the text directly, using
the best measured fixed partition when several exist.

| Start | Extra quarters | Ranked | Entropy | Uniform | Oracle | Fixed coverage |
|---|---:|---:|---:|---:|---:|---:|
| Root | 0 | 71.24% | 71.24% | 71.24% | 71.24% | 71.24% |
| Root | 1 | 79.60% | 79.46% | 78.01% | 80.01% | 92.46% |
| Root | 2 | 86.88% | 86.78% | 84.78% | 87.37% | 95.45% |
| Root | 3 | 93.22% | 93.16% | 91.55% | 93.56% | 98.31% |
| Root | 4 | 98.31% | 98.31% | 98.31% | 98.31% | 98.47% |
| Two halves | 0 | 92.46% | 92.46% | 92.46% | 92.46% | 92.46% |
| Two halves | 1 | 94.58% | 94.53% | 93.93% | 94.91% | 95.45% |
| Two halves | 2 | 96.23% | 96.17% | 95.39% | 96.58% | 98.31% |

For three packets a half plus two quarters covers the text. For
four, just keep four quarter summaries. Reopening makes sense when
the root is already needed for something else, or when addressing
a particular detail rather than recovering everything. Only the
whole-passage comparison was measured here.

The adaptive root and its four retained branches cost 5,120 bytes
stored. All compared levels together cost 15,360 bytes. The actual
14-bit source takes 448 bytes and is exact. There is no net text
storage win. These results concern where to look under a read budget.

## Reproduce

Use [Makefile](Makefile), F257, F263, F279, a 3090, PyTorch
2.10.0+cu128 and NumPy 2.4.2. No training. Closed exam sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00282-subword-reopen.json) first.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Four tests, both shared suites, ordered and donor packet controls,
fresh replay, alternate probability reductions and CPU audit passed.
