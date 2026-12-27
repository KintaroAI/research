# ts-00029 · Finding the neighbors of an XOR cell

**Complete · 2026-12-27** · Source `exp/ts-00029` · [Plan](../tasks/00003-hidden-neighbors.md) · [CPU model](../dev/hidden_neighbors.py) · [Reproduce](Makefile)

**A connection can look unrelated over a whole recording even when it predicts reliably within
each part.** In one synthetic world, taking the magnitude of each correlation before averaging
across two time windows recovered 64 of 64 hidden pairs. Pooling the recording first recovered
one. Both methods tested 28 pairs per receiver. On a second world with the same rule and constant
input density, both recovered just one. That failure tells us when to look beyond correlation.

[Inspect the 64 receivers](/home/user/data/research/thalamus-sorter/exp_00029/001_hidden_neighbors/comparison.html)
· [Counts](/home/user/data/research/thalamus-sorter/exp_00029/001_hidden_neighbors/summary.json)
· [Signals and learned tables](/home/user/data/research/thalamus-sorter/exp_00029/001_hidden_neighbors/evidence.json)

Try **Changing XOR** with receiver 1. Switch from **Pooled eight** to **Split eight**, then
choose **Fair XOR**. The orange rings mark the two real inputs. Their identity was hidden during
selection and fitting.

## What cancels?

Each receiver lights up when its two parents differ. Suppose the other parent lights up
independently with probability p.

| Observed parent | Chance the receiver lights up | First half | Second half | Fair inputs |
|---|---:|---:|---:|---:|
| Off | p | 25% | 75% | 50% |
| On | 1 − p | 75% | 25% | 50% |

In the first half, seeing one parent light up increases the chance the receiver will light up.
In the second half the same event decreases that chance. The rule and wiring never change.
For receiver 1, input 4 had correlations +0.531 and −0.347 in the two halves and +0.095
overall. Input 36 had +0.531, −0.396 and +0.066. Once the shortlist includes both, the cell
can learn the same four-entry table in either environment.

With independent fair inputs, either parent alone has zero predictive value in the population.
An exhaustive pair search can still learn exactly which two inputs matter.

## What the learner gets

We shuffled 64 sender addresses around a ring and shuffled the 64 receivers independently.
Each receiver observes the consequence of one adjacent pair. Every trial supplies a row of
sender bits and the subsequent row of receiver bits. Each method sees the same training data.
No rule name, physical position, density value or true assignment enters the learner. A fixed
midpoint for the correlation windows coincides with the change by design.

For each proposed pair, fit one majority vote for each of 00, 01, 10 and 11. An unseen
combination or tied vote gives zero. Select the table with fewest training errors. Break
all ties by anonymous indices. Freeze the selected inputs and table before predicting on
1,024 fresh rows of independent fair bits. The table below counts exact unordered pairs out
of 64 and individual predictions out of 65,536. Each world starts fresh with the same wiring.

## After 256 training rows

| Search method | Pair trials per receiver | Changing XOR | Fair XOR | Fair AND | Independent results |
|---|---:|---:|---:|---:|---:|
| Two highest absolute correlations | 1 | 0 · 49.95% | 0 · 49.95% | 64 · 100% | 50.22% |
| Random eight | 28 | 0 · 50.08% | 0 · 50.29% | 0 · 74.95% | 50.03% |
| Eight by pooled absolute correlation | 28 | 1 · 50.79% | 1 · 51.09% | 64 · 100% | 50.15% |
| Eight by mean absolute correlation across halves | 28 | 64 · 100% | 1 · 50.89% | 64 · 100% | 50.02% |
| All pairs | 2,016 | 64 · 100% | 64 · 100% | 64 · 100% | 50.22% |

All [planned checks](../tasks/00003-hidden-neighbors.md#decision-and-stop-rules) passed. The
split shortlist gained 63 pairs over the pooled shortlist on changing XOR. At 256 rows, every
method that offered both true parents selected them. The failure happened in choosing candidates.
The ranking methods still inspect all 64 single channels. The 72-fold reduction in joint table
trials measures search work only. Only the random shortlist limits observation itself to eight
channels. Here it never included both true parents, consistent with a chance of 28/2,016 per cell.

AND provides a positive control. Both individual parents carry useful information. Always
answering zero already gives about 75% accuracy, so the random shortlist's high score alone
says little about finding the wiring. The negative control generates independent fair outputs
with no real parents. Full search fit 93.65% of those outputs with only 16 training rows and
predicted 50.16% on new rows. Searching more possibilities can produce convincing chance fits.

## How much data did the split need?

| Rows from each half | Pooled eight · pairs and accuracy | Split eight · pairs and accuracy | All pairs · pairs and accuracy |
|---:|---:|---:|---:|
| 8 | 1 · 50.34% | 13 · 60.46% | 55 · 92.56% |
| 32 | 4 · 53.06% | 60 · 96.84% | 64 · 100% |
| 128 | 1 · 50.79% | 64 · 100% | 64 · 100% |

These checks subsample the beginning of **both** halves of changing XOR. Even the first check
includes observations after the switch. The experiment does not measure online discovery time.
It uses one wiring and seed 20261227. It measures identification of local links from labeled
time order, with the neighborhood size and candidate rule family supplied. The 64 receivers
share inputs and their scores are dependent.

## Next

Keep the shortlist and pair budget fixed. Move density changes away from the midpoint without
telling the learner when they occur. Compare fixed windows with an online estimate that tracks
short-lived associations. Retain fair XOR and independent outputs as controls. Under genuinely
fair independent inputs, a mechanism needs joint evidence or an intervention to uncover the pair.

## Reproduction

Run in this directory with Python 3.10 or newer. No third-party packages or GPU are needed.
The [tests](../dev/test_hidden_neighbors.py) check selection against explicit rows and the
[recount](../dev/check_hidden_neighbors.py) reconstructs the saved tables and checks all
3,932,160 evaluation outputs across four worlds, three training sizes and five methods.

```bash
make test
make verify
make run OUT=/tmp/ts29-copy
make verify OUT=/tmp/ts29-copy
```

The first verification uses the archived directory
`~/data/research/thalamus-sorter/exp_00029/001_hidden_neighbors/`.
It regenerates the scores, evidence, [offline viewer](../dev/hidden_neighbors.html.in) and
checksums in memory and compares every byte. Plain `make run` chooses a new numbered output path.
