# ts-00031 · Can a slow, irrelevant input win by staying quiet?

**Complete · 2026-12-27** · Source `exp/ts-00031` · [Plan](../tasks/00005-slow-decoys.md) · [CPU model](../dev/slow_decoys.py) · [Reproduce](Makefile)

**Yes.** In sparse AND, slowing down only the unrelated inputs took the previous rule from
32 correct pairs out of 32 to **zero** on both seeds. All 256 shortlist places went to decoys.
Accounting for each channel's own tendency to change restored every pair. The same correction
also found all pairs in changing XOR, where comparing raw signal levels failed.

[Inspect the actual signals](/home/user/data/research/thalamus-sorter/exp_00031/001_slow_decoys/comparison.html)
· [Scores and checks](/home/user/data/research/thalamus-sorter/exp_00031/001_slow_decoys/summary.json)
· [Histories, shortlists and learned tables](/home/user/data/research/thalamus-sorter/exp_00031/001_slow_decoys/evidence.json)

## What fooled the sorter

Open the comparison at receiver 1, seed 31001. Decoy 7 lights up in 142 of 512 rows in both
recordings. Gathering its flashes into one long stretch cuts its changes from 197 to two.
It now agrees with the receiver's change status on **463 of 511 transitions**. The two
real parents agree on only 69.9% and 66.3%. The decoy wins with 90.6%.

But the receiver itself changes just 48 times. Even independent channels with these rates
would match about 461.4 times. The two real parents beat their own expected match rates by
8.5 and 9.4 percentage points. The decoy beats its expectation by just 0.3 points.

[ts-00030](../00030-unknown-timing/README.md) counted both changing or both staying put as
a match. For individual change rates *p* and *q*, independent changes give a match fraction
of *pq + (1 − p)(1 − q)*. We subtract that expectation from the observed match fraction and
divide by twice the product of the two change flags' standard deviations. This equals the
**signed Pearson correlation of the change flags**. Constant flags get zero. The score needs
one change count per channel and one joint change count per candidate connection.

## Results

Paired entries give seeds 31001 and 31002, in order. Exact pairs count receivers that chose
both true parents out of 32. Test accuracy includes all 32,768 predictions per fit. The last
two columns refer to training with slow decoys.

| Task | Score | Ordinary exact | Slow exact | Decoy slots out of 256 | Test accuracy |
|---|---|---:|---:|---:|---:|
| Sparse AND | Levels | 32 / 32 | 32 / 32 | 90 / 89 | 100% / 100% |
| Sparse AND | Raw matches | 32 / 32 | 0 / 0 | 256 / 256 | 72.07% / 74.52% |
| Sparse AND | Centered changes | 32 / 32 | 32 / 32 | 120 / 128 | 100% / 100% |
| Changing XOR | Levels | 0 / 0 | 0 / 0 | 135 / 139 | 49.82% / 49.47% |
| Changing XOR | Raw matches | 32 / 32 | 31 / 32 | 116 / 122 | 98.40% / 100% |
| Changing XOR | Centered changes | 32 / 32 | 32 / 32 | 86 / 94 | 100% / 100% |

Raw matching still achieved 93.54% and 94.00% *training* accuracy on sparse AND with slow
decoys. The output is off about 94% of the time. Even on fair test inputs, always predicting
off averages 75%. Evaluating the actual wiring reveals failures that training accuracy hides.

For every condition with visible parents, the final learner recovered the correct pair
whenever both parents reached the shortlist. In AND, simple absolute correlation of the
levels also worked. In changing XOR it never offered both parents on either seed.

**Decision.** All seven [predeclared checks](../tasks/00005-slow-decoys.md#methods-and-decision)
passed on each seed. Keep centered changes as a candidate ranking rule for these tasks.
The evidence for correction comes mainly from AND. On XOR the advantage over raw matching
was one recovered pair in one seed.

## Controls and limits

When an independent hidden ring generated the outputs on the same schedule, scores across
all methods and speeds were **73.20–75.27%** for AND and **50.01–50.54%** for XOR, near or
below their constant baselines. All visible senders lack a direct link in this control.

Centering still assigned 161 and 163 of 256 shortlist places to the marked slow channels
in hidden AND, and 42 of 64 final connections on both seeds. Half the channels carry that
mark. **Each receiver must choose two inputs even when none is useful.** A next test would
let it refuse a connection if the fitted pair fails to beat a constant predictor on a
separate block of training data, before seeing the test rows.

This is a two-seed synthetic stress test. The manipulation deliberately makes the decoys
extremely persistent in sparse AND. Shared causes can also induce correlated changes.
The score alone cannot establish causality, and this experiment leaves stationary fair XOR
from ts-00030 unresolved.

## Matched histories and budget

- Randomly permute 64 sender addresses. A hidden ring of 32 drives 32 receivers, each from
  adjacent parents. Shuffle receiver addresses separately. Only the 512 rows of sender and
  receiver observations enter the learner. All labels and timing information stay outside it.
- For sparse AND, generate independent inputs with probability 1/4 of being on. For XOR,
  alternate that probability between 1/4 and 3/4 in jittered runs averaging 16 rows, half
  the time in each regime.
- In the slow version, reorder the ones of each of the other 32 senders into a randomly
  rotated contiguous stretch inside each uninterrupted regime. Check every within-regime count
  and every genuine input against the ordinary version. Use identical outputs and identical
  test rows for the matched fits.
- Rank all 64 senders per receiver. Levels uses 512 paired bits. Raw and centered changes
  use 511 transitions. Each method keeps eight senders and tries all 28 unordered pairs,
  using the [same four-entry majority tables](../dev/hidden_neighbors.py). Ties or missing
  entries give zero. Lower anonymous indices break tied rankings and equal training errors.
  The ranking counts could be accumulated online. The pair fitting uses the full history.
- Freeze the selected pair and table. Test on 1,024 new rows of independent fair bits
  including the decoys. Each seed shares those inputs across tasks and methods.

## Reproduction

Use Python 3.10 or newer and the standard library from this directory.

```bash
make test
make verify
make run OUT=/tmp/ts31-copy
make verify OUT=/tmp/ts31-copy
```

The default verification compares the generated JSON, [offline comparison](../dev/slow_decoys.html.in)
and checksums byte for byte with `~/data/research/thalamus-sorter/exp_00031/001_slow_decoys/`.
An [independent check](../dev/check_slow_decoys.py) recalculates the rankings, fits all
43,008 candidate tables and recounts 1,572,864 held-out predictions. The [tests](../dev/test_slow_decoys.py)
also cover the matched manipulation, scorer and decision criteria. Plain `make run` picks a
new numbered directory.
