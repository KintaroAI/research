# F292 · Which subwords can still be read after recursive training?

**Complete · Regression confirmed** · [Plan](../tasks/00280-subword-integrity.md)
· [Runner](../dev/subword_integrity.py) · [Panel](../dev/integrity_panel.py)
· [Tests](../dev/test_subword_integrity.py) · [Audit](../dev/audit292.py)
· Source `3fecac06` · `exp/00292`
· [Results](/home/user/data/research/llm-fundamentals/exp_00292/001_integrity/verified.json)

**The tree lost the ability to copy many previously readable words,
even at the original eight-token leaf.** The aggregate report had
looked good. [F263](../00263-subword-recursion/README.md) Mean
restored 98.28% of running text from 64-ID roots. When each eligible
subword had one vote, it restored 73.58% from those roots on
first occurrences. These are different samples and weightings.

## A test that gives each word a vote

[F288](../00288-subword-edits/README.md) revealed a problem with
Kate. Exclude the 16 space-prefixed names from that test and require
at least 1,000 training occurrences. This leaves 5,281 distinct IDs.
Insert each ID at every position in four eight-ID sentences. Count
a **loss** only if the earlier reader copied the marker at least
24/32 times and the next reader never did. Apply the reverse test
for gains. For corroboration, take the first occurrence of each
represented ID in open report blocks. Check for an actual change
from correct to incorrect there too.

| Comparison | Losses | Gains | Losses present in stories | Confirmed there |
|---|---:|---:|---:|---:|
| F259 Mean → F263 Mean | 810 | 0 | 776 | 763 |
| F259 Vector → F263 Vector | 1,041 | 0 | 1,004 | 999 |
| F263 Mean → F279 Mean | 475 | 0 | 470 | 454 |

The primary Mean loss was 15.34% of eligible IDs. It cleared both
the 0.5% damage criterion and 50% natural corroboration. This is a
positive detection of damage. Zero hits in these contexts cannot
establish that a subword is impossible to recover in every context.

## Where the damage appears

Inserted measures the fraction of correct marker trials. Missed
counts eligible IDs with zero successes regardless of earlier skill.
The remaining columns use the 5,239 eligible IDs represented in the
natural panel, one observation each. Every opening starts from the
stored pair of vectors at the specified level.

| Reader | Inserted | Missed | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [F259](../00259-subword-slots/README.md) Mean | 99.75% | 5 | 99.75% | — | — | — | — | — |
| F259 Vector | 99.54% | 11 | 99.54% | — | — | — | — | — |
| F263 Mean | 78.94% | 822 | 83.15% | 82.40% | 80.38% | 73.58% | — | — |
| F263 Vector | 75.57% | 1,070 | 78.28% | 77.25% | 72.65% | 55.85% | — | — |
| [F279](../00279-subword-depth/README.md) Mean | 65.56% | 1,493 | 71.12% | 70.76% | 70.09% | 63.85% | 37.24% | 11.82% |

Across all 10,000 IDs F259 Mean missed 3,870 outright, many
before any hierarchical training. Of the 1,422 newly lost IDs
under the paired criterion, 611 occurred 100–999 times in training
and 811 occurred 1,000–9,999 times. None occurred at least 10,000
times. The natural first examples include “Fifi” read as “brave”
and “Wally” as “who”. F259 copied all 19 space-prefixed Kate
occurrences and three bare Kate occurrences. Both F263 readers
and F279 missed every one at every depth.

The tied embedding and output rows for the primary 810 losses grew
from mean norm 0.719 to 1.100, with before–after cosine 0.619.
For 4,089 intact rows the respective norms were 0.816 and 0.930,
cosine 0.688. Magnitude alone is a poor indicator of preservation.
A frozen input/output intervention can test how much of this is
attributable to the table. These checkpoint comparisons also change
training duration, objectives and sampling. They cannot isolate
recursion as the cause.

## Reproduce

Use [Makefile](Makefile) with F257, F259, F263, F279, a 3090,
PyTorch 2.10.0+cu128, tokenizers 0.22.2 and NumPy 2.4.2.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check the [requirements](../tasks/00280-subword-integrity.json).
The 256 F263 packets per arm differed from the 4090 archive.
Mean and Vector changed one and two choices respectively across
2,048 IDs. The other archived controls matched exactly.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Four tests, both shared suites, full inference replay and the
independent CPU recount passed. The full synthetic and natural
panels contain 320,000 markers and 7,808 observed types respectively.
All cases are open. The closed exam stayed sealed.
