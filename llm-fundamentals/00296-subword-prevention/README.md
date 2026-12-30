# F296 · Can recursive training preserve individual subwords?

**Complete · Fewer losses, both retention screens missed**
· [Plan](../tasks/00284-subword-prevention.md)
· [Training](../dev/subword_prevention.py) · [Counts](../dev/prevention_panel.py)
· [Tests](../dev/test_subword_prevention.py) · [Audit](../dev/audit296.py)
· Source `16f675fd` · `exp/00296`
· [Results](/home/user/data/research/llm-fundamentals/exp_00296/001_prevention/verified.json)

**One random replacement per 64 IDs improved ordinary passage
accuracy and prevented 540 of 813 vocabulary losses.** It introduced
one new loss. Freezing the input and output text rows preserved even
more words at the leaf but hurt passage reading. Neither approach
kept old leaf packets readable.

## Same 30,000 steps on the 4090

Start both fits at [F259 Mean](../00259-subword-slots/README.md).
Use [F263 Mean](../00263-subword-recursion/README.md)'s exact
initialization, starts, learning rates and tree objective, with 32
blocks per update. The original training is the Reference.

* **Uniform** replaces one uniformly drawn position per block
  with a random vocabulary ID, as both input and target. It learns
  to copy these IDs. Of 960,000 draws, 959,920 changed the text.
  Every ID received 60–135 extra presentations.
* **Freeze** keeps the natural stream. Set gradients on the 10,000
  tied text rows to zero before clipping. Their moments and weights
  remained fixed. Clipping on the other parameters can change.

## What survived?

Use [F292](../00292-subword-integrity/README.md)'s four insertion
contexts and eight positions. A loss means F259 got at least 24/32
correct and the later leaf got zero. In 5,281 nonactor vocabulary
IDs with at least 1,000 training occurrences, this card reproduced
813 losses against 810 on the 3090. The absolute limit is 162.
For the natural test, read one occurrence of each of the 5,239
primary IDs present in the open panel.

| Reader | Primary losses | All losses | Natural at 8 | Natural at 64 | Correct in old 8-ID packets |
|---|---:|---:|---:|---:|---:|
| Original F259 | — | — | 99.75% | — | 5,226 |
| Reference | 813 | 1,426 | 83.18% | 73.54% | 33 |
| Uniform | 274 | 805 | 92.42% | 79.33% | 38 |
| Freeze | 144 | 609 | 94.98% | 60.91% | 224 |

Freeze got 4,976 natural leaf markers correct. The 95% gate
required 4,978. Of 19 instances of space-prefixed Kate,
the original recursive reader recovered zero. Uniform got 19
at eight and ten at 64. Freeze got 19 and five. None of the
three recovered any of three unprefixed instances at 64.

## Fresh text at 64

| Reader | ID accuracy | Exact / 2,048 | Bits per ID | Corrected IDs | Newly wrong IDs |
|---|---:|---:|---:|---:|---:|
| Reference | 98.28% | 1,023 | 0.1882 | — | — |
| Uniform | 98.63% | 1,169 | 0.1613 | 1,055 | 589 |
| Freeze | 95.75% | 437 | 0.3426 | 789 | 4,107 |

The 1,024-byte roots held 64 IDs. Uniform repaired 281 previously
imperfect passages and broke 135 perfect ones. Freeze repaired 48
and broke 634, missing both text margins. All donor checks passed.
The natural marker panel weights each type once. Here common words
contribute repeatedly. The panels can overlap.

One seed. Replacements change exposure and context together.
The old-packet column decodes the same F259 bytes after changes
to the tree. For the separate task of keeping archived recursive
messages useful, see [F289](../00289-subword-preserve/README.md).
[F314](../00314-subword-dose/README.md) increases uniform practice.

## Reproduce

Use the [listed inputs](Makefile). Six tests, initial-state and
optimizer checks, fresh GPU replay, independent CPU checks and
both shared suites passed. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00284-subword-prevention.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
