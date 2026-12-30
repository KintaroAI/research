# F314 · How much unusual vocabulary should the tree practice?

**Complete · Four passed both screens**
· [Plan](../tasks/00302-subword-dose.md)
· [Study](../dev/subword_dose.py)
· [Tests](../dev/test_subword_dose.py)
· [Audit](../dev/audit314.py)
· Code `87c804bd` · `exp/00314`
· [Results](/home/user/data/research/llm-fundamentals/exp_00314/001_dose/verified.json)

**Eight replacements per training passage took exact recovery
from 49.95% to 89.99%.** Four, the primary intervention, reached
80.52%. Both prevented every previously measured complete loss of
a primary word. Both still failed on the original leaf messages.

## Make the target harder to guess

Use the exact [F296 Uniform](../00296-subword-prevention/README.md)
initial weights, optimizer, clips, schedule and 960,000 blocks of
64 training IDs. Select one, four or eight different positions
uniformly within each block. Replace each with a uniform draw from
all 10,000 subword IDs. **The changed text is both input and target.**
At evaluation all passages are clean. Exposure to unusual IDs,
amount of ordinary context and predictability of the task all
change together.

Four made 3,839,634 actual changes in 3,840,000 draws. Each ID
was drawn 311–465 times. Eight changed 7,679,250 of 7,680,000,
668–869 draws per ID. Both completed 30,000 updates on the
4090 in 822 and 630 seconds respectively. Other jobs overlapped.

## Read a 64-subword passage from one saved root

Use [F263](../00263-subword-recursion/README.md)'s 2,048 report
passages. A single pair of FP16 vectors costs 1,024 bytes,
versus 128 bytes as uint16 or 112 bytes at 14 bits per ID.
At test time only the root survives. All three downward steps
and the last text read use the same Transformer.

| Replacements | Correct tokens | Exact 64-ID passages | Exact rate | Primary vocabulary losses | Correct natural markers from 8 | From 64 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 98.28% | 1,023 | 49.95% | 813 | 4,358 | 3,853 |
| 1 | 98.63% | 1,169 | 57.08% | 274 | 4,842 | 4,156 |
| 4 | 99.52% | 1,649 | 80.52% | 0 | 5,239 | 5,009 |
| 8 | 99.79% | 1,843 | 89.99% | 0 | 5,239 | 5,125 |

Compared with zero, Four fixed 672 whole passages and broke
46. Eight fixed 842 and broke 22. Relative to one, the counts
were 536 and 56, then 700 and 26. At 32 IDs the new readers
achieved 99.56% and 99.90% exact. Replacing one slot at 64
cut token accuracy to 50.45–50.59%. Replacing both gave 1.38%.
Both cleared the absolute and one-replacement comparison gates.

## Remembering a word versus opening an old recording

A lost primary ID goes from at least 24/32 correct insertions
with [F259](../00259-subword-slots/README.md) to zero correct,
among 5,281 eligible IDs. The natural check uses one occurrence
of each of the 5,239 present in the open panel. All 5,239 were
correct from fresh leaves. The broader 7,808-ID first-occurrence
test still had six errors for Four and one for Eight. At depth
64, Four got 16/19 space-prefixed Kate cases and Eight all 19.
Both got all three unprefixed cases.

Sending the **old F259 bytes** instead for those 7,808 markers
gave just 31 and 36 correct. Accuracy on current writes alone
would have hidden that failure. [F320](../00320-subword-tworeaders/README.md)
tests old-packet practice. [F316](../00316-subword-doseroles/README.md)
tests role retrieval separately.

Five tests, original schedule and archive checks, fresh-process
replay, independent CPU recount and both shared suites passed.
One shared start and repeated open examples limit extrapolation.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00302-subword-dose.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
