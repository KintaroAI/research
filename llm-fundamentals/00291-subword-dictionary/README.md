# F291 · Learn a 96-byte vocabulary for the root

**Complete · Small gain, accuracy target missed**
· [Plan](../tasks/00279-subword-dictionary.md)
· [Wire](../dev/dictionary_root.py) · [Training](../dev/subword_dictionary.py)
· [Tests](../dev/test_subword_dictionary.py) · [Audit](../dev/audit291.py)
· Sources `0963a6db`, `31e06ea7` · `exp/00291`
· [Results](/home/user/data/research/llm-fundamentals/exp_00291/001_dictionary/verified.json)

**Learning the dictionary improved accuracy by 0.55 percentage
points over simple rounding.** It recovered 86.06% of subwords,
short of the 90% target, and only 14 of 2,048 complete passages.

## Same number of bits and training examples

Start three copies of [F263 Mean](../00263-subword-recursion/README.md)
on the 3090. Keep the same 40,000 updates as [F280](../00280-subword-trits/README.md)
with a 96-byte hard root and FP16 internal messages. Hybrid repeats
the mixed one-bit and two-bit rounding on this card. Fixed and
Learned split each of two vectors into 32 groups of eight values.
Each group uses a separate column slice of a 4,096-row dictionary,
shared by the two slots. Store 64 actual twelve-bit IDs. Only
Learned updates that dictionary, another 1,048,576 trainable
values. All three update the tree.

| Root | Before | After | Bits per ID ↓ | Exact groups of 8 | Exact passages | Same model with FP16 root |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 16.54% | 85.51% | 0.8769 | 38.17% | 9 | 95.14% |
| Fixed | 22.58% | 85.57% | 0.8761 | 38.19% | 5 | 96.72% |
| Learned | 22.58% | 86.06% | 0.8537 | 39.45% | 14 | 96.69% |

The learned advantage was 0.55 points [0.32, 0.77] versus
Hybrid and 0.50 [0.28, 0.69] versus Fixed. These 95% intervals
use 5,000 paired resamples of whole passages on one training seed.
Replacing a slot in Learned left 43.65% or 43.68% correct.
Replacing both left 1.40%. An FP16 root helped but still fell
short of the original F263 reader's 98.28%.

## Collapse and cost

Each arm used 2,048 distinct roots. No field was constant.
With only 2,048 examples, Learned used 1,060–1,598 symbols per
field and Fixed used 1,260–1,614. The largest share for one
symbol in any one field was 0.39% in both. Their sums of marginal
entropies were 667.40 and 671.03 bits. Hybrid's was 762.57.
These are sample statistics. All packets physically cost 768 bits.
The original text fits in 896 bits. Count the model and table
separately. [F282](../00282-subword-repair/README.md) includes
cheaper lossless text references.

Training times were 1,522 seconds for Hybrid, 1,761 for Fixed and
1,524 for Learned. Other jobs ran concurrently, so this does not
resolve speed differences.

## Reproduce

Use the 3090 and [listed inputs](Makefile). A setup gradient check
left accumulators on a different stream during CUDA graph capture.
The corrected check uses a disposable optimizer copy. Retained
the failure log. Before training F263 reproduced 99.74% of the
4090 choices. Five tests, optimizer checks, same-device replay,
independent dictionary assignment checks in FP64, CPU recount and
both shared suites passed. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00279-subword-dictionary.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
