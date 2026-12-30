# F318 · Can a linear translation preserve edits across readers?

**Complete · Translation failed**
· [Plan](../tasks/00306-subword-align.md)
· [Study](../dev/subword_align.py)
· [Tests](../dev/test_subword_align.py)
· [Audit](../dev/audit318.py)
· Code `c1f24229` · `exp/00318`
· [Results](/home/user/data/research/llm-fundamentals/exp_00318/001_align/verified.json)

**A linear conversion learned on 16,384 paired fragments failed
to transfer edits into Uniform.** It gave 0/2,560 exact changes
and reopened zero entire old messages. The reader trained with
a frozen word table retained more transferable structure. Even
there, one map could not reliably deliver both functions.

## Keep the nouns out of the fit

Use [F317](../00317-subword-borrow/README.md)'s two frozen
recipients. Give the old and new writers the same 16,384 distinct
training fragments, excluding every span containing one of the
twenty tested noun IDs. Neither evaluation nor reference sentences
occur in the fit. The original models can know those nouns.
These versions share initialization.

Flatten both 256-vectors. Fit a centered 512-by-512 regularized
linear map and mean offset. A second fit, Rigid, allows only an
orthogonal transform and offset. Rotate breaks the training pairs.
Save and reload each FP32 map, 1,050,624 bytes. To edit a **new**
packet, apply the matrix alone to the old difference vector.
To read an **old** packet, use the whole affine transform.
Normalize each slot, round to FP16 and use the recipient's decoder.
Full is primary. The old reader itself got every sentence right.

## Which information moved?

“Edit” requires the intended new noun and all seven surrounding
IDs unchanged. “Read” requires all eight IDs in the old sentence.
The two operations use the same map on the same panel.

| Reader | Map | Direction cosine | Edit | Position 4 | Position 5 | Read tokens | Read noun | Read exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 256 pairs | 0.164 | 0.00% | 0.00% | 0.00% | 3.87% | 0.35% | 0.00% |
| Uniform | 2,048 | 0.318 | 0.31% | 0.62% | 0.00% | 21.30% | 1.60% | 0.00% |
| Uniform | Full | 0.420 | 0.00% | 0.00% | 0.00% | 27.75% | 1.68% | 0.00% |
| Uniform | Rotate | 0.000 | 0.00% | 0.00% | 0.00% | 0.13% | 0.00% | 0.00% |
| Uniform | Rigid | 0.277 | 6.80% | 4.61% | 8.98% | 21.56% | 4.96% | 0.00% |
| Freeze | 256 pairs | 0.404 | 0.27% | 0.55% | 0.00% | 20.16% | 7.73% | 0.00% |
| Freeze | 2,048 | 0.742 | 53.20% | 71.41% | 35.00% | 63.58% | 54.73% | 1.17% |
| Freeze | Full | 0.799 | 57.93% | 70.62% | 45.23% | 65.93% | 61.25% | 0.70% |
| Freeze | Rotate | 0.007 | 0.00% | 0.00% | 0.00% | 0.78% | 0.00% | 0.00% |
| Freeze | Rigid | 0.677 | 76.02% | 82.89% | 69.14% | 58.38% | 62.11% | 0.12% |

For Uniform, Full fell 99.57 points [97.77, 100] behind its
own edit. It got the desired noun only 0.23% of the time and
introduced other damage in 14.57%. Untranslated edits already
gave 3.20%. All comparison lower bounds failed the gain test.

Freeze's Rigid fit came closest. It gained 27.19 points
[17.69, 36.72] over direct borrowing but remained 21.95 points
[7.73, 38.59] behind its own change. Across the eight test
names its exact changes ranged from 71.56% to 79.38%. It got
the noun right in 81.56% and damaged other text in 8.09%.
The higher cosine of Full did not predict the better edit.
The results file includes every name, position and comparison,
including unrelated and reversed edits.

No fit met the edit or reading criteria. Intervals use the
5,000 paired crossed resamples from [F288](../00288-subword-edits/README.md).
These are literal edits with known word and position, one start
and two related readers. Nonlinear conversions remain untested.

Five tests, exact prior read and edit replay, anchor and holdout
checks, physical map reload, same-device verification, independent
CPU solution and output audit and both shared suites passed.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00306-subword-align.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
