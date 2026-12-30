# F289 · Search while preserving earlier messages

**Complete · Both passed** · [Plan](../tasks/00277-subword-preserve.md)
· [Training](../dev/keep_reader.py) · [Runner](../dev/subword_preserve.py)
· [Tests](../dev/test_subword_preserve.py) · [Audit](../dev/audit289.py)
· Source `03a94f1b` · `exp/00289`
· [Results](/home/user/data/research/llm-fundamentals/exp_00289/001_preserve/verified.json)

**Practicing the current format alone left only 33.82% of old
subwords readable. Practicing the same examples through the
initial writer as well preserved 98.63%.** The protected model
could still match a story with a synopsis in 65.53% of hard pairs.

## Keep an earlier writer during training

Start each fit from [F263 Mean](../00263-subword-recursion/README.md).
Repeat [F284 Synopsis](../00284-subword-adapt/README.md)'s 8,192
contrastive updates. On 32 of the 256 active examples per update
also train the tree to reproduce its inputs by opening its own root.
Cycle through all 256 examples across eight epochs. Keep the relative
weight of reconstruction at four in both arms.

* **Current** practices the live writer's messages.
* **Both** splits that weight equally between the live messages
  and new messages made by a frozen copy of the F263 writer
  on the same inputs. Remove this copy at evaluation.

There is no extra archive of old text here. This uses multiple
epochs over a fixed corpus, a frozen teacher during training and
one change of objective. Long-term compatibility through repeated
changes remains open. Both also does extra computation.

## Reading one 1,024-byte root

Use 2,048 open report passages of 64 subwords. Old denotes the
initial writer or reader and new the final one. All intermediate
states are discarded before decoding. Both uses the same single
reader for both formats, without a flag to distinguish them.

| Training | Old → new | New → new | New → old | Exact old → new | Exact new → new |
|---|---:|---:|---:|---:|---:|
| Unprotected F284 | 14.41% | 0.58% | 0.96% | 0% | 0% |
| Current | 33.82% | 97.75% | 39.66% | 0% | 41.60% |
| Both | 98.63% | 97.23% | 84.42% | 57.23% | 33.25% |

The unchanged F263 read 98.28% of IDs and 49.95% of passages
exactly. Donor substitution left at most 1.39% of IDs correct in
either new arm. Maintaining backward compatibility did cost some
whole-passage accuracy on new messages.

## Finding the story and opening it

Use [F278](../00278-subword-expanded/README.md)'s 128 hard and
512 random episodes. Search with a projection of the root,
then open the selected root with the new reader. A projection can
be recomputed or cached at another 1,024 bytes per record. The
last column requires both the correct choice and every ID in the
destination, averaged across both directions on hard pairs.

| Training | Raw pair | Projected pair | Random four | Pair and exact text |
|---|---:|---:|---:|---:|
| Unprotected F284 | 63.87% | 67.29% | 98.75% | 0% |
| Current | 54.88% | 65.82% | 98.34% | 51.17% |
| Both | 55.08% | 65.53% | 98.39% | 47.46% |

Both scored 64.45% forward and 66.60% backward. Each side had
512 distinct hard keys. Its 95% paired interval against unprotected
Synopsis was −4.49 to +0.88 points, inside the five-point loss
allowance at the lower end. Against Current it was −1.86 to +1.17.
It beat the frozen projection by 5.86 points [2.54, 9.28] and
character trigrams by 4.49 [0.88, 8.06]. With perfectly located
targets it could have returned exact text on 70.90% of requests.
Uniform selection would have returned 35.45%. Its observed gain
was 12.01 points [9.62, 14.45] using 5,000 paired resamples of
whole episodes. These tasks use supplied synopsis supervision.

## Reproduce

Use the 4090 and the [listed inputs](Makefile). Five tests, the
first-step and partition checks, old and live path checks, full
evaluation replay, independent CPU recount and both shared suites
passed. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [setup requirements](../tasks/00277-subword-preserve.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
