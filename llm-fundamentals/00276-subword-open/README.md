# F276 · Opening a saved root to find related text

**Complete · Search failed the primary test** · [Plan](../tasks/00264-subword-open.md)
· [Reader](../dev/subword_open.py) · [Tests](../dev/test_subword_open.py)
· [Audit](../dev/audit276.py) · Source `ff72b202` · `exp/00276`
· [Data](/home/user/data/research/llm-fundamentals/exp_00276/001_open/verified.json)

**The Mean reader recovered 98.85% of hard passage IDs, yet opening
its summaries found the correct source in just 53.42% of matched
pairs.** Giving it the four true child messages instead reached
53.91%. Access to the original children changed little.

## A synopsis and two plausible passages

Use the first 16 IDs of a TinyStories synopsis to find IDs 33–96 of
the story. Also search in reverse. Each hard pair ties on overlapping
content stems. We amended the input before admission because
[F275](../00275-subword-synopsis/README.md) provided only 56 of the
64 required groups. [F278](../00278-subword-expanded/README.md) met
the unchanged criteria on six shards. Its fixed preview was reviewed
before scoring. Some facts lie outside the displayed excerpts.

Keep [Mean and Vector](../00263-subword-recursion/README.md) frozen.
Their saved 64-ID root costs 1,024 bytes. [Sign](../00270-subword-binary/README.md)
costs 64 bytes. A query costs 1,024 bytes for all three. Compare the
root directly to the query, or expand twice and take the highest
centered cosine among four predicted 16-ID children. Stored uses
the four actual messages at 4,096 bytes. Center each representation
on the open validation set, independently of the candidates. Unpacked
uses frequency-weighted ID cosine after entirely reconstructing both
texts. Original uses that exact rule on the input texts.

| Representation | Random four | Hard four | Hard pair | Exact-word pair |
|---|---:|---:|---:|---:|
| Mean root | 33.28% | 28.91% | 50.10% | 50.15% |
| Mean open | 34.38% | 28.91% | 53.42% | 51.65% |
| Mean stored | 34.55% | 28.52% | 53.91% | 52.99% |
| Mean rotated | 21.17% | 24.80% | 49.41% | 48.05% |
| Mean unpacked | 97.88% | 52.44% | 53.81% | 50.75% |
| Vector root | 30.83% | 28.52% | 51.66% | 50.90% |
| Vector open | 32.76% | 26.86% | 49.71% | 50.45% |
| Vector stored | 34.62% | 26.46% | 49.41% | 50.75% |
| Vector unpacked | 97.05% | 53.22% | 54.59% | 52.10% |
| Sign root | 40.97% | 33.01% | 50.68% | 49.55% |
| Sign open | 40.36% | 32.71% | 53.91% | 54.19% |
| Sign stored | 41.97% | 32.71% | 54.39% | 53.74% |
| Sign unpacked | 83.64% | 48.14% | 51.95% | 50.00% |
| Original | 97.36% | 51.66% | 53.71% | 50.30% |
| F258 input mean | 67.31% | 41.89% | 53.61% | 52.99% |
| F258 contextual mean | 93.46% | 59.18% | 61.82% | 60.33% |
| F278 trigrams | 96.62% | 58.89% | 61.04% | 60.33% |

Mean open scored 54.30% forward, 52.54% in reverse and 53.42%
overall [49.61, 57.23] on 1,024 matched decisions. The 95% paired
interval over the unopened root was −1.76 to +8.30 points and over
rotated addresses −2.05 to +10.16. Against trigrams it was −12.35 to
−2.88. Resample 128 whole episodes 5,000 times. Taking the average
child score gave 52.34% for Mean, 51.95% for Vector and 53.12% for
Sign. The 668 exact-word decisions overlap the full set. The ordinary
[F258 reader](../00258-subword-dense/README.md) is a useful reference.
Its small lead in one column over trigrams cannot establish an advantage.

## Was the detail there?

Hard-set reconstruction by subword, complete eight-ID leaf and entire
message, using only serialized bytes, in percent.

| Model | 16-ID synopsis | 64-ID story |
|---|---|---|
| Mean | 96.06 / 73.93 / 55.08 | 98.85 / 92.14 / 57.23 |
| Vector | 95.17 / 68.65 / 48.44 | 96.36 / 78.42 / 14.06 |
| Sign | 95.54 / 69.92 / 49.41 | 70.39 / 10.18 / 0 |

The unpacked lexical score on easy galleries approaches the original
for Mean. The same root could therefore support a much better search
than direct cosine when shared words distinguish the candidate. Test
a learned search function before discarding the representation.

## Reproduce

Use [Makefile](Makefile), RTX 4090, PyTorch 2.10.0+cu128, NumPy 2.4.2,
tokenizers 0.22.2 and the archived inputs. No fitting or exam access.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check the [controls](../tasks/00264-subword-open.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

All source, erasure, rotation, isolation, fresh replay, CPU recount
and full shared suite checks passed.
