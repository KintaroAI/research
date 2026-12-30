# F310 · Do search keys generalize beyond four animal pairs?

**Complete · Adjacent passed, Protected missed**
· [Plan](../tasks/00298-subword-breadth.md)
· [Study](../dev/subword_breadth.py)
· [Methods](../dev/breadth_probe.py) · [Tests](../dev/test_subword_breadth.py)
· [Audit](../dev/audit310.py)
· Code `dfdb75d6`, `0b24ab8b`, `3d508d31` · `exp/00310`
· [Results](/home/user/data/research/llm-fundamentals/exp_00310/001_breadth/verified.json)

**With no category labels or episode filtering in its adaptation,
Adjacent matched a different word in the same group 26.30% of
the time.** Chance is 12.50%. [F284](../00284-subword-adapt/README.md)'s
Synopsis scored 34.90%, but its own reader recovered no complete
destinations. [F289 Both](../00289-subword-preserve/README.md)
achieved 26.43% correct selection **and** exact return.

## Hold out the excerpt, change the word

The initial [F309](../00309-subword-categories/README.md) sample
included 25 verbatim matches in training. We rejected it before
scoring. [F313](../00313-subword-filtered/README.md) supplied
768 different 16-ID excerpts with zero exact training matches.
The words themselves can be familiar. Each query sees eight
candidates, one containing another word in its group. No marker
positions enter learned keys. The frequency control knows them.

Compare whole galleries in both directions, with 5,000 paired
resamples stratified by orientation. “Neutral” replaces both
markers with “thing”. “Fixed” uses one common destination context
for all choices. “Moved” rotates markers over destination contexts
and follows their new locations. The latter two edits can make
unnatural text.

| Key | Intact | Neutral | Fixed | Moved | Exact read given location | Correct and exact |
|---|---:|---:|---:|---:|---:|---:|
| Character trigrams | 14.19% | 15.43% | 12.55% | 11.97% | — | — |
| Informed frequency | 19.01% | 12.50% | 19.01% | 19.01% | — | — |
| F258 input mean | 16.28% | 15.23% | 28.97% | 13.60% | — | — |
| F258 hidden mean | 28.12% | 19.92% | 50.20% | 17.13% | — | — |
| F263 Mean | 13.41% | 12.50% | 14.21% | 12.57% | 92.32% | 11.72% |
| F299 Rotate | 9.38% | 11.07% | 12.06% | 11.46% | 0% | 0% |
| F299 Adjacent | 26.30% | 17.58% | 39.00% | 18.92% | 0% | 0% |
| F299 Protected | 23.31% | 16.80% | 40.84% | 18.30% | 92.71% | 21.09% |
| F284 Next | 28.12% | 16.93% | 44.63% | 25.87% | 0% | 0% |
| F284 Synopsis | 34.90% | 14.58% | 35.55% | 29.19% | 0% | 0% |
| F289 Both | 28.91% | 14.45% | 32.75% | 25.50% | 91.80% | 26.43% |

## What the result supports

[Adjacent](../00299-subword-adjacent/README.md) reached 26.30%
[22.01, 30.60], 26.82% and 25.78% by direction. Seven groups
exceeded chance. All 768 keys were distinct. The paired margins
in points were +8.72 [5.73, 11.85] over neutral, +16.93
[11.59, 22.27] over Rotate, +12.89 [7.81, 18.23] over Mean
and +12.11 [7.62, 16.73] over trigrams. Hidden mean was
competitive at a gap of −1.82 [−6.77, 3.26] for Adjacent.
Synopsis led Adjacent by 8.59 [4.17, 13.02].

Protected missed the 25% condition despite 99.87% marker recovery
given the location. The stronger combined test therefore failed.
Both also restored 99.87% of markers. Their uniform-choice joint
controls scored 11.59% and 11.47%. In each case substituting a
different packet cut token accuracy from over 99% to 3.17%.

Search uses a projection of the same stored 1,024-byte FP16 root
opened by the corresponding reader. For raw roots the intact scores
were 22.92% Adjacent, 15.49% Protected, 12.50% Rotate, 23.57%
Next, 29.04% Synopsis and 18.10% Both. Packed IDs need only 28
bytes. A useful projection alone does not imply compression or
a general understanding of meaning. See [F312](../00312-subword-widerate/README.md)
for address sizes and [F315](../00315-subword-countwords/README.md)
for a simpler explanation.

Five tests, exact F299 replay, at least 99.10% earlier choice
agreement, same-card replay, independent CPU recount and both
shared suites passed. Single checkpoints, exploratory comparisons.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00298-subword-breadth.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
