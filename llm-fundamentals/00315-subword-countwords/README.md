# F315 · How far do word counts get?

**Complete · Matched the five-point margin**
· [Plan](../tasks/00303-subword-countwords.md)
· [Study](../dev/subword_countwords.py)
· [Tests](../dev/test_subword_countwords.py)
· [Audit](../dev/audit315.py)
· Code `c36df923` · `exp/00315`
· [Results](/home/user/data/research/llm-fundamentals/exp_00315/001_countwords/verified.json)

**A simple co-occurrence table reached 27.86% on eight-way word
grouping, near Adjacent at 26.30%.** The paired gap was +1.56
percentage points [−3.52, 6.90]. This clears the planned
five-point margin. The interval includes ties and advantages in
either direction.

## Same positive examples

Use [F299](../00299-subword-adjacent/README.md)'s 262,144 exact
offsets. Count every pair of IDs on opposite sides of its
64-to-16 split, in both directions. Repeated tokens count each
time. This gives 536,870,912 counts. Weight by positive pointwise
mutual information, normalize each row and average the token
features of each excerpt using inverse document frequency.
Subtract the validation mean. Rank by cosine. No example labels
or marker positions are supplied to the ordinary baseline.

CountsRotate shifts the second side by one row within each
256-row batch. Marker is an informed control. Give it just the
known target position on both sides and compare the corresponding
rows. Neural training also has an earlier writer, negative pairs
and eight passes.

## Swap the words for “thing”

Same 768 queries in 48 galleries as [F310](../00310-subword-breadth/README.md).
All markers differ within each true pair. Chance is 12.50%.

| Method | Intact | Neutral | Drop in points |
|---|---:|---:|---:|
| Trigrams | 14.19% | 15.43% | −1.24 |
| Neural Rotate | 9.38% | 11.07% | −1.69 |
| Neural Adjacent | 26.30% | 17.58% | 8.72 |
| CountsRotate | 18.62% | 14.84% | 3.78 |
| Counts | 27.86% | 16.41% | 11.46 |
| Informed MarkerRotate | 29.17% | 12.50% | 16.67 |
| Informed Marker | 65.89% | 12.50% | 53.39 |

Counts reached 27.86% [23.96, 31.90], 27.60% and 28.12%
in the two directions. The 95% intervals use 5,000 paired
resamples of galleries within orientation. The gap to CountsRotate
was +9.24 points [5.47, 13.02], to trigrams +13.67 [8.79,
18.55] and to neutral +11.46 [8.85, 14.19]. Neutralization
hurt Counts 2.73 points more than Adjacent [−1.69, 7.16].

The results can be explained in part by simple word associations.
They do not establish that the two methods use identical cues,
or that either understands the event. Even the informed rotated
baseline exceeds chance numerically. Supplying the word position
is a substantial intervention.

## Costs and checks

Of 10,000 IDs, 717 had no counts, but every evaluated position
had a usable feature. The intact count table had 9,653,226
occupied cells and 6,422,003 positive PMI entries. The dense
uint32 counts cost 400,000,000 bytes. FP64 features cost
800,000,000. The IDF weights and center each cost 80,000 bytes.
Each full excerpt vector costs 80,000 bytes versus 1,024 for
Adjacent. The saved Counts evidence costs 123,565,674 bytes
for both views, excluding the other channels. Peak run memory
was 1,303,124 KiB. No speed or reconstruction claim.

Seven tests, saved neural and trigram votes, deterministic replay,
a second CPU count algorithm, interval checks and both shared
suites passed.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00303-subword-countwords.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
