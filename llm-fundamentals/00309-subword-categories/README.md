# F309 · Eight new word groups in separate stories

**Complete · Failed the training overlap check**
· [Plan](../tasks/00297-subword-categories.md)
· [Selection](../dev/subword_categories.py) · [Audit](../dev/audit309.py)
· [Tests](../dev/test_subword_categories.py)
· Source `b1182655` · `exp/00309`
· [Results](/home/user/data/research/llm-fundamentals/exp_00309/001_categories/verified.json)
· [Excerpts](/home/user/data/research/llm-fundamentals/exp_00309/001_categories/review.txt)

**Twenty-five of 768 excerpts appeared verbatim in training.**
Stop before any model comparison. Distinct stories still shared
short passages, as in [F311](../00311-subword-recheck/README.md).
Keep this panel for auditing.

## What passed

Use three open TinyStories shards from [F268](../00268-subword-holdout/README.md).
Exclude 2,571,250 canonical document identifiers. Build groups
for vehicles, clothing, instruments, furniture, prepared food,
weather, family and tableware. Use four different single-ID words
per group. The two sides of each gallery have different words
for the same group and share no other screened content stem.

Of 414,879 candidate windows, the least supported word and
position was violin at index 11 with 300 possible documents.
Deterministic hash priority filled all 48 galleries without
backtracking. All 768 excerpts came from different stories.
Each ordered pair occurred twice in each orientation, with
markers at positions 4 and 11. Replacing all markers with
“thing” left 768 different inputs. Reviewing examples showed
ordinary story fragments and some compound expressions such
as “train tracks” and “storm cloud”. No manual exclusions.

## What failed

Check all 16-ID windows in the following sources. Counts are
selected excerpts with any hit, including exact token boundaries.

| Source | Starts searched | Hits |
|---|---:|---:|
| [F257](../00257-subword-corpus/README.md) training | 396,669,286 | 25 |
| [F281](../00281-subword-matched/README.md) passages | 13,045,760 | 2 |
| Passage and continuation boundary | 3,993,600 | 0 |
| Continuations | 266,240 | 0 |
| Synopses | 266,240 | 0 |

Both passage matches were among the 25 training matches.
Examples among the 25 mention going to the park
or playing in rain. Keep the zero-hit requirement. Rebuild
before [F310](../00310-subword-breadth/README.md) by excluding
identical sequences and rerunning all checks without seeing
model choices. Shorter phrases and individual words may recur.

## Reproduce

Use the [listed inputs](Makefile). Seven tests, deterministic replay,
and both shared suites passed. The independent CPU audit
reproduced every hit and the negative decision, then stopped
`make verify` with `F309 blocked by exact training matches`
as designed. This guard stays active.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check [requirements](../tasks/00297-subword-categories.json), then run

```sh
make run
# Expect rejection after the CPU recount of training hits.
make verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
