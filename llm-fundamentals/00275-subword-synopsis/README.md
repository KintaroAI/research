# F275 · Matching a synopsis to its story

**Complete · Insufficient hard episodes** · [Plan](../tasks/00263-subword-synopsis.md)
· [Sampler](../dev/synopsis_data.py) · [Scoring](../dev/synopsis_gallery.py)
· [Runner](../dev/subword_synopsis.py) · [Tests](../dev/test_subword_synopsis.py)
· [Audit](../dev/audit275.py) · Source `c163db4e` · `exp/00275`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00275/001_synopsis/verified.json)

**The hard set missed its minimum by eight episodes.** Of 42,236 eligible
records in data30–32, 19,042 shared a 16-ID substring with the F257
training stream and seven more repeated visible text. Of the 23,187
survivors, the grouping rule found 60 complete hard groups of four.
Four were reserved for the pilot, leaving 56 against a minimum of 64.
We kept the cases and measured the surface controls. No learned reader
was evaluated. [F278](../00278-subword-expanded/README.md) extends
the sampling pool with unchanged eligibility.

## Why reserve a matched rival?

The first 16 subwords of a separate TinyStories synopsis point to
IDs 33–96 of the story. All four stories share the protagonist, source
and length band. The true pair must share at least two content stems.
On 512 random groups that rule alone makes the source easy to identify.
In a hard group two stories have identical shared stems with both
synopses in their pair. Only half of a tied vote goes to the source.

| Surface score | Random four | Hard four | Hard pair | Exact-word pair |
|---|---:|---:|---:|---:|
| Word Jaccard | 94.38% | 51.23% | 54.35% | 50.68% |
| Shared stems | 98.37% | 50.00% | 50.00% | 50.00% |
| Shared content words | 97.86% | 53.37% | 53.91% | 50.00% |
| Stem Jaccard | 98.54% | 50.00% | 50.00% | 50.00% |
| ID count | 91.47% | 49.37% | 53.68% | 51.20% |
| Weighted ID cosine | 97.78% | 52.68% | 54.02% | 51.03% |
| Character trigrams | 96.03% | 59.82% | 60.27% | 59.59% |

Count both directions. Random has 4,096 decisions, hard has 448,
including 292 tied even on unstemmed content words. Character trigrams
win 60.27% of hard pairs (95% interval 56.25–64.29%, 5,000 whole-episode
resamples). Spelling, repeated words and short phrases remain useful.
A learned score above 50% alone would be weak evidence.

## What the excerpts contain

A [blinded language-model review](/home/user/data/research/llm-fundamentals/exp_00275/judge/review.md)
of the [first 12 groups per split](/home/user/data/research/llm-fundamentals/exp_00275/001_synopsis/sample.txt)
assigned 48/48 and 45/48 forward votes, respectively. Of 48 hard
queries, 31 seemed clear, 15 weaker and two tied. What was in a chest,
for example, was missing from the excerpt. The reviewer saw the four
queries together and recorded its decisions before consulting the answer
key. This is a qualitative ambiguity check by one model. It provides
neither human ratings nor an independent estimate for the whole sample.

## Reproduce

Use the [Makefile](Makefile) with archived F235, F242, F257 and F268,
the F146 open cache, TinyStories JSON files, NumPy 2.4.2 and tokenizers
0.22.2. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight
```

Confirm the [input and control checks](../tasks/00263-subword-synopsis.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Independent reconstruction verified all 2,304 stories including pilots,
115,194 distinct 16-ID runs, episode membership, stem votes, excerpts
and answer files. The full shared suite passed before and after.
