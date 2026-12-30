# F281 · Same passage, two different kinds of supervision

**Complete · Qualified** · [Plan](../tasks/00269-subword-matched.md)
· [Sampler](../dev/subword_matched.py) · [Tests](../dev/test_subword_matched.py)
· [Independent audit](../dev/audit281.py) · Source `ba8bf337` · `exp/00281`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00281/001_matched/verified.json)

**262,144 training examples and 4,096 reserved examples passed.**
Each 64-subword passage has two possible search queries. Next is
the actual 16 following subwords. Synopsis is the first 16 subwords
of a separate description supplied with TinyStories. Both views are
available for every passage. No predictor was trained here.

## Source and exclusions

Use the original [F146](../00146-story-depth/README.md) training
story order, [F257](../00257-subword-corpus/README.md) tokenizer and
the six hero names of [F278](../00278-subword-expanded/README.md).
Each 256-row batch shares its synopsis opening name. This reduces
the value of a name shortcut while also using metadata to construct
the temporal task. A learner can still exploit common words and style.
Cuts may fall inside a word. Passage positions are 33–96, continuation
97–112, from the encoding of the complete stripped story.

The first six training shards data02–07 sufficed. The sampler checked
466,021,677 bytes against the F146 training stream. Among records
with the specified synopsis openings, 10,496 were too short, 1,292
repeated one of the three fields, four contained a copied query or
identical queries and 31 more overlapped a visible 16-ID string in
F278. We excluded all 129,596 such strings across all visible fields,
including pilots and matches spanning the passage boundary in the
training pair. No F278 answer map entered the draw. Shorter runs
and similar plots can occur.

Of 276,179 eligible rows we could form 1,077 complete batches.
Shuffle by hero and then shuffle batches with seed 2811. Keep 1,040
batches. The first 16 are reserved for diagnosis. The remaining
1,024 are for fitting. The archive contains the exact integer fields,
source locations and name codes. Only the indicated token fields
should enter each model.

## A lexical control before learning

With four candidates from the same batch, score cosine between
ID count vectors. A tied choice divides a vote. Report the query
searching for the passage and the reverse, 4,096 cases each way.

| View | Forward | Backward | Both |
|---|---:|---:|---:|
| Next | 54.21% | 49.91% | 52.06% |
| Synopsis | 80.71% | 76.49% | 78.60% |

Chance is 25%. The two tasks differ substantially in how much
word overlap helps. Compare downstream performance on the same
F278 questions. These 4,096 diagnostic cases were held back from
training a new key. The original language model could already have
seen their stories.

## Reproduce

Use [Makefile](Makefile), F257 and F278 archives, the open F146 cache,
TinyStories sources, NumPy 2.4.2 and tokenizers 0.22.2. No closed
exam access.

```sh
export CACHE=/tmp/tinystories-f146 OUT=$(mktemp -d)
make test preflight
```

Check the [registered controls](../tasks/00269-subword-matched.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The independent CPU audit re-read all 266,240 selected records
from JSON, checked first occurrences, uniqueness, names, source
positions and exclusions, and reproduced both control scores. The
full rebuild and both shared suites passed.
