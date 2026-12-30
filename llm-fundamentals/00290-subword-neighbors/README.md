# F290 · Does a puppy find dogs in other stories?

**Complete · Both adapted keys passed** · [Plan](../tasks/00278-subword-neighbors.md)
· [Cases](../dev/neighbor_panel.py) · [Scoring](../dev/neighbor_probe.py)
· [Study](../dev/subword_neighbors.py) · [Tests](../dev/test_subword_neighbors.py)
· [Audit](../dev/audit290.py) · Source `41d7ebd9` · `exp/00290`
· [Results](/home/user/data/research/llm-fundamentals/exp_00290/001_neighbors/verified.json)
· [Neighbors](/home/user/data/research/llm-fundamentals/exp_00290/001_neighbors/neighbors.jsonl)

**Yes, within four familiar word families.** The key trained on
adjacent story text matched related animals in 60.42% of four-way
choices, versus 47.92% after synopsis training and 23.21% using
the original reconstruction tree. Nearest neighbors can preserve a
category even when the shared text reader has been damaged.

## Change the word, the context, the position and the story

Use 16-ID snippets from 336 different open stories, extending
[F268](../00268-subword-holdout/README.md)'s screened cases.
Match cat to kitten, dog to puppy, rabbit to bunny and horse to
pony, in both directions. Put the target in opposite eight-ID
halves, and remove shared content stems across sides. Balance the
42 galleries by orientation. Also pool eligible galleries with a
minimum of three per query. Each surviving gallery contains all
four alternatives. Chance is 25%.

For one Next query about helping a dog and returning to play the
violin, the nearest snippet described asking Grandma to borrow
her puppy. The snippets shared neither the animal word nor the
event. The [example file](/home/user/data/research/llm-fundamentals/exp_00290/001_neighbors/neighbors.jsonl)
also includes wrong matches.

| Key | Four-way | Pooled first | Pooled top five precision | Right address and exact detail |
|---|---:|---:|---:|---:|
| Character triples | 19.79% | 23.66% | 23.75% | 17.11% |
| Frequency with target supplied | 37.50% | 37.50% | 37.50% | 33.04% |
| Original F263 Mean | 23.21% | 26.49% | 24.94% | 19.94% |
| F284 Shift | 27.68% | 22.32% | 23.04% | 25.30% |
| F284 Synopsis | 47.92% | 63.10% | 55.30% | 43.45% |
| F284 Next | 60.42% | 66.37% | 57.56% | 54.76% |
| Synopsis 3 bytes | 50.89% | 68.15% | 61.79% | 45.54% |
| Synopsis 12 bytes | 52.38% | 69.35% | 64.88% | 47.02% |
| Synopsis 48 bytes | 50.30% | 64.88% | 60.95% | 46.13% |
| Next 48 bytes | 52.08% | 57.74% | 49.70% | 47.02% |

The last column requires a **separate 1,024-byte F263 packet** for
each detail. That reader recovered 89.29% of complete snippets and
all target words. Random selection with the very same reader yields
22.32% joint accuracy. Search keys alone have no such guarantee.

## What survives the controls?

Resample whole galleries 5,000 times within orientation. Synopsis
reached 47.92% [41.96, 53.57], Next 60.42% [54.76, 66.08]. The
paired gap was 12.50 points [5.36, 20.24]. Both ranked the correct
mapping first among 24 family assignments. On the stricter first
20 galleries they scored 47.50% and 64.38%. Replacing both animals
with “pet” reduced them to 31.55% and 27.38%. Shuffling surrounding
IDs gave 45.24% and 55.95%. Scoring each opposing animal inside
the same candidate context yielded 50.82% and 79.17%. The isolated
target embeddings scored 25%. The readout depends heavily on the
marker, with some surviving context signal.

The [F286](../00286-subword-keyrate/README.md) 48-byte Synopsis
code kept 336 different addresses and passed. Its paired difference
from continuous was +2.38 points [−1.49, +5.95]. The 3- and
12-byte versions had 220 and 305 different packets, with most
frequent shares of 11.01% and 5.95%, failing the 5% limit.
Next lost 8.33 points at 48 bytes [−13.10, −3.57], and no Next
rate passed. Each fitted dictionary costs another 4 MiB.

Intervals condition on these four known word pairs. Next used
adjacent text as the positive, with synopsis-based filtering and
batching. The examples can refer to figures or toys. Nothing here
establishes an unsupervised vocabulary of new concepts, visual
grounding, or that arbitrary neighboring summaries mean the same
thing. See [F285](../00285-subword-handoff/README.md) for role reversal.

## Reproduce

Use the 4090 with [frozen inputs](Makefile).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00278-subword-neighbors.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Six tests, frozen controls, byte replay, independent CPU recount
and both shared suites passed. The closed exam stayed sealed.
