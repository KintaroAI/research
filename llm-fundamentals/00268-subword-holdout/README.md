# F268 · Natural stories for animal search

**Complete · Sampling passed, interpretation restricted** · [Plan](../tasks/00256-subword-holdout.md)
· [Selector](../dev/subword_holdout.py) · [Tests](../dev/test_subword_holdout.py)
· [Audit](../dev/audit268.py) · Source `5cfdd2cc` · `exp/00268`
· [Verified panel](/home/user/data/research/llm-fundamentals/exp_00268/001_holdout/verified.json)
· [Preview](/home/user/data/research/llm-fundamentals/exp_00268/001_holdout/review.txt)

**There are enough independent examples to test related words.**
The automatic gates selected 528 stories for two pilot episodes and 64
report episodes. Reviewing the text before model scoring exposed a
limitation. A story can mention “cat food” or a “fake rabbit” without
showing the animal. Keep the full balanced panel as a word-family test.
Use the stricter subset below as a sensitivity check. Neither panel
establishes grounded recognition.

## Selection

Use the open manifests from [F235](../00235-deep-names/README.md)
and [F242](../00242-path-transfer/README.md). Exclude 2,568,130
canonical document hashes including training, validation and report
sources in [F257](../00257-subword-corpus/README.md) and prior probe
stories. Scan data30–32. Keep eight successive single-word IDs in
their original segmentation. From 34,203 candidates, reject every
occurrence of 6,376 distinct eight-ID strings found in training.
24,301 candidates remained. The counts below are distinct eligible
documents per word and position before balancing.

| Word | Position 4 | Position 7 | Related word | Position 4 | Position 7 |
|---|---:|---:|---|---:|---:|
| cat | 3,502 | 2,318 | kitten | 335 | 221 |
| dog | 4,341 | 2,905 | puppy | 884 | 644 |
| rabbit | 1,321 | 774 | bunny | 990 | 692 |
| horse | 264 | 182 | pony | 114 | 80 |

Each episode has four words on each side at opposite positions. No
shared non-stop stem across the two sides under the specified rules.
The 1,024 cross-side report pairs still shared 1,126 distinct-within-pair
words from the stop list, including 524 “the” and 294 “and”. Surface
patterns can still help. All documents are distinct and no six-word
run repeats after masking the target. A fresh run reproduced the panel.
A CPU audit rechecked original positions, story segmentation, independent
documents and every possible eight-ID training start. Both shared test
suites and three local controls passed. No model was trained or scored.
The closed exam stayed sealed.

## Blinded reading before model scoring

Read all 66 preview lines. The following are **one-based line numbers**
in review.txt. Reserve lines 1 and 2 as pilots. Flag whole episodes
to preserve four-way balance within a gallery.

| Lines | Reason to inspect |
|---|---|
| 4, 7, 11, 19, 29, 37, 65 | Possible toy, material, image or ride |
| 10, 27, 33, 47 | Transformation or imitation |
| 13, 14, 41, 46, 48, 64 | Painting, media, fake or designed animal |
| 20, 57, 60, 62 | Comparison, gesture or compound noun |

There was no clear case of a proper name replacing the target.
Anthropomorphic animals remain common. Some flagged cases will be real
animals within their stories. Eight words often cannot resolve the
distinction. For a conservative balanced check keep the first 20
unflagged lines per orientation, dropping 56, 58 and 66 for balance.
That leaves 40 episodes or 320 windows. This review rule is fixed
before scoring, separate from the automated screen. With only four
word pairs, report results by word and direction even if the mean
looks strong.

## Reproduce

Use the [Makefile](Makefile), the archived F235, F242 and F257 results,
the original open story files and the F146 cache. CPU only, NumPy
2.4.2 and tokenizers 0.22.2.

```sh
export CACHE=/tmp/tinystories-f146
export OUT=$(mktemp -d)
make test preflight
```

Check the [registered gates](../tasks/00256-subword-holdout.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
cat "$OUT/review.txt"
```
