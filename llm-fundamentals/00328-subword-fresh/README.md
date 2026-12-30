# F328 · A fresh test for neighborhoods of related words

**Complete · All criteria passed** · [Plan](../tasks/00316-subword-fresh.md) · [Requirements](../tasks/00316-subword-fresh.json) · [Sampler](../dev/subword_fresh.py) · [Scores](../dev/fresh_gallery.py) · [Tests](../dev/test_subword_fresh.py) · [Independent recount](../dev/audit328.py)

**Word counts alone produced visible clusters.** Over 372 choices, 28.28% of the
ten closest passages belonged to the query's group. Random ranking gives 9.68%.
This sets a useful bar for learned summaries. For example a query about a lion
can retrieve a passage about a tiger. No passage about a lion can earn credit.

## What the test measures

Each of 768 distinct stories contributes a window of 16 subword IDs around one
of 32 new nouns. Each noun occurs in 24 independent stories. Match across
two positions, early and late. An eight-choice gallery offers one passage per
group and forbids shared content stems across its two sides. In the pooled
test all opposite-position excerpts compete, excluding 12 instances of the
query word. There are 36 relevant items among 372 eligible. Neighboring stories
in other galleries may contain shared phrases. Both tests divide ties fractionally.
Repeat after replacing the noun with “thing” on both sides. This changes one ID.
The encoder takes only text.

| Address | Eight choices | After edit | Related in top ten | After edit |
|---|---:|---:|---:|---:|
| Uniform | 12.50% | 12.50% | 9.68% | 9.68% |
| Character trigrams | 16.21% | 16.15% | 15.32% | 14.51% |
| Rotated counts | 18.75% | 14.84% | 18.06% | 15.09% |
| **Adjacent counts** | **27.21%** | 16.80% | **28.28%** | 17.08% |

Use [F315](../00315-subword-countwords/README.md)'s 262,144 training pairs,
recount both matrices exactly, average positive pointwise mutual information
rows with inverse frequency weights and center on separate validation text.
The two 10,000 by 10,000 tables are fitted separately. Each dense representation
has 10,000 coordinates. This is a quality reference, expensive for a search key.

Adjacent counts reached 27.21% [23.83, 30.86] in the eight-choice test.
Paired differences were +10.42 points [8.20, 12.63] over neutral replacement
and +8.46 [5.34, 11.59] over rotating partners. These 95% intervals use
5,000 resamples of 48 whole galleries stratified by position. The pooled
measure is descriptive because the candidate bank is shared.

| Group | Correct among eight | Related in top ten | Related after edit |
|---|---:|---:|---:|
| Wild animals | 27.08% | 35.00% | 18.75% |
| Fruit | 13.54% | 16.88% | 12.19% |
| Plants | 21.88% | 16.88% | 12.40% |
| Body parts | 38.54% | 39.17% | 21.56% |
| Containers | 19.79% | 19.27% | 15.00% |
| Water | 37.50% | 43.54% | 26.56% |
| Royalty | 40.63% | 39.90% | 15.31% |
| Toys | 18.75% | 15.63% | 14.90% |

All eight groups exceeded chance in the pooled test. Context alone also
carries signal. Water had 26.56% even after replacing its noun. Similar
phrases and surface features can drive the ranking. These human-selected
groups can overlap and words can have several senses. The words are fresh
relative to [F313](../00313-subword-filtered/README.md) and may be common
in the training corpus. This is no test of unseen vocabulary. The data
are open TinyStories text. The closed exam remained sealed.

## Verification and reuse

Excluding canonical documents from shards 00–32 and 49 left 470,996
candidate windows from 33–35. The first draw had 23 exact sequence
matches and its replacement had one. Removing all 89 occurrences of
these 24 distinct sequences left zero hits in 414,241,126 positions
across F257, F281 and the source to next-text boundary. Rebuild from
the source to check every span, both spellings and both edited positions.
Synthetic identity gave full credit and constant scores reproduced both
chance rates. A test caught a cutoff indexing error before the first
panel was built. Misassigned markers were rejected. Three tests and both full suites passed. Independent CPU recount and a second build from source matched.

Code `50e89ac3` · tag `exp/00328` · [Open excerpts](/home/user/data/research/llm-fundamentals/exp_00328/001_fresh/review.txt) · [Scores](/home/user/data/research/llm-fundamentals/exp_00328/001_fresh/verified.json).
Use the pinned F235, F257, F281, F299 and F315 archives under DATA,
the TinyStories shards under dev/data and the existing CPU environment.
From this directory with a fresh path, qualify before measuring.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json against the requirements and admit before running.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
