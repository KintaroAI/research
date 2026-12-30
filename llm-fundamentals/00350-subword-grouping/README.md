# F350 · Which nouns form branches without category labels?

**Complete · Passed the matched-context screen** · [Plan](../tasks/00338-subword-grouping.md)
· [Study](../dev/subword_grouping.py) · [Grouping](../dev/word_hierarchy.py)
· [Tests](../dev/test_subword_grouping.py) · [Independent recount](../dev/audit350.py)

**Weather words and instruments formed recognizable branches.**
On 64 nouns placed one at a time into the same 768 contexts,
the closest word in the other bank belonged to the intended group
for 27 of 64 nouns. A random choice averages 8. The algorithm used
no word categories or desired cluster count. People chose which
words to test and identified the occurrences to aggregate.

## Read a branch

These are complete subtrees of six leaves from the main comparison.
All six weather words joined before a word from another group, as did
these six instruments. Other branches cross the human boundaries.

* wind, thunder, storm, lightning, cloud, rain
* piano, flute, drum, violin, trumpet, guitar
* knife, pastry, cake, spoon, bowl, pie
* fork, sweater, cookie, pizza, mug, couch

[F326](../00326-subword-lexicon/README.md) learned to match adjacent text.
It represents a passage by 16 distinct active IDs out of 512, stored in
18 bytes. Replace one noun in each [F330](../00330-subword-referent/README.md)
passage with each test word. For every word average those 768 binary
responses, center across words and normalize. The resulting profile has
512 real numbers. Its cost is separate from that of one passage.

Start with 64 individual words in a seeded random order. Repeatedly
join the pair of branches with highest average cosine similarity between
their leaves. Continue to a single root. Only now ask how well the tree
matches eight human categories. Each category contains four words from
F330 and four others from [F313](../00313-subword-filtered/README.md).

## How coherent is the entire tree?

For each of 224 same-category word pairs find the smallest branch
containing both. **Purity** is the average fraction of that branch
belonging to the intended category. The other measure looks for each
word's single closest profile among the other 32 nouns, with four
eligible partners. It uses the profiles directly.

| Model and input | Purity | Other bank correct |
|---|---:|---:|
| Initial, binary matched | 18.65% | 7.81% |
| Rotated pairing, binary matched | 20.92% | 15.62% |
| **Adjacent, binary matched** | **39.39%** | **42.19%** |
| Same, first half of contexts | 40.31% | 45.31% |
| Same, second half | 41.44% | 43.75% |
| Adjacent, continuous matched | 47.63% | 43.75% |
| Adjacent, binary natural | 53.74% | 60.94% |
| Adjacent, continuous natural | 58.91% | 54.69% |

Shuffling category assignments 5,000 times within each bank gave mean
purity 18.14% and a 99th percentile of 22.25% on the primary tree.
No reassignment reached 39.39%. The closest other-bank word was
correct 43.75% in one direction and 40.62% in the other. Class-specific
rates ranged from 87.50% for instruments to 12.50% for furniture and
tableware. Six groups exceeded chance. These are small finite panels,
and the same choices have appeared in earlier studies.

The halves use alternating galleries. The continuous comparison uses
the model scores before choosing the 16 IDs. Natural uses 24 real
occurrences per word. These contain extra context, including how an
object is used. The natural advantage could arise even with the noun
removed. The controlled replacements can also sound unnatural.
This study shows organization of **word responses**. It does not
establish that discrete IDs individually name concepts or that a
recursive Transformer discovered categories.

## Verification

Use `c6aeefcc` and the setup field correction `ab56e90b`. The first
setup did not name its spec digest as the lab expected. We regenerated
it before admission and scoring. From this directory with F257, F313,
F326, F330 and F334 available, set a fresh `OUT`, then run
`make test preflight` and `make run verify`. The prior messages
replayed exactly. All 24 trees matched on replay and a CPU audit
recomputed each merger, same-group pair, vote and shuffled distribution.
Data under `~/data/research/llm-fundamentals/exp_00350/`.
