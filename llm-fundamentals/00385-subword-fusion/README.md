# F385 · A small gain from combining two scores, no clear gain from the tree

**Negative.** With four masked passages per noun, the fixed mixture
got **127/384** choices right, versus **118** for TF-IDF and **84**
for Paired. Its lead of **2.34 percentage points** missed the
[registered](../tasks/00373-subword-fusion.md) three-point target.
The paired word interval ranged from −1.30 to +6.25 points.
Choosing the learned score only on ambiguous lexical queries lost
eight choices against TF-IDF. The learned tree placement performed
about the same as shuffling its leaves.

## Combine fixed scores

[F382](../00382-subword-alias/README.md) found that Paired helped
on verbs and adjectives where lexical matching was uncertain. Here
we kept its demonstration schedule but moved to **64 nouns** in
1,536 different stories. These nouns and stories have appeared in
[F353](../00353-subword-placement/README.md) and other open studies.
They give a transfer check for the F382 idea on reused data.

Each episode assigns random addresses to eight human categories.
We provide two demonstration aliases per address. An alias groups
excerpts from the same masked word. For each of 32 other words
estimate its address by comparing its profile with the demonstration
prototypes. We provide the grouping and locations but withhold the
spelling. Neither method updates model parameters.

| Correct, % | One context | Four contexts | 24 contexts |
|---|---:|---:|---:|
| TF-IDF | 17.97 | 30.73 | **73.96** |
| Paired | 13.02 | 21.88 | 45.83 |
| Fusion | **20.05** | **33.07** | 71.61 |
| Switch | 15.89 | 28.65 | 71.88 |
| Paired with shuffled addresses | 15.10 | 14.58 | 11.20 |
| Nearest Paired example | 18.49 | 19.53 | 42.19 |
| Paired tree | 15.36 | 18.75 | 35.94 |
| Shuffled placement, mean | 15.10 | 18.72 | 33.60 |

**Fusion** standardizes each method's eight cosine scores within
query and averages them equally. **Switch** takes Paired's choice
on the 11 smallest TF-IDF top-two margins in each episode, and
TF-IDF's elsewhere. This rule needs a batch of queries. Both use
the outputs of both methods. Neither combination beat the stronger
individual method at 24 contexts. Chance is 12.5%.

### Where the nine extra choices came from

At four contexts the two individual methods agreed on 84 choices,
37 correct. Fusion fixed 35 TF-IDF errors but spoiled 26 correct
answers. Relative to Paired it fixed 67 and spoiled 24. Switch fixed
16 TF-IDF errors and spoiled 24. On the 132 narrowest lexical margins
Paired scored 24 and TF-IDF 32, reversing F382's observation. Switch
trailed TF-IDF by 2.08 points (interval −4.95 to +0.78).

| Correct /48 | Paired | TF-IDF | Fusion | Switch |
|---|---:|---:|---:|---:|
| Vehicles | 17 | 5 | 14 | 9 |
| Clothing | 7 | 7 | 12 | 9 |
| Instruments | 6 | 12 | 14 | 12 |
| Furniture | 7 | 22 | 18 | 19 |
| Prepared food | 9 | 13 | 12 | 11 |
| Weather | 9 | 25 | 23 | 20 |
| Family | 20 | 24 | 24 | 23 |
| Tableware | 9 | 10 | 10 | 7 |

The nine net gains for vehicles equal the total gain. Gains and
losses in the other categories canceled. Asking about F330 nouns
then F313 nouns, Fusion scored 67 and 60 of 192. TF-IDF got 61 and
57, Paired 38 and 46. Both Fusion directions cleared 20%, and the
overall rate cleared 25%.

## Do learned connections help?

Build the F353 average-linkage hierarchy of 16 Paired demonstration
vectors with no address labels. Start at the root. At each step take
the child with greater mean cosine to its leaves, then use the address
of the reached leaf. Repeat with the same examples and addresses
permuted together across the same leaf slots. Evaluate all 16 leaf
scores and all 15 internal nodes in every case. This isolates the
placement of similar examples on a fixed topology. These connections
come from learned similarities with a fixed grouping algorithm.

At four contexts, the learned placement gave **18.75%**, the 256
shuffles averaged **18.72%**, and their 95th percentile was 21.35%.
The difference was +0.03 points (−2.67 to +2.82). The test required
at least three points and an accuracy above that percentile. Direct
nearest-leaf search reached 19.53%, leaving the learned tree 0.78
points behind (−4.43 to +2.86). Even with 24 contexts the tree lost
6.25 points to direct search. No speed or general tree claim follows
from this small comparison.

## Scope and verification

The 384 choices reuse each query word six times. The paired 95%
percentile intervals use 5,000 resamples of query words within
category and bank, carrying each word's six results together.
Support examples stay fixed. The stronger individual method is
recomputed inside each draw. This measures conditional sensitivity
to vocabulary, with a small set of repeated examples.

Both noun banks are disjoint from F382's stories and target words.
Masking removed 21 extra occurrences of noun IDs beyond the marked
slots. All 1,536 resulting inputs decoded exactly. Setup reproduced
the F353 masked reference and independently checked F382 scores.
Four tests passed. Replay matched every saved array and the score
JSON. The independent CPU audit checked word identity, projections,
all branch choices, scores and resampling. No training or closed data.

Source `d9cc067d`. Use the [Makefile](Makefile), the 3090 and
the F382 and F353 archives with dependencies. Data and logs are
under `~/data/research/llm-fundamentals/exp_00385/`.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
