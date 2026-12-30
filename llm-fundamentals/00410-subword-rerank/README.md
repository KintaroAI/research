# F410 · Rerank using child keys before opening a path

**Passed the reranking test** · [Plan](../tasks/00398-subword-rerank.md)
· [Gates](../tasks/00398-subword-rerank.json)
· [Scores](../dev/rerank_score.py)
· [Study](../dev/subword_rerank.py) · [Tests](../dev/test_subword_rerank.py)
· [CPU audit](../dev/audit410.py) · Source `335f0904` · `exp/00410`

**One extra vote nearly doubled exact returns from one path.**
Each stored packet can predict how well its two children
match the quote before opening either. Adding the stronger
child's score to each of the first 16 candidates raised
passage accuracy from 25.24% to **50.10%**. Complete answers
at that passage rose from 3,638 to 7,026 on 65,536 queries,
or **5.55% to 10.72%**.

The stronger comparison used the initial score only to
build the shortlist and allowed the children to choose
among those 16. It recovered 7,333 whole answers, 11.19%.
The initial score is clearly useful for narrowing the field.
Its value as an extra vote on the shortlist is doubtful.
The experiment leaves open how well searching all child
keys directly would work.

## Two votes from a closed message

Freeze [F398](../00398-subword-twinroots/README.md)'s Hybrid
reader, writer and decoder. Use every [F405](../00405-subword-bankread/README.md)
question, all 65,536. Each supplies an exact eight-ID quote
at a known passage boundary. Find the original passage among
8,192 stories and return every one of the next eight IDs.
A joint hit requires the original address and all eight IDs.

1. Compare the quote's first key against all 16,384 independently
   stored 64-ID packets. As in F405, rank by dot product using
   FP32 unit vectors and FP64 accumulation.
2. From each of the best 16 closed packets, use the existing
   second projection to produce two keys for its potential
   32-ID children. Score them against the quote's second key.
3. Add the higher child score to the original packet score,
   weighting them equally. Break ties by the incoming rank.
   Open the winning packet. Make the same two local FP32
   choices as before. Decode one eight-ID answer.

Compare the same rule for 1, 4, 16 and 128 candidates.
Child uses only the stronger child score within the first
16. Damaged keeps each packet's original score but cyclically
shifts the child scores within those 16 by a random nonzero
offset for each query, seed 4101. The subsequent local reads
always use the correct packet. Every row ran an actual
one-path read except the separately labeled literal and
shortlist bounds.

## What reopened correctly?

Columns count correct candidate halves, exact passage addresses,
any selected occurrence of the supplied quote, correct answer
IDs, exact answers regardless of address and joint hits.

| Rule | Half | Passage | Quote | IDs | Exact | Joint | Joint rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| First · F405 | 25.29% | 25.24% | 26.58% | 22.36% | 3,652 | 3,638 | 5.55% |
| Sum · 4 | 39.87% | 39.82% | 41.63% | 33.80% | 5,735 | 5,644 | 8.61% |
| Sum · 16 | 50.15% | 50.10% | 52.00% | 41.74% | 7,119 | 7,026 | 10.72% |
| Sum · 128 | 54.96% | 54.90% | 56.85% | 45.39% | 7,747 | 7,654 | 11.68% |
| Child · 16 | 52.32% | 52.30% | 54.29% | 43.39% | 7,419 | 7,333 | 11.19% |
| Damaged · 16 | 2.92% | 2.89% | 3.97% | 4.93% | 478 | 447 | 0.68% |

Among the 63,228 unique quotes, Sum · 16 reached
51.50% correct locations and
10.90% joint hits. The main
results include collisions. These can account for some
exact answers at other addresses.

| Change from F405 | Places gained | Places lost | Joint gained | Joint lost |
|---|---:|---:|---:|---:|
| Sum · 4 | 9,817 | 262 | 2,059 | 53 |
| Sum · 16 | 16,617 | 324 | 3,462 | 74 |
| Sum · 128 | 19,779 | 336 | 4,094 | 78 |
| Child · 16 | 18,896 | 1,162 | 3,967 | 272 |
| Damaged · 16 | 518 | 15,160 | 128 | 3,319 |

## Where the shortlist runs out

Supply the true half when it is among the candidates, otherwise
count a miss. Keep both local choices and the same decoder. This
bounds what changing the packet choice alone could achieve.

| Candidates | True half present | Available joint hits | Sum joint hits | Fraction retained |
|---:|---:|---:|---:|---:|
| 1 | 25.29% | 3,638 | 3,638 | 100.00% |
| 4 | 43.13% | 6,141 | 5,644 | 91.91% |
| 16 | 61.53% | 8,756 | 7,026 | 80.24% |
| 128 | 85.91% | 12,241 | 7,654 | 62.53% |

## Registered decision

Sum · 16 minus each comparison, percentage points with 95%
intervals. Resample 8,192 whole query stories 5,000 times,
seed 4102. The bank stays fixed. The paired lower bounds
against F405 had to reach five points on location and half
a point on joint hits. Both lower bounds against Damaged
had to exceed zero. Other contrasts are diagnostic.

| Comparison | Correct passage | Joint hits |
|---|---:|---:|
| First · F405 | +24.861 [+24.527, +25.192] | +5.170 [+4.990, +5.344] |
| Damaged · 16 | +47.203 [+46.812, +47.577] | +10.039 [+9.787, +10.291] |
| Child · 16 | -2.199 [-2.388, -2.011] | -0.468 [-0.558, -0.380] |
| Sum · 4 | +10.281 [+10.045, +10.519] | +2.109 [+1.993, +2.223] |
| Sum · 128 | -4.807 [-4.977, -4.636] | -0.958 [-1.030, -0.880] |

The child-only decision gained more and lost more. It
overturned 272 of F405's exact returns, compared with 74 for
the sum at the same budget. It also repaired 3,967 instead
of 3,462. The extra repairs outweighed the extra losses by
307 answers. The gain over the sum was 0.468 points
[0.380, 0.558] on this reused panel. Shifting the child
scores destroyed much of the original performance. Simply
introducing more candidates cannot explain the improvement.

Increasing the sum budget eightfold from 16 to 128 gained
628 additional joint hits even though 3,485 more were
available. The ranking decision leaves opportunities unused.
Even supplying the correct half everywhere gave only 21.53%
joint in F405. Better ranking alone cannot bring back the
text that this writer and decoder lost.

## Work per query

The initial scan still requires 16,384 dot products of 128
components each. Caching those first keys would add 8,388,608
bytes to the 1,572,864 bytes of message storage. The shared
writer, decoder and lookup checkpoints occupy 27,087,205 plus
12,625,901 bytes. The implementation used the exact 96-byte
packets for all sixteen second projections, 1,536 bytes of
candidate payload per query before any reuse.

Sixteen projections add 32 child scores. Only the winner
needs three parent expansions and one leaf decode. The
implementation repeats the first local projection when reading
the winner so that its path stays identical to F405. The 4-
and 128-candidate diagnostics used a separate cache of all
projected child keys, 16,777,216 additional bytes. That cache
also let us verify every one of the 16-candidate projections
against the corresponding raw packet. No speed or sublinear
search claim follows from this experiment.

An exact six-ID prefix store from [F381](../00381-subword-traverse/README.md)
gave 94.09% joint returns in the same payload bytes. Unigram
Huffman coding of the original text averaged 141.54 bytes per
128-ID record with lengths and a shared codebook. Either could
need an additional index for fast access. These are stronger
storage choices for exact text recall.

## Qualification and verification

An initial synthetic test found that Torch's CPU matrix
multiplication could give identical keys slightly different
scores near the end of a matrix. The largest discrepancy was
3.55 × 10⁻¹⁴. Before qualification we assigned every duplicate
key the first identical key's score and registered the rule.
All F405 first choices and target eligibility at each budget
still matched. The CPU test includes a tied cutoff.

Five unit tests and both shared suites passed. On 512 pilot
stories, the original top-16 and damaged recalls were 91.53%
and 1.83%. All 65,536 pilot child projections matched,
each corruption moved every assignment and all 24,576
answers agreed with the full read at their selected address.
All checkpoints remained frozen.

A fresh process repeated the entire report pass. A CPU
check independently rebuilt every shortlist, recomputed
the child scores and read the selected paths from binary
decisions. It verified each decoded answer against F398's
full expansion and recounted the intervals and decision.

The identical open panel has informed multiple studies.
This is a single fit. Every quote is present in the bank.
No evidence here establishes performance with paraphrases,
absent queries, new tokenizations or a streaming source.
The closed exam stayed sealed.

## Reproduce

Use the [Makefile](Makefile) with F257, F348, F357, F367,
F381, F398 and F405 on an RTX 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check `$OUT/setup.json` against the [registered thresholds](../tasks/00398-subword-rerank.json)
before admission.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The score files matched byte for byte. See the
[verified results](/home/user/data/research/llm-fundamentals/exp_00410/001_rerank/verified.json).
