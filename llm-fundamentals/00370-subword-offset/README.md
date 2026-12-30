# F370 · Train a search key across a 96-subword interruption

**Negative** · [Plan](../tasks/00358-subword-offset.md)
· [Panel](../dev/offset_panel.py)
· [Model](../dev/offset_model.py)
· [Scoring](../dev/offset_probe.py)
· [Study](../dev/subword_offset.py)
· [Tests](../dev/test_subword_offset.py)
· [CPU check](../dev/audit370.py)
· Source `082ddfa9` · `exp/00370`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00370/001_offset/verified.json)

**The model learned to match earlier and later passages.
Narrowing the search lost much of that advantage.** An exhaustive
scan with the model trained on random distractors found the right
passage in its top four **648 times out of 1,536**. A tree that
looked at 48 leaves found 442. The simple literal search found 387.

The registered candidate **Hard** trained against misleading
literal matches. Its tree found 389 passages. After the reader decided
when to use them, this cost **0.00251 more bits per new subword**
than the literal search. Training on random distractors did better
than training on these hard ones. Its small prediction advantage
over literal search remains uncertain.

## Teach the actual retrieval task

[F365](../00365-subword-prekeys/README.md) used a model trained
on neighboring excerpts. An exhaustive scan of its averaged keys
found just 33 of 1,536 correct sources in four places when 96
subwords intervened. Here both learners practice that interruption
on independent stories. The comparison changes only which two
extra wrong records each query must reject.

The stored text is 64 subwords, followed by 96 omitted subwords
and a 96-subword query. Each model compares a batch of 128 queries
to all 128 records plus two wrong records per question. Each
question therefore has 130 candidates. The two extra addresses
are distinct and may recur elsewhere in the batch.

* **Hard** takes the two highest wrong matches from the
  [F360 Rare](../00360-subword-longrecall/README.md) literal
  search over the training bank.
* **Random** draws two wrong records uniformly from the same
  bank. Each learner sees its extra pair on every visit to the
  same question.
* **Rare** also serves as the reference search in development.
  Look up at most 16 of the least frequent matching individual
  IDs and adjacent pairs that include a letter. Cap each list at
  the ceiling of log₂(bank size). Score only the resulting
  candidates by inverse document frequency of the shared keys.
  The learned search receives no such candidate list.

### Separate keys for earlier and later text

Both roles learn one shared table of 10,000 randomly initialized
128-coordinate subword embeddings. They start with identical
scoring rules. A learned gate per subword, pair weight and
residual projection are private to each role. Count the documents
containing each ID only in the 32,768 training records. Compute
the rarity weight as
ln(32,769 / (1 + document count)), clipping to [0.25, 8].

Each occurrence containing an ASCII letter contributes its
embedding weighted by squared rarity and twice the sigmoid of
its gate. For each adjacent pair with at least one letter,
multiply the first embedding elementwise by the second rotated
by one coordinate. Weight it by both rarity factors and a
learned positive multiplier starting at 0.25. Sum and add a
learned linear projection of that sum, initially zero. Normalize
for cosine similarity. Each stored key uses 128 FP16 coordinates.

Both arms start from the same parameters and see the same
shuffled training passes. Use cross entropy on cosine scores
at temperature 0.07, AdamW with weight decay 0.01 and gradient
norm clipping at 1. Increase learning rate to 0.003 over 128
updates and decay by cosine to 0.0003 at step 4,096.

## Where the tree lost matches

Reuse F360's two banks of 24,576 passages. Each holds 768 older
passages paired with queries and 23,808 common distractors.
Each question runs on both banks, once with the right source
present and once without. The study reuses this open panel for
comparison with existing results. It is separate from training
and development. The closed exam stayed sealed.

For each learned model, compare searching every stored key to
using F365's static balanced tree. Each non-root node stores a
normalized sum in FP16. Score both children of each surviving
node. Keep up to 16 branches at each level. After 13 levels,
score all 48 surviving records and keep the top four.
Only these tree results go to the reader. Rare uses the original
F360 literal lookup. Any top-four hit refers to the exact earlier
record in a bank containing it.

| Key | Scan first | Scan top four | Reached 48 leaves | Tree first | Tree top four | Scan hits kept | Lost | New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 402 | 612 | 482 | 273 | 389 | 339 | 273 | 50 |
| Random | 438 | 648 | 553 | 320 | 442 | 386 | 262 | 56 |

For Random **262 of the 648 hits never reached the leaves**.
Another 56 that missed in a full scan entered the top four when
better-scoring distractors dropped out. The net loss was 13.41
percentage points (paired 95% interval 11.20 to 15.56).
Hard lost 14.52 points (12.37 to 16.67).

The two learned models returned substantially different lists.
Only 252 source hits were shared. Random recovered 267 sources
Rare missed and lost 212 that Rare found. Hard gained 238 and
lost 236. These counts leave room for better search and ranking.
They say little about which recovered passages help prediction.

## Does the recovered text help?

**First** reads the highest-ranked record. **Price** picks the
candidate after which [F258](../00258-subword-dense/README.md)
assigns the lowest cost to the 96 observed subwords. **Guard**
opens that winner only if it saves more than log₂(24,576),
or 14.585 bits, on the last 64 observed subwords compared to
their recent prefix alone. It reuses evidence from Price.
If it refuses, the reader sees only the recent 96, called
**Suffix**. An accepted passage sits immediately before those
96 without a gap marker.

Bind these decisions before scoring the next 32 subwords with
the earlier true targets available. Suffix cost 2.44084 bits
per new subword. **Located**, which supplies the true older
passage, cost 2.36202. **Full** with all 256 preceding subwords
cost 2.31575. All three and Rare use F360's verified outputs.

### Source available

Each row covers 1,536 questions. First, Price and Guard count
correct choices. Guard misses include refusals. Open counts
all accepted passages. Lower cost is better.

| Search | Top four | First | Price | Guard | Open | First bits | Price bits | Guard bits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rare | 387 | 222 | 341 | 154 | 178 | 2.48189 | 2.46753 | 2.43493 |
| Hard | 389 | 273 | 334 | 112 | 134 | 2.47856 | 2.46351 | 2.43744 |
| Random | 442 | 320 | 372 | 129 | 148 | 2.47283 | 2.46012 | 2.43390 |

Even with the source available, **forcing the reader to use
a passage hurt prediction for every search**. Random led at
shortlisting and after Price. Guard accepted 129 of Random's
372 correctly priced passages versus 154 of Rare's 341. Those
129 reads contributed 0.00698 bits saved per subword averaged
over all questions. Wrong reads cost 0.00004. Rare's 154 correct
reads contributed 0.00630 and wrong reads cost 0.00040. Counting
correct addresses alone would miss this difference.

### Source missing

Each row covers the same 1,536 questions in the opposite bank.
Every opening reads a different story. Refusing most reads kept
the average close to Suffix. The slight improvement for Hard is
compatible with zero.

| Search | Open | First bits | Price bits | Guard bits |
|---|---:|---:|---:|---:|
| Rare | 35 | 2.50029 | 2.49112 | 2.44106 |
| Hard | 22 | 2.49856 | 2.48649 | 2.44052 |
| Random | 28 | 2.49744 | 2.48768 | 2.44112 |

### Registered decision

For **Hard**, top-four gain and prediction savings over Rare
both needed positive lower bounds. Savings over Suffix needed
a point estimate of at least 0.005 with a positive lower bound.
Only the missing-source limit passed, with an upper bound below
0.005. Training on uniform negatives is a control. It had higher
coverage, but its prediction advantage over Rare is uncertain.

| Measure | Hard | Paired 95% interval | Random | Paired 95% interval |
|---|---:|---:|---:|---:|
| Present top-four gain vs Rare, points | +0.13 | −2.60 to +2.80 | +3.58 | +0.78 to +6.32 |
| Present Guard bits saved vs Rare | −0.00251 | −0.00453 to −0.00058 | +0.00103 | −0.00108 to +0.00320 |
| Present Guard bits saved vs Suffix | +0.00340 | +0.00193 to +0.00499 | +0.00694 | +0.00493 to +0.00918 |
| Missing Guard extra bits vs Suffix | −0.00032 | −0.00067 to +0.00001 | +0.00028 | −0.00022 to +0.00080 |

Against Hard, Random gained 3.45 points of coverage (1.24 to
5.73) and saved 0.00354 bits (0.00164 to 0.00560). Intervals
use 5,000 paired bootstrap draws over 1,536 stories with both
banks fixed and seed 3606. Comparisons beyond the four Hard
criteria are descriptive. One initialization, one fixed set of
extra negatives and reuse of the F360 panel limit inference.

## Independent stories and prerequisites

Use only [F257 training](../00257-subword-corpus/README.md)
text for fitting and development. Of 800,000 stories from shards
02–09, 37,281 yielded eligible interior windows of 288 subwords.
Take the first 32,768. Shard 16 provided 4,501 active and 29,562
distractor candidates. Take 2,048 questions and 14,336 other
distractors, keeping active and distractor documents disjoint.
Active stories require at least 290 subwords and distractors 194.
Draw a 64-subword window for each distractor. Neither hidden text
nor future targets enter the retrieval model.

Check all 49,152 source documents for duplicates, exact training
membership of the chosen windows and exclusion of all F360 pilot
and report documents. Check that each individual record and query
is unique. Shuffle addresses and query order independently.
The same development questions recur across steps and bank sizes.
Their documents are separate from fitting, although they come
from the base reader's training stream. They assess retrieval.

The setup independently recovered all 65,536 wrong addresses
for each arm. It verified matching initial parameters, gradients
in both roles and correct full-width tree reads of 16 known
records. Shifting the queries changed those first choices.
The frozen F360 reader repeated 32 Rare choices and prediction
costs. On the 256 pilot stories Suffix cost 2.38825 bits per
new subword. Full cost 2.26149 and Located at gap 96 cost 2.31340.
Both saved more than the required 0.02 bits.

## Development and spending rules

Each row uses the same 2,048 development queries. Counts show
exact source hits at rank one or in four places. The learned
columns for 2,048 and 16,384 records use exhaustive scans.
At 12,288 they use width 16. Rare always uses bounded lookup.
The first checkpoint was identical for both models.

| Search and step | 2,048 first | Four | 16,384 first | Four | 12,288 first | Four |
|---|---:|---:|---:|---:|---:|---:|
| Rare | 511 | 849 | 340 | 575 | 366 | 608 |
| Untrained | 487 | 753 | 245 | 472 | — | — |
| Hard 256 | 540 | 814 | 333 | 566 | — | — |
| Random 256 | 564 | 839 | 342 | 576 | — | — |
| Hard 1,024 | 735 | 1,067 | 533 | 820 | — | — |
| Random 1,024 | 783 | 1,111 | 556 | 853 | — | — |
| Hard 4,096 | 805 | 1,134 | 576 | 870 | 430 | 607 |
| Random 4,096 | 839 | 1,203 | 605 | 931 | 484 | 671 |

Both passed half of Rare's 575 hits by step 1,024. At 4,096
Hard exceeded the 90% floors of 518 full-scan and 548 tree
hits. On F360 its tree beat Rare's 387 by just two hits.
That allowed the reader comparison. We kept each terminal
checkpoint without picking a model or training duration by score.

Hard revisited a smaller set of extra wrong records. Its 65,536
addresses covered 18,874 distinct records and the most frequent
recurred 154 times. Random covered 28,298 with a maximum of ten.
Across all updates, 4,026 of Hard's 1,048,576 extra presentations
also appeared in the same batch. Random had 4,164 such overlaps.
Mining changes the exposure distribution as well as difficulty.
The result applies to these fixed lexical distractors.

## What the computation cost

Each arm made 4,096 updates over 16 passes for 524,288 query
presentations. Each uses 96 query subwords and three records of
64, counting 150,994,944 encoder positions per arm. In-batch
negatives reuse encoded records. Optimization took 23.14 seconds
for Hard and 23.06 for Random. Each model has 1,332,770 learned
parameters (5,331,080 FP32 bytes) plus 50,000 bytes for rarity
and character flags. The shared F258 reader has 6,764,544
parameters.

Per bank, 24,576 leaf keys and 16,382 branch summaries each
cost 256 bytes. Add 98,304 bytes for addresses to reach
**10,583,552 bytes**. Original text costs another 3,145,728
bytes as UInt16 or 2,752,512 at 14 bits per ID. The tree scores
318 branch summaries and 48 leaves per query. Its fixed-width
lookup scales logarithmically for fixed-length inputs. Static
construction repeatedly sorts partitions and may cost
O(N log² N). [Rare](../00360-subword-longrecall/README.md#what-did-the-searches-cost)
scored 77.40 distinct records per query, visiting at most 213
posting entries under a 240 cap. Its first bank's packed dictionary
and optional cache would require 5,574,168 and 9,611,936 bytes
before lookup overhead.

Price evaluates four candidates at lengths 95, 127 and 159 each.
Guard adds a prefix baseline at lengths 63 and 95. That makes
**1,682 reader positions** before the final 191 for a read or
127 for a refusal. This dominates observed per-query work.

Seconds per 3,072 batched trials follow. Total includes fetching,
the refusal rule and packing. Rare uses F360's previous timings.
The shared RTX 4090 and CPU had concurrent workloads. These
figures describe actual runs and cannot establish a speedup.

| Method | Query encoding | Search | Price | Reference | Final | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rare | — | 2.39 | 4.27 | 0.63 | 0.37 | 7.67 |
| Hard | 0.009 | 0.352 | 5.53 | 0.90 | 0.46 | 7.25 |
| Random | 0.009 | 0.352 | 5.33 | 0.89 | 0.46 | 7.05 |

Outside these totals, encoding all 25,344 stored records took
0.049–0.051 seconds per model. Building both banks took 5.67–5.71
seconds. Scanning both banks took 7.44–7.45 seconds. The First
and Price read controls each added about 0.45 seconds. Preparing
data took 148.1 seconds and qualification took 140.2. Main
training and scoring took 136.5 seconds. Sampled peak usage
during the main study was 1,016 MiB of GPU memory and 1.54 GiB
of host memory.

## Next test

Freeze Random and vary only how many branches survive each
level. Compare wider searches against both width 16 and a full
scan while keeping four finalists and the same reader. Measure
prediction quality on the new matches and how often Guard accepts
them. A separate panel would be needed to confirm any improvement.

## Reproduce

All 35 tests passed. Replay from all eight checkpoints reproduced
the scores. A separate CPU calculation checked training membership,
negative selection, keys, paths, ranks, spending rules, choices,
prediction cost accounting and intervals. The archive includes
[development counts](/home/user/data/research/llm-fundamentals/exp_00370/recount.log)
and [paired diagnostics](/home/user/data/research/llm-fundamentals/exp_00370/paired-command.log)
as shell scripts.

From this directory, set `DATA` to the archived fundamentals data
through F365, `CACHE` to the pinned F257 cache and use the original
4090 in PCI bus order. Give the [Makefile](Makefile) an empty
destination for new results.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check the [setup gates](../tasks/00358-subword-offset.json)
in `$OUT/setup.json` before proceeding.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. For the archived descriptive
comparisons set `t` to the experiment directory containing
`001_offset`, `data` to the fundamentals archive and `py` to the
study interpreter. Export all three and run `bash "$t/recount.log"`
and `bash "$t/paired-command.log"`.
