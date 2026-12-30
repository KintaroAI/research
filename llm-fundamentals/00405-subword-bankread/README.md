# F405 · Finding an exact quote across 8,192 stories

**Passed the shortlist and read thresholds** · [Plan](../tasks/00393-subword-bankread.md)
· [Gates](../tasks/00393-subword-bankread.json)
· [Lookup](../dev/bankread_lookup.py)
· [Study](../dev/subword_bankread.py) · [Tests](../dev/test_subword_bankread.py)
· [CPU audit](../dev/audit405.py) · Source `20614a12` · `exp/00405`

**Across 8,192 stories, Hybrid found 25.29% of target halves
on its first choice. The top 16 contained 61.53%.** A single
path returned every subword at the right address for 5.55%
of queries. Supplying the correct half raised that to 21.53%,
very close to the 21.56% available with the entire address.
The first choice now accounts for nearly all missed opportunities
in the reader. The stored message still limits the answer.

The matching 192-byte literal prefix store reached 94.09%
joint accuracy. The dense key scan establishes a possible
shortlist for a future second choice. It is expensive and
does poorly at verbatim recall compared with keeping text.

## Same questions, bigger bank

Use every one of [F398](../00398-subword-twinroots/README.md)'s
65,536 questions. Each gives the opening eight subword IDs of a
16-ID passage. Find the passage and recall its eight remaining
IDs. Previously we knew which 128-ID story fragment contained it.
Now the quote is all the reader gets. Combine neighboring records
in arrival order, from one record with two possible halves to
all 8,192 records with **16,384 possible 64-ID halves**.

* **Hybrid** projects one key from each independently stored
  96-byte half. Shuffled uses these same packets with the
  F398 reader trained on randomized assignments within stories.
* **Three** uses the [F381](../00381-subword-traverse/README.md)
  reader. Both half keys come from one joint 192-byte message.

Freeze every component. Compare the quote's first decision
vector against every candidate key. All vectors have 128 FP32
components. Accumulate dot products in FP64. Place tied keys
in original order. No reranking, approximate search or new
training. These are offline banks, including records that
arrived later than the requested story.

## How often was the right half in reach?

Rows report the fraction with the original half ranked first,
among the first 16 or among the first 128. A shortlist wider
than its bank trivially succeeds. The reader opens just the
winner in the widest bank. The other ranks indicate what a
future reranker could use.

| Candidate halves | Hybrid 1 | Top 16 | Top 128 | Three 1 | Top 16 | Top 128 | Shuffled 1 | Top 16 | Top 128 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 98.58% | — | — | 97.52% | — | — | 91.19% | — | — |
| 16 | 93.44% | 100.00% | — | 88.84% | 100.00% | — | 76.14% | 100.00% | — |
| 128 | 78.59% | 99.19% | 100.00% | 67.64% | 98.22% | 100.00% | 51.12% | 92.87% | 100.00% |
| 1,024 | 55.36% | 91.24% | 99.27% | 40.59% | 84.12% | 98.36% | 27.69% | 68.32% | 93.33% |
| 16,384 | 25.29% | 61.53% | 85.91% | 14.35% | 46.25% | 76.07% | 9.34% | 31.85% | 58.83% |

A damaged index preserves every key but shifts the packet
address by half the bank. With 16,384 halves this moves
every pointer by 8,192. Ties are settled before the shift.

| Full bank | Damaged 1 | Damaged top 16 | Damaged top 128 | Unique 1 | Unique top 16 | Unique top 128 |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.005% | 0.107% | 0.926% | 25.992% | 62.616% | 86.413% |
| Three | 0.008% | 0.107% | 0.902% | 14.706% | 47.035% | 76.596% |
| Shuffled | 0.002% | 0.107% | 0.816% | 9.607% | 32.535% | 59.665% |

## What came back from one path?

Once a half wins, make two more binary choices inside it
and decode the selected passage's second eight IDs. Given half
supplies the first choice. Direct supplies the entire address
and gives the frozen decoder's ceiling for **joint** hits.
Joint requires the original location and all eight IDs.
Exact counts perfect words even at a different location.

| Full bank | Same story | Same passage | Same quote | Answer IDs | Exact | Joint | Joint rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid · one path | 25.34% | 25.24% | 26.58% | 22.36% | 3,652 | 3,638 | 5.55% |
| Hybrid · damaged | 0.01% | 0.00% | 0.00% | 1.60% | 0 | 0 | 0.00% |
| Hybrid · given half | 100.00% | 99.88% | 99.88% | 78.90% | 14,113 | 14,113 | 21.53% |
| Hybrid · direct | 100.00% | 100.00% | 100.00% | 78.99% | 14,127 | 14,127 | 21.56% |
| Three · one path | 14.42% | 14.31% | 15.46% | 12.90% | 1,239 | 1,225 | 1.87% |
| Three · damaged | 0.02% | 0.01% | 0.01% | 1.64% | 1 | 1 | 0.00% |
| Three · given half | 100.00% | 99.93% | 99.93% | 73.17% | 8,204 | 8,204 | 12.52% |
| Three · direct | 100.00% | 100.00% | 100.00% | 73.22% | 8,212 | 8,212 | 12.53% |
| Literal six-ID prefix | 94.11% | 94.09% | 95.42% | 94.80% | 61,671 | 61,660 | 94.09% |
| Exact eight-ID lookup | 97.37% | 97.36% | 100.00% | 97.92% | 63,814 | 63,806 | 97.36% |

The 65,536 queries contain 63,806 distinct quotes.
2,308 queries have at least one other occurrence in
the full bank. Grouping by the first six subwords leaves
61,660 distinct prefixes and 5,431 queries with
at least one prefix collision. The lookup controls choose the
first stored occurrence. A request can therefore point to
different text even when the quote itself matches exactly.

| Only the 63,228 unique full quotes | Correct passage | Joint |
|---|---:|---:|
| Hybrid | 25.94% | 5.64% |
| Three | 14.67% | 1.88% |
| Literal | 96.89% | 96.89% |
| Exact lookup | 100.00% | 100.00% |

## Decision

Hybrid needed at least 25% of requested halves in the top
16 and at least 10% of available joint returns from its single
chosen path. It achieved 61.53% and
3,638/14,127 (25.75%).
Both lower bounds versus damaged addressing had to exceed
zero. Other comparisons are diagnostics. Differences are
percentage points from 5,000 paired resamples of 8,192
whole query stories with seed 4051. The bank was held fixed,
so these intervals omit variation from changing the bank.

| Hybrid minus comparison | Estimate | Paired 95% interval |
|---|---:|---:|
| Damaged · top 16 | +61.427 | [+61.082, +61.775] |
| Damaged · joint | +5.551 | [+5.370, +5.733] |
| Three · top 16 | +15.288 | [+14.905, +15.685] |
| Three · joint | +3.682 | [+3.490, +3.873] |
| Shuffled · top 16 | +29.688 | [+29.295, +30.077] |

The Shuffled diagnostic retains a real signal. It placed 31.85%
of target halves in the first 16 against a damaged 0.107%.
Reassigning quotes within a story still trains a reader to
prefer keys from that story over other records in the batch.
The 29.69-point gap from Hybrid shows how much the actual
assignments helped here. A within-story shuffle is a partial
control for this task.

Only 36 of the 16,575 times Hybrid chose the correct half
ended at the wrong passage. The first decision, by contrast,
failed 48,961 times. A useful next test is to let the top
16 compete using a second pair of keys from each closed
message before decoding a single answer. This remains a
proposal. An exhaustive 16,384-key scan would still be a
separate cost.

## Storage and work

The stored messages occupy 1,572,864 bytes for either bank.
Caching the two FP32 keys per story would add 8,388,608 bytes,
or 1,024 bytes per record, beyond that payload. The keys can
be regenerated from the messages. The cost of scanning cached
keys is still linear per query. A full-bank lookup takes
16,384 dot products, with 128 scalar products each. Across all
65,536 queries that is 1,073,741,824 dot products. Blocks of
512 queries keep a full matrix out of GPU memory.

After selection, Hybrid expands three parents and Three
expands four. Each scores two pairs of children and decodes
a single leaf. Each also encodes the supplied quote once.
The audit keeps extra data to verify these claims. The
operating reader needs the chosen packet, the learned weights
and the quote. The shared writer and router checkpoints
occupy 27,087,205 and 12,625,901 bytes for Hybrid or
27,088,177 and 13,150,701 for Three.

The same-price literal takes ten bytes for six prefix IDs and
fourteen for all eight answer IDs per passage. Full 14-bit
text costs 224 bytes per record. F381 losslessly stored the
same panel at 141.54 bytes on average with unigram Huffman
coding, including lengths and a shared codebook. These literal
sizes exclude any extra search index. Exact text is the
stronger baseline on these aligned, verbatim quotes.

## Setup checks and limits

All three readers reproduced their original local top choices
on 4,096 pilot questions. Both deployed readers reproduced
every selected address and answer on those local choices.
The 1,024-half pilot bank gave 91.53% top-16 recall for
Hybrid, 83.79% for Three and 68.16% for Shuffled. Hybrid's
damaged control got 1.83%, comfortably clearing the five-point
pilot margin. Literal packets, duplicate cues and ranking ties
also passed. No checkpoint changed.

One training history per reader on a reused open panel.
A query always comes from the bank, has exact text, starts
at a known boundary and has eight subword IDs. The reader
cannot abstain. This leaves absent or paraphrased queries,
semantic matching and streaming prediction open. The closed
exam remained sealed.

## Reproduce

Use the [Makefile](Makefile) with F257, F348, F357, F367,
F381 and F398 on an RTX 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Inspect `$OUT/setup.json` against the [gates](../tasks/00393-subword-bankread.json)
before admission.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Four unit tests and both shared suites passed. A fresh process
reproduced the keys, queries, ranks, live lower decisions and
decoded answers. A separate CPU audit recomputed every rank
from saved vectors, replayed the lower decisions from saved
logits, matched each answer to the prior full expansion and
checked the paired intervals and gates. The two files matched
byte for byte. See the [verified results](/home/user/data/research/llm-fundamentals/exp_00405/001_bankread/verified.json).
