# F597 · A logarithmic index for the latest matching record

**Negative for the projected key. Positive for discrete lookup on
this grammar.** [Explore the curves](/home/user/data/research/2026-12-31-frozen/indexing.html)
· [Plan](../tasks/00585-memory-index.md) · [Checks](../tasks/00585-memory-index.json)
· [Data](/home/user/data/research/llm-fundamentals/exp_00597/001_index/results.json)
· [Replay](/home/user/data/research/llm-fundamentals/exp_00597/001_index/verify.log)

At 131,072 writes a lookup visited at most 20 nodes. Discrete roles found 65,536/65,536 familiar versions and 64,032 with unseen words.
An even simpler rule took the words unique to each clause, kept
them paired and sorted the pairs. It got every one right in
both streams. This qualifier matters. The input contains exactly
two changing words per clause and supplies sentence boundaries.

## The question the index answers

Two memories can contain the same objects and colors while
assigning them differently. We wrote both in random order at
each turn. The return cue asks for the latest occurrence of
one specific assignment, sometimes with different wording or
a different order, sometimes before a cutoff in the past.
We also request an assignment never written. Each stream has
131,072 writes, 65,536 positive and 65,536 absent lookups.
The finite grammar allows **5,880 written meanings** and 840
reserved for absence. Repeated phrases create separate versions.

The [AVL tree](../dev/memory_avl.py) orders a fixed-width key
and an integer write time. A search walks one path to find the
most recent matching entry no later than the cue's cutoff.
The tree stores every version. It never scans a matching list
or recomputes old embeddings. A key mismatch means no evidence
unless another entry happened to collide.

## How often did the right version come back?

Counts are correct timestamps out of 65,536 positive queries.
An incorrect match and a refusal both count as failures.

| Address | Original words | New words | False hits on absent cues, original / new |
|---|---:|---:|---:|
| Bag of the four changing words | 32,754 | 32,564 | 0 / 0 |
| Keep both changing words from each clause | 65,536 | 65,536 | 0 / 0 |
| Learned top word per slot | 65,536 | 64,032 | 0 / 0 |
| 96 signs from prompt vectors | 28,921 | 16,977 | 0 / 0 |
| 96 signs with consistent spacing | 56,913 | 33,760 | 0 / 0 |
| 32 signs with consistent spacing | 62,302 | 40,611 | 84 / 0 |

For the learned discrete rule, each of the 1,504 misses was a
refusal on the new verbs with new words. The 32-sign version bought
recall at the price of 63 wrong references with original words and
99 with new words. The bag always returned *something* for known
cues. It confused the two bindings about half the time. On historical
queries where a later revision already existed, the learned discrete
address returned 30,066/30,066 and 29,327/30,020 correct old versions.

## Why did projection fail?

Use the first F596 paired fit. Multiply the two continuous slot
vectors within each clause, add across clauses, and retain 96
signs from fixed Gaussian projections. F596's candidate comparison
only asked which of two vectors was closer. Exact lookup now
requires every sign to agree. One unstable bit is enough to miss.

Each cell below is correct versions out of 16,384. The consistent
projection missed the planned 98% minimum on both paraphrases.

| Return wording | Prompt spacing, familiar | Consistent, familiar | Consistent, new |
|---|---:|---:|---:|
| Unchanged | 16,384 | 16,384 | 16,384 |
| Reverse clauses | 0 | 16,384 | 16,384 |
| New verbs and reverse clauses | 0 | 11,559 | 367 |
| Direct phrasing | 12,537 | 12,586 | 625 |

In the prompt the first word has no leading space. Moving that word
into the middle of a record alters its input vector. Giving every
word a leading space **only when making the key** fixed all pure
reorders. No choice among these projections fixed the new verbs.

## What is logarithmic?

The learned discrete key on the original stream gave the following
cumulative costs, including absent queries. Visits count comparisons
on the search or insertion path. AVL balance bounds the path length
and rotations add constant work per ancestor on the return path.

| Writes | Mean insert visits | Mean lookup visits | Worst lookup |
|---:|---:|---:|---:|
| 128 | 5.75 | 5.66 | 8 |
| 512 | 7.73 | 7.69 | 11 |
| 2,048 | 9.79 | 9.74 | 13 |
| 8,192 | 11.83 | 11.81 | 16 |
| 32,768 | 13.98 | 13.94 | 18 |
| 131,072 | 16.22 | 16.12 | 20 |

For fixed-size records, widths and keys, this is O(log n) per
operation, O(n log n) total work for a linear number of writes and
queries, and O(n) storage. The address payload alone is four token
IDs or 96 bits plus time. Nodes and stored values cost extra. Dense
attention inside a language model is unchanged.

Timing includes all six key families together when encoding.
Encoding 4,096 fresh events took .137 s for original words and
.135 s for new words in batches of 64 with word scores cached.
For the full comparison we reused identical keys after validating
fresh encoding. The discrete tree loop alone took 2.73 and 2.80 s
for the two archives. All address variants, logging and validation
took 44.1 s total, peak 6.35 GB allocated, RTX 3090. There are no
language-model predictions in these timings.

## Verification

The initial 32-bit floating point projection changed two addresses
between 64 and 256 example batches in the 4,096-event unfamiliar
check. The run stopped before reporting those addresses. Using
double precision for the projection removed both changes.
[Reproduce the discrepancy](../dev/memory_index_precision.py).
The qualification record was byte-identical after this change.
All final timestamps and path counts replayed exactly. A
[separate CPU check](../dev/memory_index_audit.py) recovered the
generator draws and answers by independent sorted histories.
The first partial run is preserved under `float32`. The chart
was checked in Chromium against all 144 control combinations.

[History](../dev/memory_history.py) · [Keys](../dev/memory_fingerprints.py)
· [Runner](../dev/memory_index.py) · [Files](/home/user/data/research/llm-fundamentals/exp_00597/001_index/)
· Revision `d487db69`, integrated code `exp/00597`.
Use the F590 environment and F596 paired596 checkpoint
`a988c096`. Seeds 597 and 1597, no training, no closed exam.

```sh
export OUT=$(mktemp -d)
make test pilot run verify audit precision
# Given the canonical data for F590–F597
make page
```
