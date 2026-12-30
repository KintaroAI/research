# F412 · A bounded tree search before child scoring

**Negative · Grouping beat arrival order** · [Plan](../tasks/00400-subword-packetbeam.md)
· [Gates](../tasks/00400-subword-packetbeam.json)
· [Index](../dev/packetbeam_index.py)
· [Study](../dev/subword_packetbeam.py) · [Tests](../dev/test_subword_packetbeam.py)
· [CPU audit](../dev/audit412.py) · Source `0dc8c123` · `exp/00412`

**At the same 382 comparisons, grouping by packet keys gave
2,905 complete answers at their original address. Keeping
arrival order gave 571.** The grouped tree clearly helped,
but it reached only 41.35% of dense search's 7,026 returns
and missed the required half. Just 2,518 of those exact
dense hits survived. Another 387 appeared only after sparse
search changed the candidate list.

Keeping 64 branches reached **4,906 joint hits**, 69.83% of
the dense count, at 1,182 comparisons. That is 7.20% of
dense comparisons and exceeds the 512-comparison budget.
It is an encouraging cost point for a different budget.

## Same reader, different first search

[F398](../00398-subword-twinroots/README.md) stored two
96-byte packets per story fragment. [F405](../00405-subword-bankread/README.md)
searched all 16,384 packets by comparing the opening eight
subwords of a passage with their keys. [F410](../00410-subword-rerank/README.md)
let each of the first 16 packets contribute a second vote
before selecting one to open. Here we replace the search that
produces those 16 candidates.

* Use the same 65,536 questions and 8,192 open TinyStories
  fragments. Keep every reader, writer and decoder frozen.
  A joint hit requires the original location and all eight
  subword IDs of the continuation.
* **Grouped** uses the five-step balanced binary partition
  from [F339](../00339-subword-indexscale/README.md). Split
  packet keys in half by projection on the direction between
  two centers. Refine the centers within each split. Stop
  at groups of four. **Arrival** uses the same tree and
  comparison counts with packets in source order.
* Each internal summary is the normalized sum of its
  descendant packet keys, rounded to FP16. At each of
  12 levels, score both children of the survivors. Keep
  the highest scores up to the beam width. At the bottom
  score all four packet keys per surviving group. Keep
  the 16 best packets, breaking ties by original address.
* Project two child keys directly from each shortlisted
  packet. Sum its packet score and strongest child score.
  At width 16 we also test the child score alone. Then
  open the chosen packet, follow two local decisions,
  and actually decode one answer. Every comparison below
  used this live read.

## Which candidates survived?

Overlap counts the fraction of the original dense top 16
still in the sparse shortlist. Offered counts questions with
the **target half** in the list, even if that half was outside
the dense top 16. Chosen counts correct halves after reranking
with the sum rule.

| Layout and width | Summary scores | Packet scores | Child scores | Total | Share of dense | Overlap | Offered | Chosen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense · F410 | 0 | 16,384 | 32 | 16,416 | 100% | 100% | 61.53% | 50.15% |
| Grouped · 4 | 86 | 16 | 32 | 134 | 0.82% | 7.80% | 8.99% | 8.33% |
| Arrival · 4 | 86 | 16 | 32 | 134 | 0.82% | 1.10% | 1.13% | 1.10% |
| Grouped · 16 | 286 | 64 | 32 | 382 | 2.33% | 22.49% | 22.91% | 20.01% |
| Arrival · 16 | 286 | 64 | 32 | 382 | 2.33% | 4.40% | 4.54% | 4.17% |
| Grouped · 64 | 894 | 256 | 32 | 1,182 | 7.20% | 49.77% | 41.66% | 34.84% |
| Arrival · 64 | 894 | 256 | 32 | 1,182 | 7.20% | 15.28% | 14.81% | 12.94% |

## What one path returned

All rows except the final two use the sum rule. Quoted
words may recur in the same or different stories. Quote
counts the same eight-ID prompt at any location. Passage
requires the original address. Joint also requires the
entire continuation. The final column uses only unique
quotes in the full bank.

| Layout and width | Passage | Quote | Answer IDs | Whole answers | Joint | Joint rate | Unique joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 50.10% | 52.00% | 41.74% | 7,119 | 7,026 | 10.72% | 10.90% |
| Grouped · 4 | 8.31% | 9.71% | 9.27% | 1,251 | 1,231 | 1.88% | 1.87% |
| Arrival · 4 | 1.09% | 1.99% | 3.24% | 145 | 129 | 0.20% | 0.19% |
| Grouped · 16 | 19.98% | 21.67% | 18.39% | 2,928 | 2,905 | 4.43% | 4.47% |
| Arrival · 16 | 4.16% | 5.39% | 5.88% | 587 | 571 | 0.87% | 0.87% |
| Grouped · 64 | 34.79% | 36.62% | 29.86% | 4,942 | 4,906 | 7.49% | 7.56% |
| Arrival · 64 | 12.92% | 14.44% | 12.91% | 1,862 | 1,837 | 2.80% | 2.80% |
| Grouped · 16 child | 20.64% | 22.44% | 18.93% | 3,024 | 3,000 | 4.58% | 4.61% |
| Arrival · 16 child | 4.29% | 5.50% | 5.96% | 615 | 593 | 0.90% | 0.90% |

**Which joint answers were the same?** Common counts the
specific dense joint hits that survived. New counts sparse
hits missed by the dense sum. The registered count ratio
compares total sparse hits with total dense hits.

| Layout and width | Common | New | Lost | Common / dense | All / dense |
|---|---:|---:|---:|---:|---:|
| Grouped · 4 | 1,022 | 209 | 6,004 | 14.55% | 17.52% |
| Arrival · 4 | 88 | 41 | 6,938 | 1.25% | 1.84% |
| Grouped · 16 | 2,518 | 387 | 4,508 | 35.84% | 41.35% |
| Arrival · 16 | 412 | 159 | 6,614 | 5.86% | 8.13% |
| Grouped · 64 | 4,492 | 414 | 2,534 | 63.93% | 69.83% |
| Arrival · 64 | 1,386 | 451 | 5,640 | 19.73% | 26.15% |
| Grouped · 16 child | 2,461 | 539 | 4,565 | 35.03% | 42.70% |
| Arrival · 16 child | 411 | 182 | 6,615 | 5.85% | 8.44% |

## Registered decision

Grouped · 16 needed at most 512 search comparisons, at least
half the dense count of joint hits and positive paired lower
bounds for both passage and joint accuracy over Arrival · 16.
The other widths, Child and the direct contrast with dense
are diagnostic. Values below are percentage points with 95%
intervals from 5,000 paired resamples of 8,192 whole query
stories, seed 4121. The index remains fixed.

| Width 16 comparison | Passage | Joint |
|---|---:|---:|
| Grouped minus Arrival | +15.817 [+15.462, +16.162] | +3.561 [+3.397, +3.729] |
| Grouped minus dense | -30.121 [-30.511, -29.724] | -6.288 [-6.493, -6.076] |
| Grouped Child minus grouped sum | +0.665 [+0.566, +0.768] | +0.145 [+0.096, +0.194] |

At width 16, the target half reached the final list in only
22.91% of queries. Among those 15,015 opportunities, the
second vote selected the right half 13,111 times. The next
two turns then found the exact passage 13,092 times. Most
of the loss against dense search arose before the second
vote. Changing that vote to Child gained 95 joint answers
at this width, far short of the 608 needed to pass.

[F339](../00339-subword-indexscale/README.md) retained 72.34%
of the ten nearest passages at 430 comparisons. That test
used different addresses, queries, leaf sizes and a different
metric. Here only 22.49% of the dense top 16 survived at
width 16. Benchmarking the actual lookup keys matters.

On this exact-text task there is an even stronger alternative.
F405's six-ID prefix store returned 94.09% joint at equal
message bytes before any index. A learned tree is worth
testing where partial or semantic matches matter.

## Space and work

The search counts normalized key dot products of length 128.
After selecting a packet, all conditions also run the same two
local choices, four more scores and three parent expansions.
The query projection, gathering and sorting candidates, generating
the 32 child keys and decoding one answer all add work. No
end-to-end speed claim follows from fewer comparisons.

| Stored component | Bytes |
|---|---:|
| 16,384 closed packets | 1,572,864 |
| FP32 packet keys | 8,388,608 |
| 8,190 FP16 node summaries | 2,096,640 |
| 16-bit placement for every packet | 32,768 |
| Sparse bank with cached keys | 12,090,880 |

These are array payloads. Both layouts use the same storage
format. In arrival order the placement could be implicit.
The cached keys can be regenerated at additional compute
cost. Shared checkpoints add 27,087,205 bytes for the writer
and decoder and 12,625,901 for the router. The dense reference
uses the same packets and cached keys without summaries or
placement. This comparison counts the cost of a static index.
Building the grouped tree reads all keys and required repeated
partitioning. It gives no evidence on appends or weight changes.

At fixed beam width the number of vector comparisons grows
logarithmically with bank size. This study measures a single
bank size and cannot establish stable accuracy as it grows.
The bank includes later records. Every quote is present at
an aligned boundary. One start and a repeatedly used open
panel limit inference. The closed exam stayed sealed.

## Qualification and reproduction

For 512 pilot stories, opening all nodes on each layout
recovered every dense list of 16. At width 16, Grouped
offered the correct half in 2,778 of 4,096 queries and Arrival
in 1,762. The F405 reference and damaged pilot recalls
reproduced. Both arrangements preserved all addresses.
Independent CPU comparisons reproduced the pilot search
paths and costs at every budget. The sparse decoded answers
matched the full read at each selected passage.

Use the [Makefile](Makefile) with F257, F348, F357, F367,
F381, F398, F405 and F410 on an RTX 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check `$OUT/setup.json` against the [gates](../tasks/00400-subword-packetbeam.json)
before admission.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Five unit tests and both shared suites passed. A fresh process
repeated all eight reads. The CPU audit independently rebuilt
both trees, recomputed each visited node and packet, checked
the path digests, rescored shortlisted packets, replayed the
lower choices and verified every decoded answer at its
selected address. It also checked bytes, comparison counts,
intervals and the decision. The score files matched byte for
byte. See the [verified results](/home/user/data/research/llm-fundamentals/exp_00412/001_packetbeam/verified.json).
