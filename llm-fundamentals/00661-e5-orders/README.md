# F661 · Four-bit graph keys missed the retention floor in two orders

[Plan](../tasks/00649-e5-orders.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00661/001_orders/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Negative.** [F658](../00658-e5-quant/README.md) passed in the original
order. Moving the first 1,024 passages to the back left **514/580**
exact old successes. Shuffling retained **520**. Both missed the 522
floor. Half, a rotation of the shuffle by 65,536 positions, passed.
Every full-precision graph passed. All four compact files cleared
the storage ceiling and all four executions used fewer scores than
an exhaustive endpoint scan.

## Change only insertion order

Append all 131,072 rows with the F639 writer and use the F652
deferred traversal on the same 934 uncompressed queries. RR uses raw
keys for building and scoring. QQ uses [four-bit keys](../00658-e5-quant/README.md)
for both. Return four addresses and translate them to canonical
positions once. Success requires all annotated supports. QQ minus RR
intervals below use the same 20,000 draws of 43 source articles,
seed 661, masking by the 580 raw exact old successes in every draw.

| Placement | RR | QQ | QQ retained | Gained | Lost | 95% interval in points | Absent | Ranked out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 558 | 545 | 93.97% | 7 | 20 | −3.81 to −0.72 | 32 | 3 |
| Last | 529 | 514 | 88.62% | 26 | 41 | −6.91 to +1.40 | 61 | 5 |
| Shuffle | 539 | 520 | 89.66% | 11 | 30 | −6.08 to −0.65 | 57 | 3 |
| Half | 536 | 529 | 91.21% | 20 | 27 | −4.05 to +1.36 | 46 | 5 |
| All four together | 493 | 460 | 79.31% | 28 | 61 | −10.29 to −0.76 | — | — |

Gains and losses compare QQ and RR within the raw exact mask. The last
two columns partition QQ misses against raw exact by whether the correct
passage ever reached the base candidates. Even perfect reranking in
Last could only reach 519 of 580. Arrival chain rescues and cutoff ties
both numbered zero in all orders.

The intersection is a diagnostic. Of 580 exact successes, QQ retained
16 in zero orders, eight in one, 28 in two, 68 in three and 460 in all
four. Of the 120 missed somewhere, a complete scan of compressed keys
still found 113. Of the 61 lost from RR's four-order intersection,
56 were found by that scan. Search paths matter in addition to direct
similarity error.

## All groups

Each cell gives raw graph and compressed graph successes. The old group
also counts hits the exhaustive reference missed. First selects one
question per distinct early target. Raw Flat found 580, 171, 146, 13,
one and zero in the respective columns.

| Placement | Old /638 | First /192 | Newer /168 | Two /64 | Three /32 | Four /32 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 559 / 550 | 164 / 167 | 138 / 133 | 12 / 11 | 1 / 1 | 0 / 0 |
| Last | 530 / 520 | 161 / 157 | 136 / 139 | 11 / 11 | 1 / 1 | 0 / 0 |
| Shuffle | 539 / 527 | 164 / 159 | 135 / 134 | 11 / 12 | 1 / 1 | 0 / 0 |
| Half | 537 / 534 | 162 / 160 | 134 / 132 | 11 / 11 | 1 / 1 | 0 / 0 |

## Work, storage and verification

| Placement | QQ build + lookup scores | Raw bytes | Compact bytes |
|---|---:|---:|---:|
| Original | 89,126,917 | 423,575,600 | 71,821,912 |
| Last | 89,137,508 | 423,622,872 | 71,867,144 |
| Shuffle | 89,705,772 | 423,590,032 | 71,840,808 |
| Half | 89,538,249 | 423,625,408 | 71,870,208 |

Each index spent 943,340 lookup scores (1,010 per query). Three new
builds and lookups totaled 268,381,529 scores. The per-order charge
was below 122,421,248 for exhaustive search on these queries. The
loose worst-case allowance of 146,347,134 exceeds that reference.
This is an observed cost result. The native graph still allocates
504,501,392 bytes. Re-expansion adds 351,797,248 bytes to each
compact file. The separate address map for each changed order costs
1,048,576 bytes. Source records take 20,781,571 bytes and queries
2,869,248. Per-order diagnostic traces occupy 6.50–6.56 MB.

Admission replayed the original four-bit case and all four prior raw
orders including the [bounded](../00640-e5-placement/README.md) and
[deferred](../00652-e5-deferred/README.md) queries. The clean and
displaced prefix checks passed. Independent audit verified local
mappings, scores, counters, edge caches, packed standalone restoration,
hit identities and paired intervals. See audit.json and summary.json.
The four placements reuse one open archive. This measures retrieval
and disk size. Online packed operation and answering are untested.

Use the original study assets from the [Makefile](Makefile) on CPU.
Run from here with an empty destination.

```sh
make setup check OUT=/tmp/order-new
make live replay score audit OUT=/tmp/order-new
```
