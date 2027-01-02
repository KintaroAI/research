# F661 · Do four-bit graph keys survive changes in arrival order?

**Decision.** Apply [F658](../00658-e5-quant/README.md)'s joint retention,
work and persistent storage requirements to **each** of the four placements
from [F640](../00640-e5-placement/README.md). [F652](../00652-e5-deferred/README.md)
kept 558, 529, 539 and 536 of the 580 raw exact old hits with the Cheap graph
and Deferred lookup. Last has only seven hits to spare. A favorable initial
placement could hide a poor result elsewhere.

Use one open CPU comparison, three parallel processes with one numerical
thread each, budget 20 minutes. No fitting, adaptive retries, answer
reader, new panel or closed exam.

## The only change

Keep all 131,072 F624 disjoint rows and all 934 uncompressed query vectors.
Use F658's frozen 388-byte Nibble records. Reorder **whole** records before
building the graph, including each scale. A record depends only on its own
row. Decode in blocks and append in the new order using the unchanged
F639 Cheap writer, seed 624. Keep the same height sequence by local
insertion position. Arrival links, semantic edges, heights assigned to
particular documents and the graph's local tie order can all change.

| Placement | Canonical IDs in insertion order | QQ source |
|---|---|---|
| Original | 0 through 131,071 | F658 |
| Last | Move the first 1,024 IDs after the others | New |
| Shuffle | NumPy default_rng(632) permutation | New |
| Half | Rotate Shuffle left by 65,536 IDs | New |

QQ uses decoded Nibble for both link construction and search. RR uses
uncompressed keys throughout. Reuse frozen F652 Cheap Deferred answers
and F639/F640 construction records for each matching RR. Reuse the F658
raw and decoded exhaustive top fours with the original canonical tie rule.
Raw exhaustive success defines the denominator throughout. No per-order
changes to that reference. Leave crossed precision and packed runtime
lookup for separate studies.

## Admission and replay

* Verify pinned source, binary, input and result hashes. Require the F658
  original round trip and decision, the four RR counts above and 493 common
  RR hits. Restore the original F658 NIB4 image, require full expanded
  byte identity and replay its 934 QQ traces. Verify all four matching raw
  F652 Deferred traces, F639/F640 Bound answers and insertion ledgers.
* Repeat the F658 1,024-row check on 192 distinct early targets for both
  Raw and Nibble with exhaustive and Deferred search. Require the archived
  clean and cross-article displaced counts, with at least 80% clean and at
  most 5% displaced in each cell.
* Recheck all permutations and the raw reference. Require correct
  local-to-canonical round trips. A damaged reader that omits the address
  translation on the local exact top fours must keep at most 5% of the 580 exact hits in each new order.
* Check every copied payload against its original row and every decoded
  key against the corresponding F658 key. Require all earlier controls
  and the same native kernel. Invalid inputs, mismatched controls or a
  broken replay stop the test. A quality loss with verified inputs is
  an outcome.
* At the full endpoint issue 934 Deferred top-four requests per new order,
  2,802 total. Include descent in the cap of 1,010 scores. Keep local IDs
  in the frozen records and traces. Translate with the insertion array
  only for scoring, after hashing the traces. No target, reference ranking
  or old result enters the writer or query routine.
* Audit per-insert counters, graph structure, reachability and all cached
  edge scores. Reconstruct descent and the base queues from the traces
  and recheck every scored distance. Pack each new snapshot with F658's
  NIB4 format. In a clean process restore from the image and native
  library alone. Require the expanded snapshot hash, topology and size
  to agree exactly. Independently recount the evidence and decision.

## Decision and diagnostics

QQ passes only if **every** order meets **all** three requirements.

1. Keep at least 522 of the 580 raw exact old hits at four.
2. Spend strictly fewer than 122,421,248 similarity scores on one complete
   construction including maintenance plus all 934 endpoint requests.
3. Use at most 25% of the corresponding raw RR snapshot's bytes for the
   self-contained NIB4 graph including links and cached distances.

Show QQ and RR retention by order, common hits across all four orders and
gains and losses by old query ID. Report the same-ID intersection separately
from the per-order test. Pair QQ minus RR within each order and on the
intersection using 20,000 shared draws of 43 source articles with
replacement, seed 661, retaining the raw exact mask in each draw.
Report old questions (638), first distinct targets (192 of those),
newer questions (168) and two-, three- and four-source questions (64,
32, 32). Require all supports among the four retrieved IDs for success.
Raw exact counts for these groups are 580, 171, 146, 13, 1 and 0.
Avoid ratios with a zero denominator. For QQ losses against raw Flat,
distinguish targets absent from the scored base candidates from those
scored outside the four. Show overlap with QFlat misses separately.

Separate realized deployment work from worst-case bounds, verification
and storage work. Give absolute compact and raw image sizes by placement.
The QQ expanded size in packed.json is a round-trip check. Report address
translation, raw source, queries, native allocation, temporary expansion
and diagnostic files separately. Lookup still uses expanded float32 keys.
This test concerns four fixed orders of one repeatedly observed archive,
with no claim of lower runtime memory, faster queries or answer accuracy.
