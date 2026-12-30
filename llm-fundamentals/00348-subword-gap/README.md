# F348 · Find the story when 32 subwords are missing

**Passed on one paired panel** · [Plan](../tasks/00336-subword-gap.md)
· [Cases](../dev/gap_panel.py)
· [Selectors](../dev/resume_probe.py)
· [Paired comparisons](../dev/gap_probe.py)
· [Study](../dev/subword_gap.py)
· [Tests](../dev/test_subword_gap.py)
· [CPU recount](../dev/audit348.py)
· Source `6cffa33a` · `exp/00348`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00348/001_gap/verified.json)

**Hiding 32 subwords nearly erased the first-subword clue, yet
90.11% of the earlier records were still found with character
triples.** Reading those selections saved 0.06678 bits per new ID
against the suffix alone. Scoring the entire observed suffix under
each earlier record found 97.45%, at the cost of twelve scoring
passes per query.

## Move the record and keep the question fixed

[F342](../00342-subword-resume/README.md) used the 64 IDs directly
before a protected 96-ID suffix. It found a strong local clue. The
first observed subword alone identified its preceding passage in 7,923
of 8,192 trials. Here every question has two versions. Hide the 32
intervening IDs in Gap32, present the preceding 64 IDs as the record
and feed the selected text directly to the same frozen F258 reader.
Give no hint that there was a gap. The two record versions overlap
by 32 IDs. Moving them changes both the content and the join.

| Condition | Record | Omitted between | Observed suffix | Prediction targets |
|---|---|---|---|---|
| Adjacent | 33–96 | None | 97–192 | 193–224 |
| Gap32 | 1–64 | 65–96 | 97–192 | 193–224 |

Indices in this table start at one. Store four records from different
stories in a random order. Resume each story once in independent,
globally shuffled trials. A selector observes the four available
records and one query with no story tag, trial number or access to
other choices. Swap uses an exchanged query for selection only.
Concatenate the chosen record with the intact query. Score 32 new
IDs, exposing earlier true targets as we advance. No training.

## New open panel

Inspect 100,000 TinyStories in shard 42. Exclude 87,605 short
documents, 189 duplicates or previously seen documents and 39
windows containing blank lines. Of 12,167 remaining windows, two
had exact F257 training hits on their adjacent records. One also
matched an earlier record, one a query and one a query plus targets.
Exclude both windows. Take the first 8,704, each with a uniformly
sampled 224-ID span with text on both sides. No filter on names,
topics or repeated clues. Shorter fragments can recur.

## Can these earlier records help in principle?

Use 128 pilot quartets (512 stories) separately from the 2,048
report quartets. Located receives the correct record. Recent always
uses the last arrival. Suffix uses only the 96 observed IDs.

| Pilot | Located | Recent | Suffix | Saved vs Recent | Saved vs Suffix |
|---|---:|---:|---:|---:|---:|
| Adjacent | 2.35448 | 2.47732 | 2.43459 | 0.12285 | 0.08011 |
| Gap32 | 2.34677 | 2.49296 | 2.43459 | 0.14619 | 0.08782 |

Both passed the [locked gates](../tasks/00336-subword-gap.json)
on all 32 target positions, requiring at least 0.02 bits saved
over Recent and positive savings over Suffix. Source bytes matched
the original documents at all cuts. Both versions had identical
queries and targets. Pilot checks reproduced F325 keys and scores.
A new trial permutation and replacing other queries preserved the
expected choices and scores. Altering later inputs left first
predictions fixed. Direct Trigram reads matched fixed-address
scores. The two suffix-only reads agreed exactly.

## What the missing subwords changed

The first observed ID gave away 96.02% of adjacent records and
only 29.31% of the earlier records. Under its own adjacent record
that ID cost 2.45 bits, against 19.10 after unrelated records. With
the omission those costs became 18.54 and 19.35 bits. An independent
forward with 31 dummy IDs after each record and no query in the
input reproduced all 65,536 first costs exactly. This isolates the
loss of the local continuation cue.

Scoring more of the **observed suffix** after each record recovered
most of the advantage. One prices the first observed ID, First32
prices 32 and Likelihood all 96. Each chooses the lowest total cost.
All reported address wins for these three were strict. The bits below
measure predictions on **32 further unseen IDs**. Lower is better.
Each column of records counts wins among 8,192 trials. Random is
the expectation over all four fixed choices.

| Selection | Adjacent correct | Gap32 correct | Adjacent bits | Gap32 bits | Gap32 first unseen, bits |
|---|---:|---:|---:|---:|---:|
| Suffix | — | — | 2.48626 | 2.48626 | 2.48765 |
| Recent | 2,048 (25.00%) | 2,048 (25.00%) | 2.53714 | 2.55399 | 2.59077 |
| Random | 2,048 (25.00%) | 2,048 (25.00%) | 2.53455 | 2.55102 | 2.57521 |
| Swap | 2,081 (25.40%) | 2,035 (24.84%) | 2.53093 | 2.54880 | 2.56775 |
| Index | 2,257 (27.55%) | 2,289 (27.94%) | 2.53095 | 2.54756 | 2.56740 |
| Peak | 2,453 (29.94%) | 2,495 (30.46%) | 2.52477 | 2.53837 | 2.54673 |
| Trigram | 7,569 (92.40%) | 7,382 (90.11%) | 2.42222 | 2.41947 | 2.42085 |
| Sign | 7,568 (92.38%) | 7,351 (89.73%) | 2.42372 | 2.42284 | 2.42513 |
| Float | 7,674 (93.68%) | 7,474 (91.24%) | 2.42136 | 2.41988 | 2.42477 |
| One | 7,866 (96.02%) | 2,401 (29.31%) | 2.41579 | 2.54076 | 2.56240 |
| First32 | 8,191 (99.99%) | 7,397 (90.30%) | 2.40923 | 2.41769 | 2.41875 |
| Likelihood | 8,192 (100.00%) | 7,983 (97.45%) | 2.40922 | 2.40433 | 2.40468 |
| Located | 8,192 (100.00%) | 8,192 (100.00%) | 2.40922 | 2.40007 | 2.40104 |

Trigram compares character triples by Jaccard overlap. It found
1,847, 1,861, 1,852 and 1,822 of the 2,048 earlier records at
successive arrival positions. Swap exchanged the queries used for
selection across independent quartets, then used each trial's own
suffix for prediction. Index looked up the three most probable
eligible IDs absent from the suffix, with 2,497 Gap32 hits and
Recent otherwise. Peak scanned all eligible IDs. Both cost more
than leaving memory closed. Sign and Float reused the frozen
[F325 keys](../00325-subword-suffix/README.md). Float gained
1.12 address points over Trigram in Gap32 (0.32 to 1.94). It cost
0.00041 more bits per new ID in the same cases.

## Paired evidence

All six required lower bounds were positive. Use 5,000 bootstrap
draws of exchange pairs of quartets. Each draw keeps eight stories
together across selectors and conditions.

| Primary Gap32 Trigram gain | Estimate | Paired 95% interval |
|---|---:|---:|
| Correct address over chance, points | 65.11 | 64.45 to 65.76 |
| Correct address over Swap, points | 65.27 | 64.14 to 66.39 |
| Bits over Recent | 0.13452 | 0.13008 to 0.13894 |
| Bits over Random | 0.13155 | 0.12810 to 0.13502 |
| Bits over Swap | 0.12932 | 0.12500 to 0.13379 |
| Bits over Suffix | 0.06678 | 0.06341 to 0.07022 |

These cross-condition changes are descriptive. Positive values
mean Gap32 lost correct addresses or spent more bits per new ID.

| Selection | Address points lost (95% interval) | Extra bits (95% interval) |
|---|---:|---:|
| One | 66.71 (65.70 to 67.71) | +0.12497 (+0.12077 to +0.12929) |
| First32 | 9.69 (9.07 to 10.33) | +0.00847 (+0.00542 to +0.01149) |
| Likelihood | 2.55 (2.21 to 2.89) | −0.00490 (−0.00771 to −0.00205) |
| Trigram | 2.28 (1.56 to 3.00) | −0.00275 (−0.00593 to +0.00044) |
| Sign | 2.65 (2.01 to 3.30) | −0.00088 (−0.00394 to +0.00216) |
| Float | 2.44 (1.86 to 3.02) | −0.00148 (−0.00453 to +0.00144) |
| Located | 0 by construction | −0.00916 (−0.01183 to −0.00642) |

With the correct record supplied, the older passage improved the
average prediction despite the lost local clue. It also contained
32 earlier IDs excluded from Adjacent and could contain additional
character or topic cues. These conditions cannot separate that
content change from the effect of dropping intervening text.
Only four unrelated stories compete. A larger bank will include
more stories with shared characters and vocabulary.

## Work and reproducibility

Each trial exposes 352 IDs, 616 bytes packed at 14 bits or 704 at
uint16. A 160-ID read uses 280 or 320 bytes before prediction.
The original records stay accessible. Sign adds four 48-byte
keys and Float four 1,024-byte FP16 keys, with the same models,
projection and centers as [F342](../00342-subword-resume/README.md).

For all 8,192 Gap32 queries together, Trigram took 2.68 s.
Generating Sign and Float took 3.51 s for records and 10.74 s
for queries, scanning both 0.018 s. The shared forecast for
Index and Peak took 0.86 s plus 6.40 s of lexical work. Pricing
all 96 observed IDs took 11.49 s for twelve passes per trial,
three groups of 32 per candidate. First32 and One reused those
tables. The independent query-free check cost 1.43 s. Reading
the chosen Trigram payload took 1.14 s. Measurements are batched
on a shared RTX 4090 with CPU selection steps. The scoring process
peaked at 1,290 MiB in GPU samples. No online speed claim follows.

Seventeen synthetic tests passed. GPU replay reproduced the two
conditions. Independent CPU checks verified the source documents,
both record alignments, selection tables, scores and paired changes.
The closed exam stayed sealed.

Use a fresh output directory, [Makefile](Makefile), original open
TinyStories shards, `DATA` pointing at the archived studies and
`CACHE` pointing at the [F257 cache](../00257-subword-corpus/README.md).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check the [gates](../tasks/00336-subword-gap.json) against
`$OUT/setup.json` before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
