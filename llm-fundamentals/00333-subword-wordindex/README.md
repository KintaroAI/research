# F333 · When should the reader open one older record?

**Complete · Inconclusive** · [Plan](../tasks/00321-subword-wordindex.md)
· [Cases](../dev/wordindex_panel.py)
· [Index](../dev/wordindex_probe.py)
· [Study](../dev/subword_wordindex.py)
· [Scoring](../dev/wordindex_score.py)
· [Tests](../dev/test_subword_wordindex.py)
· [Audit](../dev/audit333.py)
· [Recount](../dev/recount333.py)
· Source `f8203dd6` · Recount `0f0a5d63` · `exp/00333`
· [Results](/home/user/data/research/llm-fundamentals/exp_00333/001_wordindex/verified.json)

**At 32 records the index needed six probes.** When it found a word, it always chose the same one
as exhaustive Peak. Nevertheless, replacing recent text on every
hit made ordinary prediction worse. The guarded reader saved 41.40
bits on 210 repeat opportunities and lost 37.29 elsewhere, leaving
no clear gain across the 65,536 predictions.

## Include every query

[F329](../00329-subword-recall/README.md) knew every next word had a
unique earlier mention. Ordinary prediction includes cases with no
useful record, punctuation and story changes. Keep all of them.

Read new open TinyStories in source order, separated by two newlines.
Group whole stories into disjoint bundles, take a seeded crop and
make eight forecasts 64 IDs apart in each. Supply true observations
between forecasts. Change only the number of earlier 64-ID records
available at identical cuts. **Recent** always gets the latest 160
consecutive IDs, the same number of reader positions as each selective
read. The protected suffix is 96 IDs. Keep the
[F258 reader](../00258-subword-dense/README.md) frozen.

## Lookup and abstention

First run the reader on the suffix alone. Consider lowercase or
initial-capital words encoded as a single ID, with at least three
letters. Exclude the 100 most frequent training IDs and every ID
visible in the suffix. Preserve leading-space distinctions. Retain
the latest whole occurrence of each eligible ID in a direct-address
table.

* **Index** looks up the highest-probability IDs in order. It chooses
  the first available occurrence, with smaller IDs breaking ties.
  Inspect at most one plus the ceiling of log₂ of the record count,
  counting misses. **Peak** scans all eligible older positions with
  the same ordering. On no hit keep Recent.
* **Margin** additionally requires probability at least 5% and at
  least twice the runner-up. Use the largest of the second hit
  and the first unprobed probability as a conservative runner-up.
  **Boundary** rejects any winner preceding a later visible blank
  line. **Guard** requires both. A rejection keeps Recent.
* **Swap** uses another bundle's forecast at the same offset.
  **Mass** sums probabilities and **Capital** counts initial
  capitals, assigning each distinct ID to its latest eligible
  record. **Unique** scans for Peak among singletons.
* **Located** receives the true next ID and story start. It opens
  the latest eligible occurrence in the same story, otherwise Recent.
  An opportunity means Located can open a record earlier than
  Recent. Only this diagnostic uses the answer and actual story
  boundaries.

## Source checks

From 162,588 documents inspected in shards 39–40, exclude 1,071
earlier or duplicate stories and eight empty documents. Keep
161,509 distinct sources, none overlapping prior shards 00–38,
49 or the previous name, suffix and recall examples by normalized
story. The first 2,048 bundles provide 16,384 pilot queries. The
remaining 8,192 provide 65,536 ordinary exposures. Reconstructing
whole bundles reproduced all token IDs, crop offsets and current
story starts. No 96-ID query matched a complete span in the
396,669,301 training IDs. Shorter phrases can recur.

## How much room is there?

On the independent pilot, only 41 of 16,384 exposures offered an
eligible same-story word before the most recent 160 IDs. Located
saved 1.946 bits on those opportunities, clearing the minimum 0.10
over at least 16 cases. That became only **0.00487 bits per target**
across the full pilot, from 1.92520 to 1.92033. A further 8,619 cuts
already contained all of the current story in the suffix. A method
that improves almost every repeat can still hurt overall.

The [qualification gates](../tasks/00321-subword-wordindex.json)
also reproduced F329 next-ID forecasts and exact 160-ID scores.
Altering the older records left the suffix-only forecast unchanged.
A mixed read using every possible address once matched the corresponding
fixed-address reads exactly. No pilot thresholds were fit.

## Primary result at 32 records

The planned test required positive savings against Recent overall
and on opportunities, with at most 0.01 bits additional cost on
unrelated histories. All point estimates passed. The overall lower
confidence bound did not. Intervals use 5,000 paired draws, resampling
the entire 16 queries of each exchange pair.

| Guard minus Recent, expressed as bits saved | Queries | Mean | 95% interval |
|---|---:|---:|---:|
| All | 65,536 | +0.000063 | [−0.000528, +0.000610] |
| Same-story opportunity | 210 | +0.1972 | [+0.1172, +0.2931] |
| Current story entirely in suffix | 33,705 | 0 | [0, 0] |

Guard accepted 799 lookups. On 539 the latest eligible hit was
in the most recent record anyway. Of 260 changes, 91 happened on
opportunities, 85 chose the right address and 82 consulted the
next true ID. The other 169 changes cost 37.29 bits in total. No
changes occurred when the suffix contained the whole current story.

| Policy | Older reads | Right address out of 210 | All bits | Opportunity bits | Unrelated bits |
|---|---:|---:|---:|---:|---:|
| Recent | 0 | 0 | 1.998149 | 5.0176 | 1.8566 |
| Guard | 260 | 85 | 1.998086 | 4.8204 | 1.8566 |
| Boundary | 853 | 118 | 1.997981 | 4.5834 | 1.8566 |
| Margin | 13,138 | 85 | 2.023364 | 4.9184 | 1.8579 |
| Index | 57,464 | 118 | 2.081943 | 4.7595 | 1.8604 |
| Peak | 60,685 | 118 | 2.087423 | 4.8082 | 1.8606 |
| Swap | 58,045 | 5 | 2.086741 | 5.3329 | 1.8611 |
| Unique | 62,803 | 63 | 2.094150 | 4.9770 | 1.8597 |
| Mass | 60,470 | 119 | 2.086252 | 4.7814 | 1.8608 |
| Capital | 58,973 | 9 | 2.080283 | 5.1471 | 1.8586 |
| Located | 210 | 210 | 1.993202 | 3.4736 | 1.8566 |
| Suffix only | — | — | 2.042097 | 5.0874 | 1.8587 |
| Full 288 | — | — | 1.987401 | 3.8850 | 1.8559 |

The visible boundary filter accounted for much of the protection.
Adding the probability margin removed 593 more older reads but
also lost 33 correct opportunities. Full 288 positions did better
overall even than the supplied single-word address. Exact repeats
capture only one possible use of older context. The controls and
length sweep are descriptive.

## More hits as the index grows

Each row uses the same 65,536 forecast positions. A hit means that
an eligible ID exists under the bounded probes. “ID matched” counts
the next true ID among these winners. Many are in the recent record
or another story. “Useful ID” restricts the count to opportunities.

| Records | Probes | Hits | ID matched | Useful ID / opportunities | Guard older reads | Guard bits | Index bits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2,789 | 419 | 0 / 0 | 0 | 1.998149 | 1.998149 |
| 2 | 2 | 9,206 | 925 | 69 / 126 | 163 | 1.997837 | 2.001151 |
| 4 | 3 | 20,754 | 1,511 | 107 / 185 | 276 | 1.998133 | 2.013094 |
| 8 | 4 | 37,604 | 2,474 | 116 / 210 | 305 | 1.998120 | 2.035924 |
| 16 | 5 | 53,576 | 3,791 | 113 / 210 | 290 | 1.998088 | 2.062045 |
| 32 | 6 | 62,091 | 5,143 | 107 / 210 | 260 | 1.998086 | 2.081943 |

At 32 records Peak always had an eligible word. Index missed on
3,445 queries and used Recent. On every hit at every tested length
the bounded address and ID equaled the exhaustive answer. The
opportunity count stopped growing after eight records. Longer
TinyStories histories here mostly add unrelated words. A stronger
test of retrieval depth needs facts that persist across that distance.

## Cost of refusal on the short tasks

At three records allow three probes. Keep the latest occurrence per
ID. F329 instead removed repeated IDs, and this implementation checks
word boundaries independently at the beginning of each record.

| Three records | F329 correct out of 768 | Next-ID bits | F325 paired wins out of 384 | Address changed across edits |
|---|---:|---:|---:|---:|
| Recent | 256 | 3.7566 | 116 | 0 |
| Guard | 516 | 3.7094 | 125 | 38 |
| Boundary | 593 | 3.6244 | 133 | 51 |
| Index | 593 | 3.6244 | 130 | 50 |
| Peak | 655 | 3.4720 | 192 | 92 |
| Unique | 674 | 3.4028 | 200 | 96 |
| Swap | 279 | 3.7687 | 130 | 31 |
| Margin | 516 | 3.7094 | 127 | 38 |
| Mass | 654 | 3.4747 | 199 | 98 |
| Capital | 334 | 3.6454 | 197 | 67 |

On F329 Index found a word 625 times and that word matched the true
next ID 505 times. It still picked the correct record on 43 of 143
misses through Recent. Guard accepted only 463, dropping 77 correct
addresses relative to Index. No blank line was visible.

On F325 the 384 pairs contain 768 exposures. Index hit on 209 and
missed on 559. It hit in both versions of 68 pairs (24 wins) and
neither version of 243 pairs (79 wins). The rest had one hit.
Guard accepted only 71 exposures, including both versions on nine
pairs (four wins). It accepted neither on 322 pairs (103 wins).
These fallback wins require no successful retrieval.

## Costs to count

A direct table of 10,000 signed 16-bit offsets takes 20,000 bytes.
Another 20,000 remembers the preceding occurrence for the singleton
control. The relative offsets fit at these lengths. At 32 records
the original 2,144 IDs cost 3,752 bytes packed to 14 bits or 4,288
bytes as uint16. All remain accessible. A 96-ID suffix takes 168 or
192 bytes. A selected 64-ID record takes 112 or 128 more.

The index reduces address probes after the forecast. It still takes
a vocabulary pass, ranking and a maintained word table. The query
produces 20,000 BF16 logit bytes, temporarily normalized in FP64.
One deployed decision would use a 96-position query followed by
a 160-position read even when it falls back to Recent. The comparison
rebuilds each full index from the observed history and shares the
longest lookup across nested budgets. It also measures every fixed
reader payload outside the search procedure to score all decisions.

Over all ordinary exposures, the largest budget required 393,216
ID lookups. An early stop at the first hit would have taken 132,832
for Index alone. Guard also uses a runner-up. With an RTX 4090 and
concurrent work, querying took 7.57 s and reading the selected 160
positions took 6.73 s. The CPU spent 31.61 s rebuilding the index
and checking separators, 40.62 s sorting the vocabulary and 0.077 s
loading offsets. Decisions across all budgets took 0.143 s. The
exhaustive controls used 10.69 s after shared preparation. Reading
every possible record for evaluation took 214.27 s. The F333 process
peaked at 3,204 MiB of sampled GPU memory.

The O(log N) bound covers ID probes for N records. Rebuilding still
scans the observed history, and ranking is over the full vocabulary.
Neither sublinear end-to-end time nor a practical speedup follows.

## Reproduce

GPU replay reproduced predictions and scores. The first CPU checker
matched the documents, choices and short tasks, then attempted numeric
subtraction on two absent means. A one-record memory has zero
opportunities before Recent. The revised entry point requires both
means to be absent precisely when a subgroup is empty. Original
source hashes, recorded outputs and thresholds stayed fixed.
Eleven tests, checks of the new comparator and the full CPU rerun
passed. The CPU verified every address, score table and interval.
The closed exam stayed sealed.

Use a fresh output directory and the [Makefile](Makefile) with
`DATA` pointing at the archived studies and `CACHE` at the
[F257 cache](../00257-subword-corpus/README.md). The source checker
needs the original open TinyStories documents.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check [all gates](../tasks/00321-subword-wordindex.json) against
`$OUT/setup.json` before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
