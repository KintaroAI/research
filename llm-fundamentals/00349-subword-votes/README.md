# F349 · Do retrieval neighbors predict what comes next?

**Negative · Pilot chose zero memory weight** · [Plan](../tasks/00337-subword-votes.md)
· [Lookup](../dev/vote_lookup.py) · [Scoring](../dev/vote_probe.py)
· [Runner](../dev/subword_votes.py) · [Tests](../dev/test_subword_votes.py)
· [Independent recount](../dev/audit349.py) · Source `02c71d62`

The frozen reader alone outperformed every positive retrieval weight
on the pilot. With a fixed 1% contribution on separate stories, voting
from the ten nearest 48-byte keys **increased loss by 0.01249 bits/ID**.
Shuffling those neighbors' continuation labels gave almost the same
result. The full continuous scan also failed, so the compression and
tree search cannot explain this failure on their own.

## The prediction task

Take [F339](../00339-subword-indexscale/README.md)'s 98,304 consecutive
16-subword passages from the F257 open report stream. Store the actual
next ID as each passage's value. Keep all passages, repeats and story
boundaries. Choose the ten most similar passages to the most recent
16 IDs and vote uniformly over their next IDs. Original position
breaks ties.

* **Float** scans every continuous Synopsis key. Each key contains
  512 FP16 coordinates. Subtract the F310 center and normalize before
  comparison.
* **Packed** scans the same bank after coding each key into 48 bytes
  with the frozen F286 dictionary. This was the primary test.
* **Beam** searches the F339 grouped tree at width 16, then chooses
  ten from 48 individually scored packets.
* **Literal** votes over *all* records with the longest matching suffix
  of up to 16 IDs. Back off to frequencies over the bank if the final
  ID is absent.

On the [F342](../00342-subword-resume/README.md) pilot and evaluation
stories from shard 41, predict positions 160, 168, 176 and 184 in the
original 192-ID windows. The [frozen F258](../00258-subword-dense/README.md)
reader sees 96 to 120 observed IDs from position 64 onward, including
earlier correct answers. The query contains no next ID. A vote
distribution M contributes a fraction λ of the final probability,
(1 − λ)P + λM, with P the unchanged reader distribution. The reader
receives no retrieved text. All models and the datastore stay fixed.

## Choose the weight on the pilot

The 512 pilot stories gave 2,048 predictions. The table shows bits
per target ID, lower is better.

| Memory share | Float | Packed | Beam | Literal |
|---:|---:|---:|---:|---:|
| 0% | 2.30055 | 2.30055 | 2.30055 | 2.30055 |
| 0.1% | 2.30161 | 2.30180 | 2.30179 | 2.30109 |
| 0.5% | 2.30636 | 2.30689 | 2.30684 | 2.30337 |
| 1% | 2.31269 | 2.31339 | 2.31333 | 2.30642 |
| 2% | 2.32582 | 2.32671 | 2.32662 | 2.31302 |
| 5% | 2.36696 | 2.36819 | 2.36804 | 2.33529 |
| 10% | 2.43958 | 2.44132 | 2.44105 | 2.37765 |
| 20% | 2.59935 | 2.60214 | 2.60165 | 2.47694 |

Pick the smallest minimizing λ for Float, Packed and Literal. Beam
inherits Packed's choice. All weights went to zero. The reader scored
**2.37589 bits/ID** on the 32,768 evaluation targets from
8,192 different stories. Packed failed the requirement to select a
positive weight, save at least 0.005 bits per target and beat a
permutation with positive lower bounds. The conditional 70% retention
test for Beam did not apply.

## Fixed 1% diagnostic

Shuffle the continuation values once while preserving their counts,
then use the same neighbors for intact and permuted labels. This
diagnostic was set before qualification and cannot override the
pilot. A positive saving means fewer bits than the comparison.

| Lookup | Bits/ID | Saving vs reader (95% interval) | Saving vs permuted (95% interval) |
|---|---:|---:|---:|
| Float | 2.38817 | −0.01228 (−0.01279 to −0.01164) | −0.00002 (−0.00085 to +0.00082) |
| Packed | 2.38838 | −0.01249 (−0.01289 to −0.01199) | −0.00013 (−0.00087 to +0.00060) |
| Beam | 2.38770 | −0.01181 (−0.01250 to −0.01097) | +0.00082 (−0.00006 to +0.00176) |
| Literal | 2.37884 | −0.00294 (−0.00397 to −0.00181) | +0.00911 (+0.00798 to +0.01030) |

| Lookup | Received a correct vote | With permutation | Mean vote mass on truth | With permutation |
|---|---:|---:|---:|---:|
| Float | 12.41% | 10.90% | 1.51% | 1.31% |
| Packed | 12.20% | 10.89% | 1.47% | 1.32% |
| Beam | 12.18% | 10.90% | 1.46% | 1.32% |
| Literal | 49.40% | 17.00% | 21.75% | 1.31% |

For Packed, only **3,997 of 32,768** targets received a vote. When
no neighbor voted for the answer, mixing in 1% cost exactly
−log₂(0.99) ≈ 0.01450 bits. Literal recovered much more information,
but still hurt relative to the reader. It beat Packed by 0.00955
bits/ID (0.00841 to 0.01075). The saving for Float versus Packed was 0.00021
(−0.00016 to +0.00068), an unresolved difference.

### Does a longer matching suffix help?

| Longest matching suffix, IDs | Count | Reader | Float | Packed | Beam | Literal |
|---|---:|---:|---:|---:|---:|---:|
| 0–1 | 7,076 | 2.68118 | 2.69286 | 2.69341 | 2.69093 | 2.68019 |
| 2–3 | 18,035 | 2.44632 | 2.45850 | 2.45877 | 2.45856 | 2.45060 |
| 4–16 | 7,657 | 1.92788 | 1.94096 | 1.94073 | 1.94058 | 1.93131 |
| Exactly 16, included above | 2 | 3.93854 | 3.95224 | 3.95224 | 3.95224 | 3.94509 |

The 629 queries with no matching final ID used the full label histogram
for Literal. Two exact repetitions give too little evidence about
verbatim recall. The [F284](../00284-subword-adapt/README.md) writer
learned to pair stories with synopses. An informative next comparison
would use the frozen reader's final hidden state on the same 16 IDs
as a key, holding the memory, answers and pilot policy fixed.

All 5,000 paired bootstrap draws keep the targets of the original
2,048 story quartets together. Intervals condition on the reused open
bank, pilot choice and one permutation. The evaluation stories were
previously scored in F342. The pilot and evaluation stories here are
disjoint, have no overlap with the store's canonical stories in shard
49 and have no exact 96-ID observations in the store.

## Cost

All three vector methods store 196,608 bytes of continuation IDs.
Float uses 100,663,296 key bytes plus the 4,096-byte center.
Packed uses 4,718,592 key bytes plus the shared 4,194,304-byte
dictionary. Its query encoder also uses the center. Beam adds
67,106,816 FP16 parent bytes and 393,216 bytes of positions.
Its 382 parent comparisons and 48 leaf comparisons cost 393,472
message bytes per query, or 442,816 with uncached leaf dictionary
references and positions. An exact scan scores 98,304 keys. Literal
uses 3,145,728 bytes of text IDs and a 393,216-byte ordering,
plus continuation IDs. The number of literal matches varies with
the query. The counts exclude model weights, work buffers, and common
reader and query computations.

In one timed pass over all 32,768 queries, CPU lookup took 40.81 s
for Float, 41.31 s for Packed and 16.96 s for Beam. The full Packed
measurement includes decoding the bank once. The timings exclude
query encoding and index construction. This single pass over batches
does not establish per-query serving speed.

## Qualification and reproduction

The first reader check on a 3090 missed F342's 4090 reference,
2.387772 versus 2.388149 bits/ID on the complete 32-target pilot.
We moved just the reader to its original 4090. Checking later-ID
changes on a shortened projection batch then changed 18 of 32,768
first-query bytes by one unit each. Repeating the perturbation at
the original batch shape across all 512 stories reproduced every
first forecast cost and first-query byte. Neither failed check
reached the neighbor vote comparison. The model, pilot, grid and
decision stayed fixed.

Five tests passed. Every F339 packet matched. Its 768 reference
paths and scores, 32 self-neighbor controls and damaged labels passed.
F342's evaluation costs matched within 1e−10 and its predicted IDs
matched exactly. Replay produced byte-identical scores. A CPU recount
verified the stored packets, queries, rankings, paths, suffix choices,
votes, intervals and decisions. The closed exam stayed sealed.

Use [the Makefile](Makefile) with the source 3090 and 4090 in that
order. Each GPU had a 25% memory limit. Both exact scans and beam
lookup ran on CPU. Use NumPy 2.4.2 and PyTorch 2.10.0+cu128.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00337-subword-votes.json) and
admit before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
