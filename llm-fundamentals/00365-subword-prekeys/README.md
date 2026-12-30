# F365 · Can projected parts retrieve a different piece of the same story?

**Negative** · [Plan](../tasks/00353-subword-prekeys.md)
· [Index](../dev/prekey_index.py)
· [Scoring](../dev/prekey_probe.py)
· [Study](../dev/subword_prekeys.py)
· [Tests](../dev/test_subword_prekeys.py)
· [CPU check](../dev/audit365.py)
· Source `839447d8` · `exp/00365`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00365/001_prekeys/verified.json)

**The Paired tree added seven correct passages and displaced 89.**
At 24,576 records and 96 hidden subwords, adding it to literal
retrieval cut top-four coverage from **387 of 1,536 to 305**.
With the source present, prediction savings fell from 0.00591 to
0.00513 bits per future subword. The paired interval for this
change includes zero. The extra index took more time and failed
both improvement criteria.

Even an exhaustive scan of pooled keys found only 33 sources
in four places. Strong results on finding the parent of an exact
excerpt did not transfer to finding different parts of the same
story.

## From an exact excerpt to a disjoint passage

[F361](../00361-subword-shortcut/README.md) used an excerpt to
find its parent among 1,024 records. When each parent key averaged
the original four excerpt keys, 58.08% of queries ranked the
right record first. That comparison included an exact copy of
the query in the stored mean. Here no stored record contains
any of the positions in its query.

Reuse [F360](../00360-subword-longrecall/README.md)'s two
24,576-record banks. Each holds 768 older passages and 23,808
shared distractors. All 1,536 questions run on both banks,
one with the actual passage and one without it. Use the same
96 observed subwords, 32 new targets, shuffles and positions.
The main condition hides 96 subwords between the stored passage
and the observed text. At gap 0 an adjacent 64 replaces the
older passage. Content changes with distance.

## Form four finalists

* **Mean** uses frozen [F332 Paired](../00332-subword-align/README.md)
  from the [F353](../00353-subword-placement/README.md) word
  tests. Encode each 16-subword piece separately and apply
  the 128-coordinate search projection. Average four keys for
  the record and six for the query. Accumulate in FP64 and
  store each average in FP16. The mean ignores the order
  of whole pieces. Rank by cosine.
* **Sign** uses the same pooled keys and 384 signs from the
  first 128 input rows of F325's random projection. Rank by
  Hamming agreement. Both Paired routes follow F361 in omitting
  validation centering.
* Both trees use F360's balanced construction. Each non-root
  node stores a normalized sum in FP16. Score both children
  of each surviving node, retaining up to 16 branches per level.
  After 13 levels, 318 branch scores leave 48 exact leaf scores.
* **Rare** reruns F360's bounded lookup of the 16 least common
  matching subwords and adjacent pairs. Each key returns up to
  15 addresses. Score the union by inverse document frequency
  across all distinct shared keys. No learned key is required.
* **Mean+Rare** alternates the ranked lists starting with Mean
  and skips duplicate addresses until it has four. **Sign+Rare**
  does the same with Sign. Both pay for both searches. For
  comparison, reuse F360's original **Grouped** tree and
  **Mixed** combination. Grouped uses a different writer,
  centering and pooling from Sign at the same byte budget.

**First** opens the top address. **Price** ranks four passages
by how cheaply [F258](../00258-subword-dense/README.md) predicts
the 96 observed subwords after each. **Guard** opens Price's
winner only if it saves more than 14.585 bits on the last
64 observed subwords versus their recent prefix alone. This
reuses evidence from selection. Otherwise keep only the
96 observed subwords, called **Suffix**.

After all choices are fixed, predict 32 new subwords with earlier
true targets visible. Put any opened passage immediately before
the 96 observed subwords with no gap marker. **Located** supplies
the true address. **Full** supplies all 256 preceding subwords.
These open examples have already been scored in F360. No training
and no closed exam access.

## Where the search failed

At gap 96, the full Mean scan found 2.15% of the correct records
in four places. Projecting before pooling improved over projecting
a folded parent (33 versus 5, +1.82 percentage points, paired 95%
interval +1.04 to +2.60). The exact scan of F360's older sign keys
found 229. Rare covered 387 using a bounded lookup. The new keys
already struggled before choosing a path through the tree.

**Scan** ranks all 24,576 records per query. **Kept** counts
correct addresses found in both the exhaustive and selective
top four. **New** counts correct addresses that entered when
other candidates were pruned. The Direct parent uses the same
six-piece query. Full scans serve only as diagnostics.

| Gap | Key | Scan first | Scan top four | Kept | New | Tree top four |
|---:|---|---:|---:|---:|---:|---:|
| 96 | Direct | 0 | 5 | — | — | — |
| 96 | Grouped | 111 | 229 | 141 | 26 | 167 |
| 96 | Mean | 10 | 33 | 23 | 5 | 28 |
| 96 | Sign | 9 | 23 | 17 | 1 | 18 |
| 0 | Direct | 0 | 4 | — | — | — |
| 0 | Grouped | 149 | 315 | 193 | 44 | 237 |
| 0 | Mean | 32 | 69 | 54 | 6 | 60 |
| 0 | Sign | 15 | 48 | 39 | 13 | 52 |

At the same 48-byte leaf budget, Sign found 18 at gap 96 versus
167 for Grouped, a loss of 9.70 percentage points (8.07 to 11.39).
With adjacent text the new routes still lagged. F332 learned
to match neighboring 16-ID pieces. Whether another training
objective, different pooling or centering would change this
result remains open.

## Competition for the four places

Mean's four candidates included just 12 correct sources that
Rare missed at gap 96. Even a perfect merge limited to these
two lists could gain only 0.78 percentage points. Alternating
their rankings added seven and pushed out 89 of Rare's hits.

Shared, learned only and Rare only count questions with a correct
address on both lists, just the learned list or just the literal
list. Added and displaced count changes from Rare after fusion.

| Gap | Learned list | Shared | Learned only | Rare only | Union | Shared kept | Added | Displaced |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | Grouped | 84 | 83 | 303 | 470 | 79 | 61 | 78 |
| 96 | Mean | 16 | 12 | 371 | 399 | 16 | 7 | 89 |
| 96 | Sign | 6 | 12 | 381 | 399 | 6 | 10 | 89 |
| 0 | Grouped | 117 | 120 | 411 | 648 | 108 | 86 | 84 |
| 0 | Mean | 35 | 25 | 493 | 553 | 34 | 15 | 89 |
| 0 | Sign | 32 | 20 | 496 | 548 | 32 | 12 | 88 |

## Does the reader benefit?

At gap 96, Suffix cost **2.44084** bits per new subword, Located
2.36202 and Full 2.31575. The registered comparison required
Mean+Rare to improve both coverage and prediction over Rare.
It missed both point estimates. The improvement over Suffix met
the 0.005-bit floor with a positive lower bound. The upper bound
on missing-source cost stayed below 0.005 bits.

| Mean+Rare, gap 96 | Estimate | Paired 95% interval |
|---|---:|---:|
| Present, top-four coverage gain over Rare, points | −5.34 | −6.64 to −4.10 |
| Present, Guard bits saved vs Rare Guard | −0.00078 | −0.00197 to +0.00034 |
| Present, Guard bits saved vs Suffix | +0.00513 | +0.00324 to +0.00715 |
| Missing, Guard extra bits vs Suffix | +0.00043 | −0.00024 to +0.00126 |

Intervals use 5,000 paired bootstrap draws of the 1,536 stories,
jointly resampling their available and missing trials and holding
the two banks fixed. Other comparisons are descriptive. These
results concern a single writer checkpoint and a previously
studied panel of synthetic stories.

### Present

Each row covers 1,536 queries. First, Price and Guard count
correct addresses out of all trials, including refusals as misses.
Open includes every passage accepted by Guard. The final columns
show bits per new subword. Lower cost is better.

| Gap | Search | Top four | First | Price | Guard | Open | First bits | Price bits | Guard bits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | Rare | 387 | 222 | 341 | 154 | 178 | 2.48189 | 2.46753 | 2.43493 |
| 96 | Grouped | 167 | 85 | 148 | 47 | 62 | 2.49844 | 2.48033 | 2.43835 |
| 96 | Mixed | 370 | 85 | 333 | 143 | 165 | 2.49844 | 2.46675 | 2.43466 |
| 96 | Mean | 28 | 8 | 22 | 10 | 20 | 2.50884 | 2.49242 | 2.44106 |
| 96 | Mean+Rare | 305 | 8 | 279 | 129 | 147 | 2.50884 | 2.47178 | 2.43571 |
| 96 | Sign | 18 | 9 | 17 | 8 | 12 | 2.51157 | 2.49436 | 2.44086 |
| 96 | Sign+Rare | 308 | 9 | 281 | 133 | 149 | 2.51157 | 2.47210 | 2.43512 |
| 0 | Rare | 528 | 334 | 528 | 269 | 290 | 2.47259 | 2.44558 | 2.43025 |
| 0 | Grouped | 237 | 113 | 237 | 122 | 134 | 2.49396 | 2.47503 | 2.43686 |
| 0 | Mixed | 530 | 113 | 530 | 274 | 294 | 2.49396 | 2.44556 | 2.42964 |
| 0 | Mean | 60 | 31 | 60 | 32 | 39 | 2.50758 | 2.49134 | 2.44003 |
| 0 | Mean+Rare | 454 | 31 | 454 | 239 | 255 | 2.50758 | 2.45402 | 2.43114 |
| 0 | Sign | 52 | 17 | 52 | 17 | 22 | 2.50905 | 2.49238 | 2.44126 |
| 0 | Sign+Rare | 452 | 17 | 452 | 236 | 252 | 2.50905 | 2.45452 | 2.43143 |

With gap 96, Mean alone cost an extra 0.00022 bits relative
to Suffix (−0.00036 to +0.00093). Sign also gave no clear
benefit. Sign+Rare saved 0.00572 bits, still short of Rare by
0.00019 at the point estimate. With no gap, Located cost
2.36380 and Price identified the correct address whenever a
search shortlisted it. A forced read still often hurt prediction.

### Missing

Each query also ran on the other bank. With the source absent
at gap 96, Mean+Rare opened a different story 23 times out of
1,536. Using Price without refusal on that bank would have cost
an extra 0.05547 bits. Guard reduced this to 0.00043.

| Gap | Search | Open | First bits | Price bits | Guard bits |
|---:|---|---:|---:|---:|---:|
| 96 | Rare | 35 | 2.50029 | 2.49112 | 2.44106 |
| 96 | Grouped | 15 | 2.50432 | 2.49097 | 2.44086 |
| 96 | Mixed | 24 | 2.50432 | 2.49060 | 2.44103 |
| 96 | Mean | 10 | 2.51270 | 2.49821 | 2.44135 |
| 96 | Mean+Rare | 23 | 2.51270 | 2.49631 | 2.44127 |
| 96 | Sign | 5 | 2.51075 | 2.49340 | 2.44103 |
| 96 | Sign+Rare | 22 | 2.51075 | 2.49346 | 2.44112 |
| 0 | Rare | 34 | 2.49945 | 2.48992 | 2.44119 |
| 0 | Grouped | 15 | 2.50491 | 2.49119 | 2.44072 |
| 0 | Mixed | 30 | 2.50491 | 2.48896 | 2.44096 |
| 0 | Mean | 11 | 2.51223 | 2.49868 | 2.44142 |
| 0 | Mean+Rare | 28 | 2.51223 | 2.49381 | 2.44127 |
| 0 | Sign | 5 | 2.51195 | 2.49680 | 2.44110 |
| 0 | Sign+Rare | 27 | 2.51195 | 2.49182 | 2.44110 |

## A smaller leaf made the tree bigger

Each bank has 24,576 passages, 4-byte placements and 16,382
non-root nodes. Sign's 384-coordinate branch summaries cost
three times as much as Mean's. Despite a smaller leaf, **the
complete Sign index took 31% more space**. These costs exclude
original text, models, temporary arrays and the lexical index.

| Tree | Bytes per leaf | All leaves | FP16 nodes | Placements | Total bytes |
|---|---:|---:|---:|---:|---:|
| Mean | 256 | 6,291,456 | 4,193,792 | 98,304 | 10,583,552 |
| Sign | 48 | 1,179,648 | 12,581,376 | 98,304 | 13,859,328 |

The original 64 subwords per passage cost 2,752,512 bytes
at 14 bits each or 3,145,728 as UInt16. Both new trees use
6,768,384 tree parameters and 165,504 projection parameters
from the 14,031,232-parameter Paired checkpoint. The teacher
and predictor are idle. Sign adds a 196,608-byte FP32 matrix.
The common reader has 6,764,544 parameters.

Rare's [posting and cache sizes](../00360-subword-longrecall/README.md#what-did-the-searches-cost)
are unchanged. It scored 77.40 distinct records per question
at gap 96 and 77.75 at gap 0. The maximum posting visits were
213 and 215 under the 240 cap. A combined search needs both
indexes.

## Elapsed seconds

Measured stages cover 3,072 trials per row. Key includes the
query writer and any sign projection. Ref is the prefix baseline
for Guard. Final uses the selected path only. Totals include
fetching, merging, refusal and packing, under 0.020 seconds
together per new row. Refusal after pricing took under 0.003
seconds. Each guarded read charges 12 candidate passes and two
reference passes, 1,682 input positions before the final 127 or
191.

| Gap | Search | Key | Tree | Rare | Price | Ref | Final | Total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | Rare | — | — | 2.61 | 4.25 | 0.66 | 0.37 | 7.89 |
| 96 | Grouped | 3.98 | 0.78 | — | 4.27 | 0.63 | 0.38 | 10.03 |
| 96 | Mixed | 3.92 | 0.77 | 2.37 | 4.26 | 0.63 | 0.37 | 12.34 |
| 96 | Mean | 3.78 | 0.34 | — | 4.28 | 0.64 | 0.36 | 9.40 |
| 96 | Mean+Rare | 3.72 | 0.34 | 2.60 | 4.38 | 0.63 | 0.37 | 12.05 |
| 96 | Sign | 3.78 | 0.73 | — | 4.28 | 0.65 | 0.37 | 9.81 |
| 96 | Sign+Rare | 3.77 | 0.73 | 2.61 | 4.27 | 0.64 | 0.37 | 12.40 |
| 0 | Rare | — | — | 2.38 | 4.24 | 0.63 | 0.37 | 7.64 |
| 0 | Grouped | 3.99 | 0.77 | — | 4.31 | 0.64 | 0.37 | 10.08 |
| 0 | Mixed | 3.99 | 0.77 | 2.42 | 4.30 | 0.63 | 0.37 | 12.50 |
| 0 | Mean | 3.73 | 0.34 | — | 4.23 | 0.63 | 0.37 | 9.29 |
| 0 | Mean+Rare | 3.81 | 0.34 | 2.68 | 4.27 | 0.64 | 0.37 | 12.13 |
| 0 | Sign | 3.73 | 0.73 | — | 4.20 | 0.62 | 0.37 | 9.65 |
| 0 | Sign+Rare | 3.78 | 0.73 | 2.63 | 4.27 | 0.64 | 0.37 | 12.43 |

Grouped and Mixed use the earlier F360 timings. Rare ran again
here. The GPUs were shared. These batched measurements include CPU
work and transfers, and give no single-query latency guarantee.
The diagnostic scans, direct First and Price reads and static
construction are outside the guarded totals.

Writing means for 23,808 shared distractors took 10.02 seconds,
plus 0.62–0.63 seconds per 1,536 active records. Signs added
0.08 seconds and under 0.008 seconds respectively. Keeping F361's
child batches includes the cost of producing an unused parent.
For both banks together, building Mean took 5.61–5.67 seconds,
Sign 6.81–6.94 and Rare 4.73–5.23. The exhaustive scans took
5.30–7.59 seconds each after encoding. Main scoring took 231.9
seconds and peaked at 2.23 GiB of sampled host memory. The
process used up to 472 MiB on the 3090 and 808 MiB on the 4090
in the samples.

## Next test

Try a key trained to identify older text from a disjoint passage.
Compare training on random distractors with training on the wrong
stories selected by Rare. Check key quality with a full scan
before paying for reader calls. Keep Rare alone as the baseline.

## Qualification required the original writer GPU

The first setup attempt assumed F361 stored a flat list of
queries. The archive groups four excerpts per record. After
fixing that indexing error, the second setup failed a real
test. The 4090 reproduced only 4,034 of 4,096 top choices on
the first F361 bank. The registered minimum was 99%, or 4,056.

We repeated the failed [setup diagnostic](/home/user/data/research/llm-fundamentals/exp_00365/diagnose.log)
on the original F361 writer GPU and isolated a second source
of differences. Its record encoder processes four independent
pieces per row and returns the original children before any
exchange across pieces. Encoding each as a standalone query
changes the batch shape. The standalone queries here always
use the query path.

| Device | Record path | Top choices matching F361 | Correct out of 4,096 |
|---|---|---:|---:|
| RTX 4090 | Standalone pieces | 4,034 | 2,401 |
| RTX 4090 | Original batches | 4,018 | 2,395 |
| RTX 3090 | Standalone pieces | 4,078 | 2,394 |
| RTX 3090 | Original batches | 4,096 | 2,394 |

The count of correct answers can be nearly identical even
when individual decisions differ. We used the **3090 and the
original child batches** for the Paired writer, leaving the
F258 reader on F360's 4090. All 1,024 original means matched
exactly in the F361 check. Of 4,096 individual projected query
vectors 2,855 had small numerical differences, as did 214 direct
parent keys. The minimum cosine in each group exceeded
0.99999998, above the 0.999 gate. No qualification thresholds
changed. The report questions were held until all checks passed.

The independent 256-story F360 pilot reproduced Suffix at
2.38825 bits per new subword, Full at 2.26149 and Located at
2.31340 for gap 96 and 2.29797 for gap 0. All supplied references
cleared the 0.02-bit requirement. Both pilot trees reproduced
full scans at exhaustive width. Rotating self-queries moved all
32 expected first choices. Scrambling questions and changing
unrelated rows preserved individual selections. Perturbing
future inputs preserved the first prediction. Pilot conditional
reads recovered the expected Price and Suffix costs.

## Reproduce

All 26 tests passed. A model replay matched every output. A
separate CPU implementation checked both banks, the signs and
means, tree paths and exhaustive rankings, decisions, conditional
read costs and paired contrasts. Rare reproduced the archived
F360 choices and costs exactly.

Use the [Makefile](Makefile), with `DATA` pointing to the archived
fundamentals studies through F361 and `CACHE` to the F257 cache.
Match the devices in PCI bus order locally, reader first.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1,0
make test preflight
```

Check all [gates](../tasks/00353-subword-prekeys.json) in
`$OUT/setup.json` before proceeding.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The verification target includes the CPU audit. For the device
diagnostic alone, from the same directory and environment with
`DATA` and `CACHE` set, run

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID ../dev/venv/bin/python -B \
  ../dev/subword_prekeys.py diagnose "$OUT" "$DATA" "$CACHE"
```
