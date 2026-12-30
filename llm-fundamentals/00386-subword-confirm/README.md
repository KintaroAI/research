# F386 · Confirm two checks on fresh interrupted stories

**Success** · [Plan](../tasks/00374-subword-confirm.md)
· [Panel](../dev/confirm_panel.py)
· [Scoring](../dev/confirm_probe.py)
· [Study](../dev/subword_confirm.py)
· [Tests](../dev/test_subword_confirm.py)
· [CPU check](../dev/audit386.py)
· Sources `ac11aa9e`, `6b04e5e1` · `exp/00386`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00386/001_confirm/verified.json)

**Two checks retained 95.21% of Four's prediction benefit
with 41.92% fewer reader positions.** The result repeats
[F383](../00383-subword-finalists/README.md) on fresh stories.
Again the lower bound for the advantage over the 85% retention
floor cleared zero by a small amount.

The learned tree found 411 more correct passages than literal
lookup at two checks. Its prediction advantage remains uncertain.
With four checks, using the learned similarity in the decision
to read reduced harm when the passage was absent. The reader
still recovered only **16.4%** of the benefit of being handed
the right passage.

## A fresh comparison with equal reading budgets

Following [F383](../00383-subword-finalists/README.md), keep
a passage of 64 subwords. Hide the next 96. Observe the next
96, which we call the query. Estimate the average cost to predict
the following 32 subwords, revealing earlier true targets. The
reader, [F258](../00258-subword-dense/README.md), stays frozen.

Each of 3,840 queries has a trial in each of two banks. Both
hold 24,576 passages, with 22,656 shared distractors and 1,920
passages from different subsets of the query stories. Each
query's passage is in exactly one bank. Shuffle bank addresses
and query order independently. The reader has no access to the
hidden text, continuation, source identity or trial ordering when
deciding what to read.

* **Tree** uses the [F370](../00370-subword-offset/README.md)
  Random retriever trained for 4,096 updates. Keep at most 64
  branches at each level. Rank by cosine and retrieve four records.
* **Rare**, from [F360](../00360-subword-longrecall/README.md),
  uses literal subwords and adjacent pairs containing a letter.
  For the 16 rarest matching keys, take up to 15 addresses per
  key. Score the union using summed inverse document frequency of
  all distinct shared keys. Return four records.

**Two** and **Rare2** price only the first two candidates with
the frozen reader. **Four** and **Rare4** price all four. The
winner has the smallest cost of predicting the observed query.
Ties go to the candidate retrieved earlier. The refusal decision
uses two signals. One is the winner's savings on the last 64
query subwords compared with predicting them from their recent
prefix alone. The other is the full-query price difference between
the runner-up and the winner.

Accepting puts the winner immediately before the query for
prediction. Refusing keeps only the query, called **Suffix**.
**Joint4** and **Initial4** keep Four's winner and add its cosine
and margin over the other three to the refusal inputs. Joint4 uses
trained keys and Initial4 uses their untrained version.

### Calibrate away from these stories

Take Two, Four, Joint4 and Initial4 unchanged from F383. Use
the same split and procedure for Rare2 and Rare4, fitting on
the earlier F360 literal winners. Shuffle F360's 1,536 queries
with seed 3801. Use both banks on the first 1,024 queries to
fit a logistic regression predicting whether the selected winner
is the correct source. Standardize by fitting means and population
standard deviations. Penalize slopes by half their squared norm.
On the 512 remaining missing-source trials, accept only scores
strictly above the 26th highest. No future costs enter calibration.

Rare2 had 192 correct winners and Rare4 had 231 in the fitting
sample, both above the floor of 100. Both fits had maximum
absolute gradient below 0.000001. All six rules opened exactly
25 missing-source records in calibration.

## Confirmation

**Suffix** cost 2.41551 bits per new subword. **Located**, using
the known correct older passage plus the query, cost 2.33630.
**Full** used the entire preceding 256 subwords including the
hidden interval and cost 2.28993. Those last two controls
measure the opportunity available with privileged information.

| Two, bits per new subword | Estimate | Paired 95% interval |
|---|---:|---:|
| Present savings above 85% of Four | +0.001269 | +0.000084 to +0.002493 |
| Present savings vs Suffix | +0.011832 | +0.009915 to +0.013798 |
| Missing extra cost vs Suffix | +0.001343 | +0.000532 to +0.002235 |
| Present savings vs Four | −0.000595 | −0.001880 to +0.000674 |
| Missing extra cost vs Four | +0.000395 | −0.000278 to +0.001110 |

Two met all four registered conditions. Its savings above
85% of Four's had a positive lower bound. Its absolute point
savings exceeded 0.010 and the lower bound was above zero.
The upper bound on extra cost when the passage was missing was
below 0.005. Reader positions fell by over 40%. Missing-source
harm was measurable for both Two and Four.

Use 5,000 paired bootstrap draws of the 3,840 queries with
seed 3866 and fixed banks and fitted rules. Keep F383's 93.75%
retention on [F376](../00376-subword-width/README.md)'s open
panel separate. Both panels use the same trained model, reader,
policy split, story distribution and interruption length.

### How the choices changed

Checked counts present queries with the correct source among
the candidates actually priced. Winner counts correct selections
before refusal. Right and Wrong count accepted records in those
3,840 present trials. Missing counts openings in the other
3,840. Saved and Extra are relative to Suffix in the present
and missing trials respectively.

| Method | Checked | Winner | Right | Wrong | Present cost | Saved | Missing | Extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Two | 1,283 | 1,183 | 718 | 136 | 2.40368 | +0.011832 | 197 | +0.001343 |
| Four | 1,514 | 1,271 | 730 | 131 | 2.40308 | +0.012427 | 185 | +0.000948 |
| Rare2 | 872 | 833 | 574 | 134 | 2.40581 | +0.009703 | 148 | +0.001184 |
| Rare4 | 1,108 | 997 | 639 | 112 | 2.40357 | +0.011935 | 158 | +0.001013 |
| Joint4 | 1,514 | 1,271 | 746 | 76 | 2.40251 | +0.012996 | 126 | +0.000097 |
| Initial4 | 1,514 | 1,271 | 757 | 108 | 2.40275 | +0.012760 | 175 | +0.000845 |

Of Four's 231 additional correct candidates, 183 won. Enlarging
the field displaced 95 earlier correct winners. After refusal,
610 correct openings were common to both methods, 108 occurred
only with Two and 120 only with Four. The net increase from
checking twice as many records was **12 correct reads**.
Forcing every winner open cost 2.42937 bits for Two and 2.42287
for Four when the source was available, both worse than Suffix.

## Does learned search improve prediction over literal lookup?

At both budgets, the learned search clearly improved coverage.
Both registered prediction comparisons were **inconclusive**.
Extra costs when the source was missing stayed within the limit,
but the prediction advantage on present trials could include zero.

| Tree vs literal | Coverage gain in points | Paired 95% interval | Bits saved | Paired 95% interval |
|---|---:|---:|---:|---:|
| Two vs Rare2 | +10.70 | +9.01 to +12.50 | +0.002129 | −0.000043 to +0.004299 |
| Four vs Rare4 | +10.57 | +8.75 to +12.42 | +0.000492 | −0.001609 to +0.002661 |

Two and Rare2 checked the right passage together on only 469
questions. Two alone found it on 814, Rare2 alone on 403.
After the decisions to read, the methods had 296 correct openings
in common. Two alone opened the right passage on 422 and Rare2
alone on 278. The gains on one set partly offset losses on the
other. Contributions to the overall advantage for Two were
+0.007959 and −0.005712 bits respectively. The remaining
difference was −0.000117 bits on questions where neither opened
the right source. These counts are descriptive.

### The learned similarity still helps refusal

Joint4 opened 126 missing records versus 185 with Four and 175
with Initial4. It also reduced wrong reads in the present bank.
Its cost increase on missing trials relative to Suffix was
+0.000097 bits (−0.000460 to +0.000675). Its paired advantage
on present trials over the other rules remains uncertain.

| Joint4 vs | Present bits saved | Paired 95% interval | Missing extra cost | Paired 95% interval |
|---|---:|---:|---:|---:|
| Four | +0.000569 | −0.000650 to +0.001803 | −0.000851 | −0.001597 to −0.000152 |
| Initial4 | +0.000235 | −0.000754 to +0.001263 | −0.000748 | −0.001402 to −0.000140 |

All three use the same candidates and winner. That isolates the
refusal decision. This repeats the direction of the missing-source
advantage seen across F383's split variations. Secondary intervals
are unadjusted.

## What did the savings cost?

Pricing k candidates uses k × (95 + 127 + 159) reader positions.
The common reference adds 63 + 95. A final read uses 191 and a
refusal 127. Each final group is padded to a multiple of 32
trials. Here are the totals across 7,680 trials.

| Checks | Before final per query | Opens | Logical positions | Padded positions |
|---|---:|---:|---:|---:|
| Two | 920 | 1,051 | 8,108,224 | 8,112,608 |
| Four | 1,682 | 1,046 | 13,960,064 | 13,964,768 |
| Rare2 | 920 | 856 | 8,095,744 | 8,100,320 |
| Rare4 | 1,682 | 909 | 13,951,296 | 13,956,576 |

Joint4 and Initial4 replayed Four's forced reads and Suffix.
Their logical position counts would be 13,953,792 and 13,959,680.

### Search budget and storage

The tree inspected 1,022 internal nodes and 192 records per
query. With width fixed, the number of scores grows logarithmically
with bank size. This is a static index. Its grouped construction
repeatedly sorts each group at each depth. These counts concern
search after construction. They do not measure the complexity
of attention inside the frozen reader.

Rare visited 80.62 posting entries on average and at most 228
of 240 allowed. It scored 72.73 unique records on average and
at most 210. No query needed additional arbitrary addresses to
fill four places.

The common exact passages need 3,145,728 bytes per bank in UInt16,
or 2,752,512 at 14 bits per ID. The reader has 6,764,544 parameters.

* The tree adds 24,576 record keys and 16,382 node summaries at
  128 FP16 coordinates each, plus 98,304 bytes for addresses.
  That is **10,583,552 index bytes** per bank. The learned model
  has 1,332,770 parameters and 50,000 bytes of additional tables.
* Rare held 163,224 and 162,965 keys and retained 572,065 and
  571,430 addresses respectively. With UInt32 keys, counts,
  offsets and addresses and FP64 weights, the indexes require
  **5,552,744 and 5,545,024 bytes** before lookup overhead. The
  optional per-record cache adds 9,633,840 and 9,632,076 packed
  bytes. The Python containers used here require more.

### Batched seconds

Each main method ran its exact pricing budget and a physical
conditional final read. Totals charge one shared search to each
method and include fetching and packing. Decide includes both
signals and the calibrated decision.

| Method | Query encoding | Search | Price | Reference | Decide | Final | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two | 0.019 | 3.151 | 6.878 | 2.248 | 0.005 | 1.128 | 13.433 |
| Four | 0.019 | 3.151 | 13.498 | 2.227 | 0.009 | 1.128 | 20.034 |
| Rare2 | — | 6.289 | 6.703 | 2.220 | 0.005 | 1.142 | 16.362 |
| Rare4 | — | 6.289 | 13.452 | 2.224 | 0.009 | 1.128 | 23.106 |

Two used 39.14% less time than Four after retrieval and 32.95%
less including search. Timings cover one implementation, batched
CPU work and a shared RTX 4090 under concurrent load. The
confirmation criterion concerned logical reader positions.

Outside those totals, encoding 26,496 stored records took 0.264
seconds. Building both trees took 5.713 seconds and both literal
indexes 5.097. Calibration took 0.034 seconds. Computing the
additional decision inputs and applying the rules took 0.020
seconds for Joint4 and 0.018 for Initial4. Initial4 also needed
0.048 for record encoding and 0.014 for query encoding. Each
forced read control took 1.13–1.14 seconds. Suffix, Located and
Full each took 0.56 for the 3,840 unique queries.

Data preparation took 59.2 seconds, qualification 98.4 and
main scoring 96.0. Peak sampled usage during scoring was 982
MiB on the GPU and 1.46 GiB of host memory.

## What to test next

For a limited reader budget, keep Two as the comparison point.
Test whether adding the learned similarity and its margin to
the **two-check** refusal decision can reduce missing-source harm
without losing present savings. Include untrained keys and hold
the two candidates fixed. The gains from finding a source remain
small relative to supplying it directly. A separate question is
how to preserve the useful matches unique to each search.

## Qualification and reproduction

Use only previously unused open shard 48. Check against
4,867,652 reserved canonical documents, including stories
from the other 49 shards and earlier studies. Of 100,000
source stories, 70,265 had fewer than 194 subwords. Draw
interior windows of 288 and 64 subwords from eligible stories.
After excluding blank-line windows, there were 4,589 candidates
for queries and 29,712 for distractors. Four candidate stories
had full record matches in F257 training and were excluded.
Take the first 4,096 eligible queries and 22,912 distractors
from distinct documents before shuffling.

The independent check recovered the original selected IDs on
all 27,008 stories. No complete record, query, or query plus
continuation matched in 396,669,301 F257 training IDs. This
also checked two unused record offsets per active story.
Shorter shared phrases remain possible.

Reserve 256 queries and 256 distractor stories for the pilot.
Both controls cleared the 0.02-bit minimum improvement over
Suffix. Located saved 0.07881 bits and Full saved 0.12685.
Replay matched archived tree and literal rankings, prices and
reader decisions. Checks covered shuffling, exact self-queries,
displaced addresses, full search, query order, price alignment,
position accounting and first-target causality.

All 54 tests passed. Fresh-panel decisions were written before
scoring future subwords. Direct conditional reads matched
replaying the decisions against forced reads and Suffix.
Repetition reproduced all saved values. A separate CPU audit
verified sources, role assignments, calibrated optima, thresholds,
keys, visited paths, lexical postings, all choices, position counts
and paired comparisons. The closed exam stayed sealed.

From here use the [Makefile](Makefile) with `DATA` pointing to
the archived fundamentals studies through F383, `CACHE` to
F257's pinned cache, the original TinyStories files and the
original RTX 4090 in PCI bus order.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check the [gates](../tasks/00374-subword-confirm.json) against
`$OUT/setup.json` before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. For the archived
[tables](/home/user/data/research/llm-fundamentals/exp_00386/recount.log)
and [paired counts](/home/user/data/research/llm-fundamentals/exp_00386/pairs.log)
export `t` pointing to the directory containing `001_confirm`
and `py` pointing to the study interpreter. Run
`bash "$t/recount.log"` and `bash "$t/pairs.log"`.
