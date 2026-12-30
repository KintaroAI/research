# F376 · Does looking down more branches improve prediction?

**Inconclusive** · [Plan](../tasks/00364-subword-width.md)
· [Panel](../dev/width_panel.py)
· [Scoring](../dev/width_probe.py)
· [Study](../dev/subword_width.py)
· [Tests](../dev/test_subword_width.py)
· [CPU check](../dev/audit376.py)
· Source `50f6a146` · `exp/00376`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00376/001_width/verified.json)

**Widening the search helped prediction. The advantage over
literal retrieval remains uncertain.** Width 64 found the right
passage **1,494 times in 3,840 questions**, up from 1,103 at
width 16. It saved another 0.00110 bits per new subword over
the narrower tree (paired 95% interval 0.00023 to 0.00200).

Against the literal lookup, Rare, width 64 gained 10.03 percentage
points of coverage. Its prediction gain was only 0.00088 bits
(−0.00053 to +0.00235). This missed the registered lower bound.
The reader rejected **803 correct choices** after seeing the
surrounding text. Reopening those passages would have helped
on 542 of them. A better way to decide when to read
is worth testing.

## A fresh test with the same keys

In [F370](../00370-subword-offset/README.md) a search model
learned to recognize two passages from the same story with
96 missing subwords between them. It saw 32,768 training stories.
The control trained with random wrong passages beat the one
trained on misleading literal matches. Its width-16 tree found
more sources than a simple literal lookup. Its prediction
advantage over that lookup was uncertain.

Freeze this Random control at step 4,096. Store an earlier
passage of 64 subwords. After an unseen gap of 96, the reader
sees 96 more and must predict the next 32. Search methods see
only the stored records and the 96 observed subwords. They get
no trial labels, identity, future text or signal of whether the
source is present.

* **Rare** uses [F360](../00360-subword-longrecall/README.md)'s
  literal index. Look up the 16 rarest matching subwords and
  ordered adjacent pairs containing an ASCII letter. Visit at
  most 15 addresses per match. Score the union by inverse
  document frequency of all distinct shared keys.
* **Width 16, 64 and 128** use the same [frozen model](../dev/offset_model.py),
  learned on individual subwords and adjacent pairs. Encode
  each query and passage into a normalized 128-coordinate key,
  stored in FP16. Use the same balanced tree for every width.
  Rank both children of each surviving branch by the query's dot
  product with a normalized sum in FP16. Keep at most the given
  width after each of 13 levels. Score three records per
  surviving branch by cosine.
* **Scan** compares every stored key by cosine. It bypasses the
  tree and uses the same four final places.

Every method returns four passages. **First** opens the one at
rank one. **Price** uses [F258](../00258-subword-dense/README.md)
to choose the record that makes the observed 96 cheapest to
predict. **Guard** accepts that winner only if it saves strictly
more than log₂(24,576), or 14.585 bits, on the last 64 observed
subwords relative to their recent prefix alone. The check reuses
evidence from ranking. Otherwise keep **Suffix**, the 96 observed
subwords. An accepted passage sits directly before the suffix with
no marker. Fix choices before predicting 32 new subwords with
the earlier true targets available.

## How much does search help prediction?

The primary comparison was **width 64 against Rare**. Lower cost
is better. With only the recent 96 subwords, Suffix cost 2.44336
bits per new subword. Located cost 2.36361 using the correct
older passage. Full cost 2.31471 with all 256 preceding subwords.
Width 64 recovered **8.8%** of the potential improvement from
supplying the correct passage. A full scan recovered 10.0%.

Only one criterion remained unresolved. The lower bound for
Guard savings over Rare had to be positive. The other three
passed. Top-four gain had a positive lower bound. Present savings
over Suffix exceeded 0.005 bits with a positive lower bound.
Missing-source excess stayed below 0.005 including the upper bound.

| Width 64 | Estimate | Paired 95% interval |
|---|---:|---:|
| Present top-four gain vs Rare, points | +10.03 | +8.23 to +11.85 |
| Present Guard bits saved vs Rare Guard | +0.00088 | −0.00053 to +0.00235 |
| Present Guard bits saved vs Suffix | +0.00700 | +0.00560 to +0.00851 |
| Missing Guard extra bits vs Suffix | +0.00015 | −0.00046 to +0.00070 |

The secondary comparisons show what changing only the number
of branches did. Width 64 improved both coverage and guarded
prediction over width 16. Scanning every record also improved
both over width 64. Width 16's earlier coverage advantage over
Rare did not repeat on this panel.

| Comparison | Top-four gain, points | Paired 95% interval | Present Guard bits saved | Paired 95% interval |
|---|---:|---:|---:|---:|
| Width 64 vs 16 | +10.18 | +9.09 to +11.25 | +0.00110 | +0.00023 to +0.00200 |
| Scan vs 64 | +6.15 | +5.13 to +7.19 | +0.00102 | +0.00025 to +0.00181 |
| Width 16 vs Rare | −0.16 | −1.98 to +1.69 | −0.00022 | −0.00175 to +0.00127 |
| Width 128 vs Rare | +12.97 | +11.15 to +14.77 | +0.00113 | −0.00030 to +0.00257 |
| Scan vs Rare | +16.17 | +14.37 to +17.94 | +0.00189 | +0.00050 to +0.00328 |

Intervals use 5,000 paired bootstrap resamples of the same
3,840 stories with seed 3766, keeping both banks fixed. These
secondary comparisons are unadjusted. The open stories are
independent of F370. This remains one bank pair, one training
seed and one synthetic story distribution.

### Source available

Counts cover all 3,840 queries. Top four counts shortlists
containing the true earlier passage. First, Price and Guard
count correct choices. Guard misses include refusals. Open
counts every accepted passage.

| Method | Top four | First | Price | Guard | Open | First bits | Price bits | Guard bits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rare | 1,109 | 689 | 1,016 | 417 | 479 | 2.48325 | 2.46389 | 2.43724 |
| Width 16 | 1,103 | 813 | 955 | 339 | 393 | 2.47322 | 2.46115 | 2.43746 |
| Width 64 | 1,494 | 1,009 | 1,264 | 461 | 516 | 2.46729 | 2.45265 | 2.43636 |
| Width 128 | 1,607 | 1,063 | 1,371 | 486 | 547 | 2.46642 | 2.44916 | 2.43611 |
| Scan | 1,730 | 1,128 | 1,479 | 532 | 586 | 2.46372 | 2.44401 | 2.43535 |

### Source missing

Each question also ran on the opposite bank. All openings
accessed a different story. Requiring a read would have cost
an extra 0.04234 to 0.04917 bits for Price. Guard limited the
extra cost to 0.00015 to 0.00043.

| Method | Open | First bits | Price bits | Guard bits |
|---|---:|---:|---:|---:|
| Rare | 77 | 2.50596 | 2.49253 | 2.44379 |
| Width 16 | 68 | 2.49931 | 2.48874 | 2.44353 |
| Width 64 | 82 | 2.49873 | 2.48761 | 2.44351 |
| Width 128 | 89 | 2.49876 | 2.48788 | 2.44357 |
| Scan | 97 | 2.49711 | 2.48570 | 2.44378 |

## Where the extra matches went

Of 1,730 hits in the scan, 323 never reached the leaves at
width 64. Narrowing the tree can also create new hits because
other records with higher cosine scores drop out. Reached
counts **all** questions where the correct record made it to
the leaves before choosing the four finalists.

| Width | Reached | Scan hits kept | Scan hits lost | New hits | Final top four |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,334 | 1,005 | 725 | 98 | 1,103 |
| 64 | 2,127 | 1,407 | 323 | 87 | 1,494 |
| 128 | 2,535 | 1,554 | 176 | 53 | 1,607 |

From width 16 to 64 the wider tree gained 449 hits and lost
58. Most of the prediction improvement came from the new hits.
The narrower search recovered a different subset of answers.
The search can lose earlier matches even as more branches
survive.

Relative to Rare, the tree gained many more hits. Yet the 465
hits it lost cost nearly as much as its 850 new hits saved.
Only 198 of those 850 new hits became correct openings. Rare had
opened 151 correct records on the 465 hits that width 64 lost.

Each group below partitions the 3,840 present questions by which
shortlists contain the right passage. Correct reads count Guard
openings of that passage. Savings are the group's contribution
to width 64's advantage over the comparison, averaged over **all**
3,840 questions. Even if both miss, using different wrong
passages or refusing them can change the result.

| Comparison | Lists containing source | Questions | Correct at 64 | Correct in comparison | Bits saved |
|---|---|---:|---:|---:|---:|
| Width 16 | Only 64 | 449 | 136 | 0 | +0.001564 |
| Width 16 | Only comparison | 58 | 0 | 10 | −0.000255 |
| Width 16 | Both | 1,045 | 325 | 329 | −0.000021 |
| Width 16 | Neither | 2,288 | 0 | 0 | −0.000187 |
| Rare | Only 64 | 850 | 198 | 0 | +0.003210 |
| Rare | Only comparison | 465 | 0 | 151 | −0.002707 |
| Rare | Both | 644 | 263 | 266 | +0.000140 |
| Rare | Neither | 1,881 | 0 | 0 | +0.000235 |

### What if the reader had accepted the refused passages?

This descriptive check uses the already measured forced Price
reads. Only the evaluator sees the source identity. Width 64
picked the correct record 1,264 times but refused 803 of them.
For those 803, reading the record saved 0.06660 bits on average.
The same refusal rule also avoided 2,521 wrong records that cost
0.04603 extra bits on average.

| Width 64 Price winner | Count | Read helps | Read hurts | Mean bits saved vs Suffix if read |
|---|---:|---:|---:|---:|
| Correct, accepted | 461 | 330 | 131 | +0.05887 |
| Correct, refused | 803 | 542 | 261 | +0.06660 |
| Wrong, accepted | 55 | 24 | 31 | −0.00491 |
| Wrong, refused | 2,521 | 865 | 1,656 | −0.04603 |

An evaluator opening every correct Price choice and declining
every wrong one would save 0.02099 bits on average. That rule
depends on privileged information. Accepting **all** Price
choices would instead cost 0.00929 extra bits. A useful test is
whether the margin between candidates predicts which refusals
are worth reversing.

## Independent data and qualification

Use only open TinyStories shard 47 for new cases. F360 had
stopped after shard 46. Exclude all 4,767,656 reserved canonical
documents. Of 100,000 stories, 70,304 were too short for either
role. Draw uniform interior windows with at least one subword
on each side. After removing blank lines there were 4,623 active
candidates of length 288 and 29,676 potential distractors of
length 64. One active candidate and two distractor cuts matched
F257 training data. Reject these before assigning roles. Use
F360's uniqueness and training exclusions at all three record
offsets, testing only the oldest offset here.

Take the first 4,096 qualifying active stories and 22,912 other
distractors. Shuffle each collection. Reserve 256 of each for
the pilot. In the report, split 3,840 active passages into two
groups of 1,920. Each bank holds one group and the same 22,656
distractors. Search both for each question in independently
shuffled order. Thus each question gets a trial with its source
and another without. Removing support swaps a whole group.

The two pilot banks each held 128 active records and 256 shared
distractors. For 256 questions Suffix cost 2.34835 bits per new
subword. **Full**, with all 256 preceding subwords, cost 2.21920.
**Located**, with the correct older passage and the 96 observed
IDs, cost 2.26363. Both beat Suffix by more than the required
0.02 bits.

The original F370 keys and 32 rankings, pricing decisions and
continuation costs reproduced exactly. Full-width pilot results
matched a scan. Known record queries recovered the same addresses,
and rotating those queries moved the matches. Reordering queries
or replacing unrelated neighbors left individual results unchanged.
Perturbing future inputs preserved the first prediction. Direct
conditional reads matched the corresponding Price or Suffix costs.

## What did the extra search cost?

Observed vector counts per query match the budgets. At fixed
width and passage length this search uses O(log N) comparisons.
Tree construction repeatedly sorts partitions and may cost
O(N log² N). The storage is static. No incremental write or
balance test was performed.

| Method | Internal vectors | Record vectors | Total | Share of full scan |
|---|---:|---:|---:|---:|
| Width 16 | 318 | 48 | 366 | 1.49% |
| Width 64 | 1,022 | 192 | 1,214 | 4.94% |
| Width 128 | 1,790 | 384 | 2,174 | 8.85% |
| Scan | 0 | 24,576 | 24,576 | 100% |

Rare visited an average of 80.35 posting entries per query and
at most 214 of the allowed 240. It scored 72.46 distinct records
on average and at most 203. No short lists required filling.
Literal scoring uses a different computation than vector scoring.

### Storage

Each bank's exact 64-subword passages require 3,145,728 UInt16
bytes or 2,752,512 bytes at 14 bits per ID. Scan adds 6,291,456
bytes for 24,576 FP16 keys. Each tree width uses those same keys
plus 16,382 node summaries at 256 bytes each and 98,304 bytes for
addresses. That gives **10,583,552 bytes** per index. The search
model has 1,332,770 parameters plus 50,000 bytes for rarity and
character flags. The shared reader has 6,764,544 parameters.

Rare's two indexes contain 162,552 and 162,717 distinct keys
with 570,199 and 570,173 retained addresses. With UInt32 keys,
offsets, counts and addresses plus FP64 weights, these require
5,531,840 and 5,535,036 bytes before lookup overhead. The optional
per-record cache adds 9,632,420 and 9,630,300 packed bytes.
Python containers cost more.

### Elapsed seconds and reader positions

Each row covers 7,680 trials including the missing cases. The
totals include selecting four candidates, checking them
and physically running the chosen conditional read. Fetch and
packing together took less than 0.004 seconds per row. Times
include CPU work and the shared RTX 4090. These are batched
measurements with concurrent workloads.

| Method | Query encoding | Search | Price | Reference | Guard | Final | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rare | — | 5.577 | 13.376 | 2.233 | 0.007 | 1.120 | 22.315 |
| Width 16 | 0.019 | 0.845 | 13.653 | 2.221 | 0.008 | 1.120 | 17.869 |
| Width 64 | 0.016 | 3.058 | 13.428 | 2.234 | 0.007 | 1.136 | 19.883 |
| Width 128 | 0.015 | 6.198 | 13.410 | 2.223 | 0.008 | 1.150 | 23.007 |
| Scan | 0.017 | 18.196 | 13.364 | 2.227 | 0.009 | 1.150 | 34.966 |

At width 64 the reader spent 13.43 seconds pricing four
candidates, over four times the search time. Width 64 used
4.94% as many vector comparisons as the scan but took 56.9%
of the full guarded path's elapsed time.

Price processes four candidates at lengths 95, 127 and 159 each.
Guard needs a prefix reference at 63 and 95. Together they
use **1,682 reader positions per query** before the final 191
for a read or 127 for a refusal. The physical count includes
padding each final group up to a multiple of 32 trials.

| Method | Opens | Logical positions | Physical positions |
|---|---:|---:|---:|
| Rare | 556 | 13,928,704 | 13,934,048 |
| Width 16 | 461 | 13,922,624 | 13,927,904 |
| Width 64 | 598 | 13,931,392 | 13,936,096 |
| Width 128 | 636 | 13,933,824 | 13,938,144 |
| Scan | 683 | 13,936,832 | 13,942,240 |

Outside the totals, encoding 26,496 stored records took 0.282
seconds. Building both trees took 5.604 and both lexical indexes
4.840. Each extra First or Price read control took 1.11–1.15
seconds. Data preparation took 54.6 seconds, qualification 93.1
and main scoring 153.5. Peak sampled usage during scoring was
982 MiB of GPU memory and 1.97 GiB of host memory.

## Next test

Keep width 64 and Price fixed. Use a separate set of stories
to test a decision based on the winning passage's cosine score,
its margin over alternatives and how cheaply the reader predicts
the observed text. Compare with a relaxed threshold alone and
the original Guard. Keep trials with the source absent. The
aim is to recover more useful matches without accepting too
many unrelated records.

## Reproduce

All 34 tests passed. Replay reproduced model outputs. A separate
CPU calculation checked the stories and exact training exclusions,
reconstructed the keys, visited branches and lexical rankings,
recounted every opening and prediction cost and recomputed the
paired comparisons. The archive includes shell scripts for
[tabulation](/home/user/data/research/llm-fundamentals/exp_00376/recount.log)
and the [forced read diagnostic](/home/user/data/research/llm-fundamentals/exp_00376/marginal-command.log).

Use the [Makefile](Makefile) here with `DATA` pointing to the
archived fundamentals studies through F370, `CACHE` to F257's
pinned cache, the pinned open TinyStories source in place and
the original 4090 in PCI bus order.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check the [gates](../tasks/00364-subword-width.json) in
`$OUT/setup.json` before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. For the archived summaries
export `t` pointing to the directory containing `001_width` and
`py` pointing to the study interpreter. Run `bash "$t/recount.log"`
and `bash "$t/marginal-command.log"`.
