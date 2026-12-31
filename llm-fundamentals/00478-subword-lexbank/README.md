# F478 · A second opinion helps in either order

**Literal passed on new questions. The tree advantage failed.
RareKeys passed as a substitute. Rare alone failed.**
[Plan](../tasks/00466-subword-lexbank.md) · [Checks](../tasks/00466-subword-lexbank.json)
· [Scores](/home/user/data/research/llm-fundamentals/exp_00478/001_lexbank/verified.json)
· [Stories](../dev/lexbank_panel.py) · [Search](../dev/lexbank_index.py)
· [Runner](../dev/subword_lexbank.py) · [Statistics](../dev/lexbank_probe.py)
· [Tests](../dev/test_subword_lexbank.py) · [CPU audit](../dev/audit478.py)

**Keeping the first learned result and choosing the second by
literal overlap improved correct final choices from 819 to 956.**
Reversing the roles did better. Fetch by rare terms, keep the
first result and compare the next 15 by learned key. That found
988 correct passages, saved an additional .00402 bits per future
subword and needed no search tree. It used substantially more
raw text per query.

## New questions and larger banks

[F472](../00472-subword-lexvote/README.md) found that a literal
vote for second place improved prediction but narrowly missed
a safeguard on one reused panel. Here we draw 3,072 new questions,
half from each of two previously open TinyStories shards.
Each story contributes one interior window. Save 128 IDs, skip
96, observe 96 and predict 32. Two banks have 49,152 records
each. A given story appears in one, with the other holding
equally many alternatives. Both have the same 47,616 background
records. Randomize physical addresses and query order separately.

Recent alone cost 2.41133 bits per subword. Supplying the true
record directly saved .10949 [.10356, .11563]. Below, the
reader first prices two finalists using their last 64 IDs and
the 96 observations. It predicts from Recent and from the
winner's entire 128 IDs plus observations. The original
permission rule gives that second forecast initial weight
.75 or .0625, updated after each predicted ID becomes visible.

| Method | Reached | Top 16 | First | Second | Finalists | Correct winner | Saved | Absent saved | High, present / absent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Even | 1,578 | 1,327 | 688 | 204 | 892 | 819 | .022119 | .002631 | 661 / 173 |
| Literal | 1,578 | 1,327 | 688 | 365 | 1,053 | 956 | .025602 | .002928 | 757 / 237 |
| Shift | 1,578 | 1,327 | 688 | 20 | 708 | 678 | .018246 | .002042 | 588 / 183 |
| Blend | 1,578 | 1,327 | 688 | 302 | 990 | 894 | .024040 | .002975 | 707 / 209 |
| Rare | 1,511 | 1,293 | 587 | 187 | 774 | 724 | .023451 | .003158 | 635 / 204 |
| RareKeys | 1,511 | 1,293 | 587 | 465 | 1,052 | 988 | .029623 | .003620 | 814 / 226 |

Each support condition contains 3,072 stories. Reached counts
the true address among scored individual candidates, including
any fallback. Finalists is inclusion in either reader slot.
High counts the larger starting weight, regardless of correctness.
Every high permission with an absent source concerns a different
story. Positive mean savings there do not establish reliability.
Alternative stories can still contain useful predictive context.

## Which decisions transfer?

All tree arms use the same [F460](../00460-subword-pageclose/README.md)
Cap layout. Rank 192 reached records by their folded F370 keys.
Keep the first. Even keeps the second as well. Literal chooses
the highest weighted overlap among slots 2 through 16. Features
are distinct IDs and ordered adjacent pairs with at least one
ASCII letter, weighted by bank rarity. Shift rotates the
literal scores by a nonzero query-dependent amount. Blend uses
the sum of folded and literal ranks.

Rare reads the first 16 postings of each of the rarest 16
matching features and scores the resulting union by the same
literal overlap. RareKeys keeps Rare's first candidate and
chooses the best folded key in slots 2 through 16. Both use
the same reader as the tree arms.

Changes below compare the left method to the right. Figures
in brackets are pooled paired 95% percentile intervals from
5,000 resamples, seed 4780, preserving equal shard weight
and keeping each story's two support conditions together.

| Comparison | Gain on shard 41 | Gain on shard 45 | Pooled gain | Finalists gained / lost | Correct winners gained / lost |
|---|---:|---:|---:|---:|---:|
| Literal vs Even | .002799 | .004165 | .003482 [.001718, .005168] | 235 / 74 | 238 / 101 |
| Literal vs Shift | .006620 | .008091 | .007356 [.005324, .009474] | 365 / 20 | 351 / 73 |
| Blend vs Even | .001674 | .002166 | .001920 [.000763, .003112] | 116 / 18 | 114 / 39 |
| Literal vs Rare | .003896 | .000404 | .002150 [−.000898, .005233] | 620 / 341 | 565 / 333 |
| RareKeys vs Literal | .003765 | .004278 | .004021 [.001130, .006976] | 451 / 452 | 450 / 418 |

* **Direct vote passed.** Literal improved on Even and Shift
  in both shards. Coverage rose 5.24 points [4.17, 6.35].
  Missing-source gain was .002928 [.001981, .003952] and
  the difference from Even was .000297 [−.000508, .001134].
  Both lower endpoints cleared −.001.
* **Tree advantage failed.** Literal lost to RareKeys in
  each shard. Even its gain over Rare alone was uncertain.
  RareKeys and Literal had almost identical finalist counts
  but disagreed about inclusion on 903 questions. This is
  evidence for a different pairing of retrieval and ranking
  rules. The two searches do different amounts of work.
* **RareKeys can substitute here.** It retained 115.71% of
  Literal's savings. The paired difference from 90% of
  Literal was .006581 [.003770, .009467]. Coverage moved
  −.03 points [−1.95, 1.86]. Missing-source gain was
  .003620 [.002560, .004747]. Relative to Literal it moved
  .000692 [−.000507, .001898]. All safeguards passed.
  Rare alone retained 91.60%, below 95%, and lost 9.08
  coverage points [−11.04, −7.10].

For context, F472's Literal retained 114.25% and 121.14%
of the original whole-bank Static reader's gain on two
smaller panels. Static was never scored here. The new
questions and larger banks changed together. These results
cannot isolate the effect of bank size.

## Work and memory

All arms spend 1,302 logical reader positions on observation,
references and forecasts. The tree ranks 1,150 nodes over
14 levels followed by 192 individual keys. Its first 16
advance. The literal vote reads another 15 records, or
1,920 IDs. Rare and RareKeys use 160 posting visits
on average, capped at 256, then score about 144 unique
records. They read about 18,423 stored IDs per query.
Two of 6,144 lookups needed low-address padding to 16
records, nine extra rows in total. RareKeys then scores
15 folded keys. These accesses are additional to pricing.

The two banks each took 13,762,560 split projections,
196,608 record placements and 130,916 summary writes in
the tree builds. At most 12,288 records close together.
Counters received 8,599,582 and 8,600,420 distinct
record-event updates. The inverted writer made those
same updates and kept 1,346,516 and 1,347,280 postings.
Only reached records are scored for literal overlap.
No full per-record clue sets are stored by the live index.

| Structure per bank | Actual array or Python bytes | Packed estimate |
|---|---:|---:|
| Exact records | 12,582,912 | 12,582,912 |
| Folded keys | 12,582,912 | 12,582,912 |
| Tree order, summaries and metadata | 8,601,424 | 8,601,424 |
| Letter flags, rarity counters and table | 19,919,444–19,927,284 | 2,666,608–2,668,808 |
| Additional inverted lists | 45,905,172–45,923,808 | 6,714,364–6,718,520 |

Even uses records, keys and tree. Literal adds the counter.
Rare uses records, counter and lists. RareKeys adds the keys
to Rare. Packed estimates count four-byte event IDs, counts,
slot addresses and offsets, with separate letter flags.
The Python counts include dictionaries, list capacity and
distinct integer objects with shared references charged once.
They exclude transient query scratch and model weights.
Reducing the memory gap by packing would require a separate
implementation and time measurement.

On the repeated run the CPU spent 7.90 seconds per bank
building the tree after key extraction, 4.44 seconds on
the counter alone and 6.12 seconds on the inverted table
including counters. Averaged over 6,144 searches, Even
took .378 ms per query, Literal 1.463, Rare 9.339 and
RareKeys 9.348. These times add the measured stages each
policy requires. The tree uses batched array operations.
Literal intersections are Python set operations. These
are single run measurements on a shared machine. They
exclude key encoding, reader inference, data preparation
and archive writing.

With a fixed closure size and width the tree traversal
uses logarithmically many node comparisons. Rare's list
cap can grow as the ceiling of log₂ N for each of 16 clues.
Here the Python query sorts its candidate union of up to
256 records. That generalizes to O(log N log log N) sorting
work if the cap grows. A bounded top-16 selection could
avoid the extra factor. No unmeasured latency claim follows.

## Qualification and replication

Use the [Makefile](Makefile) with the pinned archives and a fresh
OUT. Run `make test preflight`, inspect the checks, then
`make run verify`. Code `00685c7b` with audit correction
`2cdcea38`. See [local artifacts](/home/user/data/research/llm-fundamentals/exp_00478/001_lexbank/)
and [first attempt](/home/user/data/research/llm-fundamentals/exp_00478/aborted/verify.log).

Only shards 41 and 45 supplied stories. The F376 hash
exclusion pass over every other shard, including the
reserved raw shard, served solely to remove duplicates.
No closed exam was scored or used for selection. All named
prior documents were excluded, including fitting and both
F472 panels. Before sampling we also excluded all 8,704
[F342](../00342-subword-resume/README.md) stories from
questions and the supplied-source pilot. Removing all of
them from distractors would leave too few long stories in
shard 41. The 47,616 shared distractors therefore include
7,477 from F342. The two shards respectively yielded 2,053
and 3,032 potential question windows. The exact F257
training scan eliminated one and three. The windows,
query and bank permutations were drawn independently.
This is open development evidence.

The 128 supplied examples in each pilot saved .10981 and
.13181 bits over Recent, and .23445 and .28178 over a
rotated passage. All exceeded .02. We matched the earlier
Even, Literal and Blend decisions in both F472 reference
banks, full-width search against exhaustive ranking at the
new size, future corruption, strict pairing and synthetic
gate cases. Both banks' shortlists and permissions were
fixed before reading answers for the measured histories.

The first GPU replay matched exactly. The independent CPU
audit then failed in byte counting. The writer created each
list with one address, while the checker appended that
address to an empty list. Python reserves different space
in those two cases. For bank 0 the checker estimated
45,826,536 bytes for the table and lists against 44,536,168
in the writer. Only the audit changed. After requalification
we required a byte match across the original numerical
archives, including both banks, their controls and origins.

```bash
export LC_ALL=C
sha256sum b*.npz paired.npz sources.npz rows.json | sha256sum
# 55f09ee310e3fea29c5af01748b0f3f6753cb4e88f3a99f81d82683367ba2b02
```

The digest excludes elapsed times. GPU execution used the
RTX 4090 in PCI order. Changing GPU, math library or archive
serialization can fail these strict checks. Replay in reverse
query order, a separate CPU reconstruction of the spans,
training filters, keys, layouts, lexical features, prices,
predictive mixtures, work and paired limits, and the project
suite passed.

Next, see whether compact postings can reduce RareKeys'
raw reads while keeping its complementary second choice.
Keep the source-absent challenge. The gain here depends
on teacher-forced targets, with no free generation test.
