# F360 · Find a passage after longer interruptions

**Passed at gap 96 and 24,576 records** · [Plan](../tasks/00348-subword-longrecall.md)
· [Panel](../dev/longrecall_panel.py)
· [Index](../dev/rare_index.py)
· [Scoring](../dev/longrecall_probe.py)
· [Study](../dev/subword_longrecall.py)
· [Tests](../dev/test_subword_longrecall.py)
· [CPU recount](../dev/audit360.py)
· Source `475b5443` · `exp/00360`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00360/001_longrecall/verified.json)

**Rare text matches more than doubled source coverage relative
to the tree.** At 24,576 records with 96 subwords missing, the tree
put the right passage in its four finalists 10.87% of the time.
Adding lexical matches raised that to 24.09% and saved
0.00618 bits per future subword over a reader using only its
recent context when the source was available. The registered
comparison passed.

**Rare alone found 25.20% and saved 0.00591 bits.** It took
7.67 seconds for the 3,072 available and missing trials, versus
12.34 for the combination. The difference in prediction quality
between these two methods was unresolved. Use Rare as the next
baseline. Most of the possible benefit of earlier text remains
out of reach.

## Which part of the old story helps?

[F352](../00352-subword-storybank/README.md) found the right
64-subword passage among four finalists in 27.71% of available
cases at 6,144 records. Here we test whether a second index for
rare subwords and pairs improves that shortlist. Both searches
use the same four places, frozen reader and refusal rule.

Take 1,536 fresh TinyStories continuations, each with 96 observed
subwords and 32 future subwords. Shift the stored 64-subword
passage earlier, leaving gaps of 0, 32 and 96 hidden subwords.
The recent context and questions stay fixed, while the content of
the old passage changes along with its distance. A selected passage
goes directly before the observed 96, without a gap marker.
**Suffix** uses the recent 96 alone. **Located** supplies the
correct passage. **Full** supplies all 256 preceding subwords,
including the gap and any earlier text in the window.

Build two banks per condition. Both contain 5,376 or 23,808
shared distractors plus 768 earlier passages from different
halves of the active stories. Every question runs on both banks.
One has its source and one does not. This swaps 768 records,
one eighth of the small bank or one thirty-second of the large
one. The methods get no membership signal, trial order, story
identifier or answer. Both placement and query order are shuffled.
We fixed every decision before scoring the 32 new subwords
with the [F258](../00258-subword-dense/README.md) reader in BF16,
supplying previous true targets. No training.

## Choose four, then decide whether to open one

* **Grouped** follows F352. Store 48-byte signatures derived
  from the [F325](../00325-subword-suffix/README.md) features
  learned by the [F289 Both](../00289-subword-preserve/README.md) writer.
  Average six 16-subword query vectors before taking signs.
  Compare both children of each surviving node in a balanced
  tree, retaining up to 16 branches per level. Rank 48 leaf
  passages by Hamming agreement with the query.
* **Rare** lists addresses for individual subword IDs and
  adjacent pairs containing an ASCII letter. Use the 16 least
  frequent distinct query keys present in the bank. Per key
  take only the first 13 or 15 matching addresses in shuffled
  bank order, the ceiling of log₂(bank size). Rank the union
  by the sum of log₂((N+1)/(df+1)) over **all** distinct shared
  keys using document frequency df across all N records.
* **Mixed** alternates the two ranked lists starting with
  Grouped, skipping repeated addresses until it has four.
  It pays for both searches.

**First** opens the top address. **Price** selects the passage
giving the lowest cost over the 96 observed subwords. **Guard**
opens Price's choice only if it saved more than log₂ N bits
on the last 64 observed subwords versus their observed prefix
alone. Otherwise it falls back to Suffix. The thresholds are
12.585 and 14.585 bits. Selection and refusal reuse the same
evidence, so this rule has no calibration guarantee.

## What qualifies this test?

All 25,856 selected documents came from open shard 46.
Out of 100,000 stories, 29,634 had the 194 IDs required for
distractors and 4,590 had the 290 IDs required for active
stories. We drew one interior window per eligible role and
excluded blank lines, leaving 29,604 and 4,587 prospects.
One active candidate had a 64-ID training match and was excluded
from that role. We took the first eligible stories, prioritizing
the active role, then shuffled. The minimum lengths differ, so
performance might change among uniformly long distractors.

We checked for canonical duplicates against 4,667,665 distinct
[reserved documents](../tasks/00348-subword-longrecall.md).
No exact training match remained for any of 29,440 distinct
64-ID passages or 1,792 full queries. Shorter phrases can recur.

On 256 separate pilot stories Suffix cost 2.38825 bits per new
subword. Full cost 2.26149. Located cost 2.29797, 2.31392 and
2.31340 as the gap increased. Each reference saved more than
the required 0.02 bits. No thresholds changed.

Pilot checks matched 256 archived F352 feature rows and 32
sets of choices and read costs. Self-queries matched exhaustive
ranking at full tree width and known passages in the lexical
index. Rotating the questions moved all 16 first choices.
Changing unrelated trial rows preserved the answers. Perturbing
future inputs preserved the first prediction and changed later
ones. On the pilot, direct reads matched selecting cached costs for
every opening and refusal.

## The hardest condition

With 96 subwords missing and 24,576 records, Suffix cost
**2.44084** bits per new subword. Supplying the right address
cost 2.36202. Supplying all 256 preceding subwords cost 2.31575.
Mixed Guard cost 2.43466 when its source was available. That
recovers **7.84% of Located's gain** or 4.94% of Full's gain.

We bootstrapped the 1,536 active stories together with their paired
present and missing trials, 5,000 draws holding both banks fixed.
The first four rows are the registered comparisons. The last two
show why the study gives little reason to pay for both indexes.

| Gap 96 at 24,576 records | Estimate | Paired 95% interval |
|---|---:|---:|
| Mixed over Grouped top-four coverage, points | +13.22 | +11.39 to +15.17 |
| Present, Mixed Guard bits saved vs Suffix | +0.00618 | +0.00412 to +0.00847 |
| Present, Mixed Guard bits saved vs Grouped Guard | +0.00369 | +0.00201 to +0.00548 |
| Missing, Mixed Guard extra bits vs Suffix | +0.00019 | −0.00055 to +0.00107 |
| Present, Rare Guard bits saved vs Suffix | +0.00591 | +0.00400 to +0.00801 |
| Present, Mixed Guard bits saved vs Rare Guard | +0.00027 | −0.00109 to +0.00163 |

The saving exceeded the required 0.005 bits at the point estimate.
Its lower bound cleared zero, which is the registered uncertainty
test. The upper bound on missing-source harm stayed below 0.005.
These intervals describe one panel of queries with fixed banks.
They do not measure the effect of resampling distractors.

### Where do correct addresses go?

A [descriptive recount](/home/user/data/research/llm-fundamentals/exp_00360/derived-command.log)
after the main comparison found 84 sources on both lists.
Another 83 appeared only in Grouped and 303 only in Rare.
The combined lists contain 470 different correct answers, but
only 370 survive the four-place cutoff. Mixed kept 79 shared hits, 61
unique to Grouped and 230 unique to Rare. With four places, adding
61 hits from Grouped displaced 78 from Rare.

Of these 370 hits, Price picked the right passage 333 times.
Guard retained 143 of these and accepted 22 wrong passages.
Correct openings made prediction cheaper in 98 cases and more
expensive in 45. An address match does not guarantee a useful read.
Without refusal, opening Price's winner on every available trial
would have **cost an extra 0.02591 bits** per new subword.

### Available source

Each row uses 1,536 questions. Top four counts correct sources in
the finalists. First, Price and Guard count correct addresses,
including refusals as misses. Open counts every Guard acceptance.
The last columns are prediction costs in bits per new subword,
lower is better. Mixed always begins with the Grouped first choice.

| Records | Gap | Search | Top four | First | Price | Guard | Open | First bits | Price bits | Guard bits |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,144 | 0 | Grouped | 426 | 239 | 426 | 241 | 260 | 2.49010 | 2.46227 | 2.43144 |
| 6,144 | 0 | Rare | 706 | 473 | 706 | 410 | 441 | 2.45999 | 2.43321 | 2.42352 |
| 6,144 | 0 | Mixed | 756 | 239 | 756 | 433 | 453 | 2.49010 | 2.42903 | 2.42287 |
| 6,144 | 32 | Grouped | 350 | 197 | 328 | 171 | 193 | 2.49411 | 2.46773 | 2.43381 |
| 6,144 | 32 | Rare | 670 | 432 | 625 | 336 | 363 | 2.46676 | 2.43970 | 2.42339 |
| 6,144 | 32 | Mixed | 667 | 197 | 624 | 329 | 358 | 2.49411 | 2.43911 | 2.42462 |
| 6,144 | 96 | Grouped | 290 | 164 | 261 | 111 | 137 | 2.49224 | 2.47431 | 2.43682 |
| 6,144 | 96 | Rare | 556 | 328 | 490 | 240 | 270 | 2.47969 | 2.45082 | 2.43144 |
| 6,144 | 96 | Mixed | 549 | 164 | 488 | 235 | 262 | 2.49224 | 2.45440 | 2.43139 |
| 24,576 | 0 | Grouped | 237 | 113 | 237 | 122 | 134 | 2.49396 | 2.47503 | 2.43686 |
| 24,576 | 0 | Rare | 528 | 334 | 528 | 269 | 290 | 2.47259 | 2.44558 | 2.43025 |
| 24,576 | 0 | Mixed | 530 | 113 | 530 | 274 | 294 | 2.49396 | 2.44556 | 2.42964 |
| 24,576 | 32 | Grouped | 193 | 96 | 180 | 77 | 91 | 2.49990 | 2.47768 | 2.43794 |
| 24,576 | 32 | Rare | 489 | 289 | 459 | 220 | 244 | 2.47487 | 2.45289 | 2.43160 |
| 24,576 | 32 | Mixed | 458 | 96 | 433 | 212 | 231 | 2.49990 | 2.45693 | 2.43170 |
| 24,576 | 96 | Grouped | 167 | 85 | 148 | 47 | 62 | 2.49844 | 2.48033 | 2.43835 |
| 24,576 | 96 | Rare | 387 | 222 | 341 | 154 | 178 | 2.48189 | 2.46753 | 2.43493 |
| 24,576 | 96 | Mixed | 370 | 85 | 333 | 143 | 165 | 2.49844 | 2.46675 | 2.43466 |

Located cost 2.36380, 2.36629 and 2.36202 at gaps 0, 32 and 96.
Its utility hardly changed, while Mixed Guard savings in the
larger bank fell from 0.01120 through 0.00913 to 0.00618 bits.
Price picked the right story every time it was shortlisted with
zero gap. As in [F342](../00342-subword-resume/README.md),
adjacent text can carry strong evidence about an exact join.

### Missing source

With the source absent, every opening inserts a different story.
At gap 96 in the large bank Mixed Guard opened 24 of 1,536
queries and refused the rest. Those openings helped ten questions
and hurt fourteen. Using Price alone would have cost an extra
0.04976 bits per new subword. With equal frequency of available
and missing trials, Mixed Guard saved 0.00299 bits overall.
This average depends on how often a useful passage is stored.

There was measurable harm in smaller banks. At 6,144 records
and gap 96, Mixed Guard added 0.00112 bits per missing-source
target (95% interval 0.00042 to 0.00191). At gap 0 it added
0.00059 (0.00007 to 0.00116). These are descriptive contrasts
across several conditions.

| Records | Gap | Search | Open | First bits | Price bits | Guard bits |
|---:|---:|---|---:|---:|---:|---:|
| 6,144 | 0 | Grouped | 32 | 2.50584 | 2.48858 | 2.44115 |
| 6,144 | 0 | Rare | 43 | 2.50447 | 2.48984 | 2.44110 |
| 6,144 | 0 | Mixed | 39 | 2.50584 | 2.48988 | 2.44142 |
| 6,144 | 32 | Grouped | 28 | 2.50971 | 2.49125 | 2.44137 |
| 6,144 | 32 | Rare | 40 | 2.50540 | 2.49062 | 2.44144 |
| 6,144 | 32 | Mixed | 34 | 2.50971 | 2.49233 | 2.44128 |
| 6,144 | 96 | Grouped | 24 | 2.51054 | 2.49253 | 2.44149 |
| 6,144 | 96 | Rare | 44 | 2.50596 | 2.49216 | 2.44163 |
| 6,144 | 96 | Mixed | 41 | 2.51054 | 2.49327 | 2.44196 |
| 24,576 | 0 | Grouped | 15 | 2.50491 | 2.49119 | 2.44072 |
| 24,576 | 0 | Rare | 34 | 2.49945 | 2.48992 | 2.44119 |
| 24,576 | 0 | Mixed | 30 | 2.50491 | 2.48896 | 2.44096 |
| 24,576 | 32 | Grouped | 17 | 2.50666 | 2.49127 | 2.44100 |
| 24,576 | 32 | Rare | 37 | 2.49832 | 2.48827 | 2.44128 |
| 24,576 | 32 | Mixed | 36 | 2.50666 | 2.49041 | 2.44163 |
| 24,576 | 96 | Grouped | 15 | 2.50432 | 2.49097 | 2.44086 |
| 24,576 | 96 | Rare | 35 | 2.50029 | 2.49112 | 2.44106 |
| 24,576 | 96 | Mixed | 24 | 2.50432 | 2.49060 | 2.44103 |

## What did the searches cost?

Each static bank stores the exact text once. At 14 bits per
subword this takes 688,128 or 2,752,512 bytes. A UInt16 array
takes 786,432 or 3,145,728. The learned tree adds 48-byte
signatures, 4-byte placements and 768-byte FP16 node summaries,
3,463,680 or 13,859,328 bytes. It scores 254 or 318 branch
vectors and 48 leaves. Rare visits at most 208 or 240 addresses.
Its dictionary holds a frequency, weight and list per key, plus
cached per-record sets. Mixed uses both indexes. The counts below
describe logical work. Python dictionary and set overhead and
replay traces add to actual memory.

The build times cover both banks together. Visits count posting
entries per question before removing duplicates. Scored counts
distinct candidates. Fills would complete lists shorter than four
by taking the lowest unused addresses. None were needed.

| Records | Gap | Build tree s | Build Rare s | Visits mean | Visits max | Scored mean | Scored max | Fills |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,144 | 0 | 1.59 | 1.03 | 43.06 | 142 | 37.64 | 130 | 0 |
| 6,144 | 32 | 1.59 | 1.02 | 42.85 | 141 | 37.44 | 128 | 0 |
| 6,144 | 96 | 1.61 | 1.10 | 42.20 | 134 | 36.95 | 126 | 0 |
| 24,576 | 0 | 7.24 | 4.98 | 86.51 | 215 | 77.75 | 197 | 0 |
| 24,576 | 32 | 6.98 | 5.15 | 86.53 | 215 | 77.79 | 196 | 0 |
| 24,576 | 96 | 6.93 | 4.68 | 86.04 | 213 | 77.40 | 195 | 0 |

At gap 96 in the larger condition, the two lexical dictionaries
contained 163,824 and 163,746 keys, 574,421 and 574,106 retained
addresses and 2,378,407 and 2,378,644 cached key occurrences.
To put this in bytes, packing the first bank's keys, counts,
list offsets and addresses as UInt32 with FP64 weights would
take 5,574,168 bytes. The optional per-record cache would take
9,611,936 more as UInt32 values and offsets. This estimate
excludes lookup structures. The implementation uses Python
containers.

At fixed record and query lengths and width, both searches touch
O(log N) entries. Rare sorts the resulting list, which can add
a log log N factor. Neither method searches all records.
Building Grouped repeatedly sorts balanced partitions and can
cost O(N log² N). Rare builds its frequencies in one pass.
This comparison tests static indexes.

The common F258 reader has 6,764,544 parameters. Grouped and
Mixed also need the frozen encoder and projection modules
(6,768,384 and 525,312 parameters), a 786,432-byte random
projection and 8,192 bytes of centering vectors. Rare skips
these learned keys.

For each question, Price runs four candidates through three
reader passes each with input lengths 95, 127 and 159.
Guard adds the recent prefix reference at lengths 63 and 95.
That makes **1,682 input positions** before the final read
of 191 positions for an opening or 127 for a refusal.
First skips the 14 passes.

### Elapsed seconds

| Records | Gap | Search | Query encoder | Tree | Lexical | Price | Reference | Final | Total |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6,144 | 0 | Grouped | 3.97 | 0.64 | — | 4.31 | 0.64 | 0.37 | 9.93 |
| 6,144 | 0 | Rare | — | — | 1.30 | 4.25 | 0.63 | 0.38 | 6.55 |
| 6,144 | 0 | Mixed | 3.97 | 0.64 | 1.34 | 4.26 | 0.64 | 0.38 | 11.23 |
| 6,144 | 32 | Grouped | 3.90 | 0.63 | — | 4.51 | 0.64 | 0.37 | 10.06 |
| 6,144 | 32 | Rare | — | — | 1.37 | 4.29 | 0.63 | 0.37 | 6.67 |
| 6,144 | 32 | Mixed | 3.91 | 0.63 | 1.34 | 4.28 | 0.64 | 0.37 | 11.20 |
| 6,144 | 96 | Grouped | 3.99 | 0.63 | — | 4.28 | 0.63 | 0.37 | 9.90 |
| 6,144 | 96 | Rare | — | — | 1.36 | 4.30 | 0.63 | 0.37 | 6.67 |
| 6,144 | 96 | Mixed | 3.91 | 0.65 | 1.31 | 4.27 | 0.64 | 0.38 | 11.17 |
| 24,576 | 0 | Grouped | 3.99 | 0.77 | — | 4.31 | 0.64 | 0.37 | 10.08 |
| 24,576 | 0 | Rare | — | — | 2.57 | 4.30 | 0.63 | 0.37 | 7.87 |
| 24,576 | 0 | Mixed | 3.99 | 0.77 | 2.42 | 4.30 | 0.63 | 0.37 | 12.50 |
| 24,576 | 32 | Grouped | 3.92 | 0.77 | — | 4.32 | 0.63 | 0.37 | 10.02 |
| 24,576 | 32 | Rare | — | — | 2.54 | 4.29 | 0.63 | 0.37 | 7.84 |
| 24,576 | 32 | Mixed | 3.93 | 0.77 | 2.39 | 4.29 | 0.63 | 0.38 | 12.41 |
| 24,576 | 96 | Grouped | 3.98 | 0.78 | — | 4.27 | 0.63 | 0.38 | 10.03 |
| 24,576 | 96 | Rare | — | — | 2.39 | 4.27 | 0.63 | 0.37 | 7.67 |
| 24,576 | 96 | Mixed | 3.92 | 0.77 | 2.37 | 4.26 | 0.63 | 0.37 | 12.34 |

Totals sum the measured stages of the guarded policy on **3,072
trials** per row. They include both support conditions, retrieving
and packing the selected text, and a final forward pass only along
the chosen path. Mixed reruns both searches. The timing excludes
building the static indexes and diagnostic First and Price reads.
A reader batch contains 32 sequences with the last conditional
batches padded to 32. Times include CPU and synchronized GPU work
on a shared RTX 4090. These are single observations under concurrent
load, with no latency or speedup guarantee.

Reference is the cost of the recent prefix used by Guard.
The refusal calculation itself took less than 0.003 seconds
per row of this table. Other work including merging, fetching,
guarding and packing took under 0.019 seconds together. The total
includes it. Direct controls, run once on the 1,536 distinct
queries, took 0.178 seconds for Suffix, 0.269 for Full and
0.212–0.215 for Located. Full was much cheaper here. It has
the uninterrupted context already, unlike the searches.

Preparing and checking the candidate panel took 55.2 seconds,
then preflight took 84.2. Encoding all 23,808 distractors took
10.36 seconds, shared across gaps and sizes. Encoding 1,536
active records took 0.64–0.65 seconds per gap. Main scoring
including all alternatives took 257.2 seconds and peaked at
948 MiB of sampled GPU memory for this process.

## Next test

Keep Rare and compare a single causal pass over each observed
sequence with the three passes used by Price. Check ranking
and refusal agreement first. Then measure whether pricing two
candidates keeps the gains of four. Evaluate both missing and
available sources. Reducing the cost of deciding whether to
read could matter more than speeding up the tree.

## Reproduce

Eighteen tests passed. GPU replay reproduced the decisions,
prediction costs and summaries exactly. A separate CPU audit
checked the source rows, tree sums and paths, capped posting
lists, per-query selections, refusal counts and paired intervals.
The closed exam stayed sealed.

Use a fresh output directory and the [Makefile](Makefile).
Point `DATA` at the archived fundamentals studies through F352
and `CACHE` at the [F257 cache](../00257-subword-corpus/README.md).
The pinned TinyStories shards must be in their original
[location](../dev/story_corpus.py).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check the [gates](../tasks/00348-subword-longrecall.json) in
`$OUT/setup.json`. Proceed only if all pass.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The verification target also runs `make audit` on CPU.
The archived `timings.json` records the main run only.
To recompute the extra descriptive counts after verification,
set `t` to the archived `exp_00360` directory and `py` to the
Python executable, then run `bash "$t/derived-command.log"`.
