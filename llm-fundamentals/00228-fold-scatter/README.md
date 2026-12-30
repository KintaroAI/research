# F228 · Can compressed history find a name at an unpredictable page?

**Negative for far recall** · [Design](../tasks/00216-fold-scatter.md)
· [Code](../dev/fold_scatter.py) · [Tests](../dev/test_fold_scatter.py)
· [Independent audit](../dev/audit228.py) · Source `5a59a592` · `exp/00228`
· [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00228/001_scatter/verified.json)

**Fold128 matched or nearly matched Dense at medium gaps.
Across 128 far stories it won 59 and 68 pairs, against 109
and 114 for Dense.** Front64 fell further to 37 and 39.
Neither reached 80% of Dense's far win count on either start.
A useful follow-up is to reopen promising pages on these same
rows and measure how many lost wins return.

## Fresh stories, variable offsets

Freeze both [F157](../00157-story-normalized-long/README.md)
Dense readers and repeat the [F223](../00223-fold-front/README.md)
attention substitutions at 8,192 bytes. Retain the current causal
128-byte block and one full previous block in the first three
layers, four in the last. Both compressed readers summarize older
keys and values in age bands, weighting each mean by the number
of bytes it represents. Fold128 keeps 128 means per band. Front64
averages 64 means per band and favors the nearest band. The
attention layers receive no extra information about the name
positions, identities or gap.

The [F158](../00158-normalized-name/README.md) source shard had
at most 39 unused eligible far stories. Before implementation or
scoring we registered the next open shard after training,
`data24.json`. It supplied all 256 report stories and 8 separate
pilots. Exclude canonical documents from every shard opened by
[F146](../00146-story-depth/README.md), including unused tails,
and remove F158 report and pilot stories and masked templates.
The exclusion list covers 2,368,318 unique documents. Similar
writing can remain. Keep the first qualifying examples in file
order. These are open development cases.

Place the first name uniformly within each page, four stories per
page per gap. Pages 16–47 give first positions 2,055–6,140 in
this sample. The second mention begins at 2,389–7,122. Medium
gaps are 256–495 bytes with a median of 307. Far gaps are
640–1,749 bytes with a median of 781.5. Prefixes use F146 report
rows 768–1,023 reshaped into 8,192-byte rows. Every prefix ends
with two newlines before the tested story. Each story receives
the same prefix for all four variants. Leave earlier competing
names in place.

## What the reader preferred

For each first spelling compare both possible second spellings.
Sum the per-byte log probabilities of each entire candidate,
including its earlier letters in context. A win requires both
strict preferences to follow the supplied name. This tests a
choice between two names and leaves free generation untested.
Reversed means both choices favored the opposite name.
Other cases include choosing the same spelling twice. Change
is the median half shift in log odds in bits. Matching and
swapped columns give the mean cost of each entire candidate
in bits. Lower matching cost is better.

| Start | Gap | Reader | Wins /128 | Reversed | Change | Matching bits | Swapped bits |
|---|---|---|---:|---:|---:|---:|---:|
| 1461 | medium | Dense | 122 | 0 | 11.30 | 2.85 | 13.77 |
| 1461 | medium | Fold128 | 122 | 0 | 11.40 | 2.93 | 14.18 |
| 1461 | medium | Front64 | 122 | 0 | 11.50 | 2.97 | 14.40 |
| 1461 | far | Dense | 109 | 0 | 7.45 | 4.67 | 12.51 |
| 1461 | far | Fold128 | 59 | 0 | 4.08 | 7.13 | 11.67 |
| 1461 | far | Front64 | 37 | 0 | 1.26 | 8.83 | 11.47 |
| 1462 | medium | Dense | 124 | 0 | 10.97 | 2.58 | 13.76 |
| 1462 | medium | Fold128 | 122 | 0 | 11.50 | 2.93 | 14.53 |
| 1462 | medium | Front64 | 122 | 0 | 11.81 | 2.98 | 14.75 |
| 1462 | far | Dense | 114 | 0 | 8.78 | 4.11 | 12.58 |
| 1462 | far | Fold128 | 68 | 0 | 4.18 | 7.05 | 11.87 |
| 1462 | far | Front64 | 39 | 0 | 1.37 | 8.86 | 11.70 |

Following [F217](../00217-prompt-shift/README.md), require
at least 80% of Dense's win **count** and positive median
influence in every gap and start. Shared counts show how
many Dense wins a reader kept. Gained and lost refer to
individual stories against Dense. The 95% percentile intervals
use 5,000 paired whole-story draws within page. Win differences
are in percentage points. Positive cost differences mean a more
expensive matching answer.

| Start | Gap | Reader | Shared | Gained | Lost | Win change in pp [95%] | Matching bits change [95%] |
|---|---|---|---:|---:|---:|---:|---:|
| 1461 | medium | Fold128 | 121 | 1 | 1 | +0.00 [-1.56, +1.56] | +0.08 [-0.01, +0.17] |
| 1461 | medium | Front64 | 121 | 1 | 1 | +0.00 [-1.56, +1.56] | +0.11 [+0.01, +0.22] |
| 1461 | far | Fold128 | 59 | 0 | 50 | -39.06 [-46.88, -31.25] | +2.46 [+2.14, +2.79] |
| 1461 | far | Front64 | 36 | 1 | 73 | -56.25 [-64.06, -48.44] | +4.16 [+3.68, +4.66] |
| 1462 | medium | Fold128 | 120 | 2 | 4 | -1.56 [-4.69, +1.56] | +0.36 [+0.24, +0.48] |
| 1462 | medium | Front64 | 120 | 2 | 4 | -1.56 [-4.69, +1.56] | +0.40 [+0.26, +0.56] |
| 1462 | far | Fold128 | 68 | 0 | 46 | -35.94 [-42.97, -28.12] | +2.94 [+2.60, +3.29] |
| 1462 | far | Front64 | 39 | 0 | 75 | -58.59 [-66.41, -50.78] | +4.75 [+4.25, +5.27] |

Fold128 lost 50 and 46 of Dense's far wins and gained none.
It still responded to the first spelling with median effects
above four bits. On many stories this shift was too small to
overcome a preference for one spelling. Even at medium gaps,
near-identical counts can hide a difference in cost. On 1462
Fold128 spent 0.36 extra bits per matching candidate.

## Location and distractors

Each eight-page group has 32 stories. Clear means that neither
candidate appeared as a whole word in the prefix, ignoring
case. Prior means at least one appeared. These subgroups can
also differ in name, gap and content.

| Start | Gap | Reader | 16–23 | 24–31 | 32–39 | 40–47 | Clear | Prior |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1461 | medium | Dense | 32 | 30 | 29 | 31 | 47/47 | 75/81 |
| 1461 | medium | Fold128 | 32 | 31 | 28 | 31 | 47/47 | 75/81 |
| 1461 | medium | Front64 | 32 | 31 | 28 | 31 | 47/47 | 75/81 |
| 1461 | far | Dense | 27 | 26 | 29 | 27 | 60/69 | 49/59 |
| 1461 | far | Fold128 | 15 | 14 | 17 | 13 | 32/69 | 27/59 |
| 1461 | far | Front64 | 10 | 11 | 9 | 7 | 19/69 | 18/59 |
| 1462 | medium | Dense | 32 | 30 | 30 | 32 | 47/47 | 77/81 |
| 1462 | medium | Fold128 | 32 | 30 | 29 | 31 | 46/47 | 76/81 |
| 1462 | medium | Front64 | 32 | 30 | 29 | 31 | 46/47 | 76/81 |
| 1462 | far | Dense | 29 | 28 | 29 | 28 | 64/69 | 50/59 |
| 1462 | far | Fold128 | 19 | 16 | 17 | 16 | 39/69 | 29/59 |
| 1462 | far | Front64 | 14 | 6 | 10 | 9 | 21/69 | 18/59 |

Every far location group lost wins against Dense. Removing
stories with either name in the prefix leaves Fold128 at
32 and 39 of 69, against 60 and 64 for Dense.

A descriptive check of the layout helps explain why the
medium test alone gives weak evidence for remote access.
At the query before the second mention, all 128 medium names
fit in the last layer's four full previous blocks. None of
the far names do. Both readers give the next block one entry
per byte at these positions. Including it covers 28 far names.
This counts complete first spellings beginning at or after
`128 × (floor((target − 1) / 128) − blocks)`. Earlier layers
also change, so this check cannot identify which layer loses
the information.

In F223 Fold128 trailed Dense by just three far pairs on
each start. Dense itself won only 33 and 41 there. Here
the stories and the prefix positions both change. The two
probes establish sensitivity to the setup. Isolating position
requires moving the same stories.

## Setup and independent checks

All 1,056 prompt variants matched the independently rebuilt
bytes. Both gaps had exactly four report stories per page.
The oracle, reversed and biased controls gave 256 wins, 256
reversals and zero wins, respectively. Layout checks recovered
the group sizes and weights at both widths. Across the six
pilot comparisons, editing the answer and later bytes changed
earlier logits by zero and visible logits by at least 13.569
in maximum absolute difference for every pilot. Independent
FP64 reductions agreed within 1e−13 bits. Dense's weakest
cell had 109/128 wins, its weakest location group 26/32 and
its smallest median influence 7.446 bits. The admission floors
were 80, 16 and positive influence.

All 6,144 replayed candidate scores agreed with independent
CPU FP64 reduction within 1e−6 bits. The CPU audit reproduced
the outcomes, groups, paired intervals and decision. Three
focused tests passed. No training. Closed exam sealed.

### Scoring cost

Synchronized wall time and peak allocated MiB on one RTX 3090
in FP32. Each row per start includes 1,024 padded sequences in
batches of eight, transfers, full logits and scoring after a
warm-up. Dense ran during setup. The measured time comes from
a single pass in fixed order. Allocations can include previously
cached layouts. Use [F223](../00223-fold-front/README.md) for
counterbalanced prompt timing. This test gives no training or
incremental decoding speed estimate.

| Reader | 1461 seconds | 1462 seconds | 1461 MiB | 1462 MiB |
|---|---:|---:|---:|---:|
| Dense | 20.90 | 21.04 | 949.0 | 949.0 |
| Fold128 | 13.54 | 13.60 | 2772.3 | 2783.3 |
| Front64 | 10.21 | 10.25 | 2040.3 | 2052.3 |

## Reproduction

Use the archived F157, F158 and F223 outputs, the TinyStories
JSON shards and the same environment. Run from this directory
with an empty output folder on the RTX 3090.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
../dev/venv/bin/python -B ../dev/story_corpus.py "$CACHE"
make test preflight
```

Check the registered thresholds in `$OUT/setup.json` before
continuing. A failed setup leaves the comparison inconclusive.

```sh
make run verify
```

For a new reader, `fold_scatter.fixtures(out, cache)` rebuilds
the same 256 open rows and their four variants from the saved
setup, report stream and data24. It checks the packed bytes
against the recorded hash. Install the chosen attention, then
use `score(model, rows, ids)`, `record(rows, scores)` and
`compare(rows, scores, reference)` from that module. Use the
same start's Dense scores in `verified.json` as the reference.
