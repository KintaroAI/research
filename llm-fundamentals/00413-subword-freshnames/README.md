# F413 · Confirm the longer fallback on different stories

**Passed on a disjoint open panel.** [Plan](../tasks/00401-subword-freshnames.md)
· [Checks](../tasks/00401-subword-freshnames.json)
· [Panel](../dev/freshnames_panel.py) · [Source audit](../dev/freshnames_check.py)
· [Inference](../dev/subword_freshnames.py) · [Policies](../dev/freshnames_probe.py)
· [Tests](../dev/test_subword_freshnames.py) · [Outcome audit](../dev/audit413.py)
· Sources `01592816`, `d549f504`, `278ce232`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00413/001_freshnames/verified.json)

**Tree Soft won 82/192 new pairs. It kept all 59 Recent wins and
all 22 older wins from the original 96-subword fallback, adding
one more distant win.** The net gain over Recent was 11.98
percentage points [7.81, 16.67]. The corresponding gain in
[F407](../00407-subword-fallback/README.md) was 12.24 points on
the original 384 pairs. Rare won 75/192. The difference between
indexes is still uncertain.

## What was held apart

Use [F325](../00325-subword-suffix/README.md)'s eight name pairs
and tokenizer. Change a single earlier spelling. The next mention
must strictly favor each version's own name over the alternative
in both versions. Require identical other IDs under all four
cue and next-name combinations. Keep the 288 prior subwords.
Distance bands count 96–159, 160–223 or 224–287 intervening IDs.

Use previously open TinyStories shards 42–45. Exclude prior name
documents and templates, F325 names, ordinary stories and fillers,
selected F348, F358 and F363 documents and earlier F400/F404 bank
documents. Repeat F325's canonical exclusion scan. Require separate
documents throughout, no repeated F325 name queries and no exact
F257 training matches for the 96-ID query, either version of its
64-ID cue record or any bank filler. The new bank includes 24,000
distinct unrelated records, plus two reserved padding records.
All three records per test story were written at consecutive
times in randomized segments, with storage addresses permuted
independently. All 24,576 writes precede the query.

| Source | Eligible near | Middle | Far | Selected per band | Report per band |
|---|---:|---:|---:|---:|---:|
| 42 | 399 | 38 | 5 | 5 | 0 |
| 43 | 715 | 82 | 17 | 17 | 14 |
| 44 | 780 | 90 | 24 | 24 | 24 |
| 45 | 743 | 98 | 26 | 26 | 26 |

Exactly 72 pairs per band qualified for balanced selection.
The first eight per band were pilots. Supplying the cue address
gave 7, 7 and 5 pilot wins, above the minimum of two in each.
The shared suffix alone gave none. The remaining 192 pairs
had no role in qualification of the reader or in policy tuning.

## Same routes, different fallback

Freeze the [F386](../00386-subword-confirm/README.md) width-64
Tree and literal Rare searches. Price two candidates on the
latest 96 observed subwords. Keep the [F400](../00400-subword-backtrack/README.md)
decision fixed across the two versions using a random spelling
coin. Search has no access to target names, true locations or
boundaries. Read the winner (Anchor), add its two preceding
records (Walk), or prepend two random fillers (Unrelated).
Append the latest 96 subwords to every retrieved view.

**Soft** weights the retrieved prediction by 75% on acceptance
and 6.25% on refusal. The rest comes from the short prediction
using either 96 or 160 recent subwords. Hard uses the retrieved
prediction only on acceptance. Force always uses it. At this
single target there is no posterior update.

| Read | Short | Force | Hard | Soft | Soft near / middle / far | Soft live |
|---|---:|---:|---:|---:|---|---:|
| Recent alone | 160 | 59 | 59 | 59 | 59 / 0 / 0 | 59 |
| Tree Walk | 96 | 35 | 23 | 25 | 3 / 15 / 7 | 28 |
| Tree Walk | 160 | 35 | 78 | **82** | 59 / 15 / 8 | 86 |
| Tree Anchor | 160 | 5 | 59 | 59 | 58 / 0 / 1 | 59 |
| Tree Unrelated | 160 | 5 | 59 | 60 | 59 / 0 / 1 | 61 |
| Rare Walk | 96 | 31 | 23 | 21 | 5 / 6 / 10 | 21 |
| Rare Walk | 160 | 31 | 75 | **75** | 59 / 6 / 10 | 75 |
| Rare Anchor | 160 | 9 | 59 | 61 | 59 / 1 / 1 | 61 |
| Rare Unrelated | 160 | 8 | 58 | 60 | 59 / 1 / 0 | 60 |

Tree accepted 35 passages. In the primary 160-fallback condition,
20/23 older wins came from accepted reads and 55/59 near wins
came from declined reads. Lengthening only the short view added
56 nearby wins and one older win, with no losses. Both indexes
reached the older cue in 40/128 cases by walking back. Tree had
priced the older cue itself in just three cases, Rare in six.
No route required time-zero padding.

| Paired Soft comparison, percentage points | Tree | Rare |
|---|---:|---:|
| Walk 160 minus Recent | +11.98 [7.81, 16.67] | +8.33 [4.69, 11.99] |
| Walk 160 minus Walk 96 | +29.69 [26.56, 32.29] | +28.13 [25.00, 31.25] |
| Walk minus Anchor on 128 older pairs, short 160 | +17.19 [10.94, 24.22] | +10.94 [5.47, 16.41] |
| Walk minus Unrelated on 128 older pairs, short 160 | +17.19 [10.94, 24.22] | +11.72 [6.25, 17.19] |

The primary test required preserving 111/116 of the new Recent
wins (at least 57 of 59), recovering at least half the 22 older
Tree wins and gaining five points net with a positive lower
bound. Tree passed. Rare preserved all 59 and gained 16 older
wins, including seven of the specific 22. That recovery gate
favors overlap with Tree. Directly comparing total wins gives
Tree minus Rare +3.65 points [−1.04, 8.33]. Intervals use
5,000 paired story resamples within bands with the bank fixed.

Live routing rebuilds both indexes with all spellings flipped.
The winning address changed on 67 Tree queries and zero Rare
queries. Other stories' contents can also change at a fixed
address. The fixed comparison isolates the intended edit.

## Cost and limits

Including candidate pricing, Tree Soft Walk costs 1,368 logical
reader positions with the longer fallback and 1,304 with the
shorter one. Tree Hard with the longer fallback averages 1,103.3,
winning 78 pairs including 58 recent and 20 previous older wins.
Recent alone costs 160. These counts omit index work. Exact Full
history won 151 and a supplied cue address won 164, leaving
substantial room to improve the retrieval.

This is a new sample and bank in the same domain with eight
recurring spelling pairs. Lily/Lucy accounts for 82/192 cases
and 177 histories required an unrelated earlier story to fill
the left edge. The fallback's additional 64 subwords overlap
the latest stored record. We query only with the other 96.
Exact overlap lookup could be a strong alternative where that
access is permitted. This test does not establish average
language-model benefit, efficiency or generalization to new domains.

## Reproduce

Use the verified open F325, F348, F358, F363, F376, F386, F400,
F404 and F407 inputs and their upstream archives. Set `DATA`,
`CACHE` and a fresh `OUT`. Run `make test prepare qualify preflight`
in order, then `make run verify` after admission. Independent
checks recovered all selected subwords, confirmed 24,418
disjoint source documents and repeated the training exclusions.
F386 choices and F407's 144 score arrays reproduced. Scoring
took 17.0 seconds on shared GPU 1. Exact replay and an independent
CPU recount of paths, mixtures, costs, intervals and decisions
took 17.3 seconds. No training or closed exam access.
