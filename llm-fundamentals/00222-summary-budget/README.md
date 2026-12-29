# F222 · Several disjoint reads from the same memory

**Success on the primary test** · [Plan](../tasks/00210-summary-budget.md)
· [Code](../dev/summary_budget.py) · [Tests](../dev/test_summary_budget.py)
· [Independent audit](../dev/audit222.py) · Source `7ac3a541` · `exp/00222`
· [Measurements and costs](/home/user/data/research/llm-fundamentals/exp_00222/001_budget/verified.json)

**Reading four separate spans of four positions recovered
67 of 128 old names.** A single 16-position span recovered 29,
addresses borrowed from a different story 26, and the first 16
positions 23. Spreading the same number of raw positions across
several candidates helped. Search still requires all original
states and extra computation.

## A supplied question and a hidden address

Keep the same frozen Dense reader, start 1461, and 128 medium
stories as [F218](../00218-summary-detail/README.md).
Use the [F198](../00198-summary-recursive/README.md) Ordered
codec to represent each old 64-position block as eight child
messages and one root. Cross both old names with both recent
histories so that a correct answer must follow the old version
even if the recent representation suggests a different name.
The request gives the question time. Cut off the future before
choosing any positions. Keep each choice for every letter and
both candidate spellings.

* **ChildRise** uses the decoded children to find old positions
  where attention rose above its average over the preceding
  16 queries. Sum positive increases across eight heads. Repeatedly
  pick the highest-scoring four consecutive positions still free,
  breaking ties by earliest start. Keep the same scores between picks.
* **Transfer** copies those addresses from a different story
  of the same old length. **Early** opens the first positions
  in order. **Window16** opens the best single contiguous span
  of length 16 by the same score.

All policies decode the root, then replace the selected positions
with the receiving prompt's original layer-two states. Rerun both
upper layers. The same reader got zero strict wins with only
roots, 94 with untouched old states and 92 when given the correct
four-position address. These are crossed controls, a stricter
test than simply following a changed name in a single story.

## What survived

Require both old versions to prefer the correct complete name
under matching and swapped recent states. Strict counts their
intersection. Recent counts strict wins for the recent source.
The two influences are median signed log odds in bits per name,
averaged over the four histories before taking the median.
Read bytes are the mean standalone payload per crossing.

| Method | Matched | Swapped | Strict /128 | Recent | Old bits | Recent bits | Strict / oracle | Bytes read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ChildRise4 | 26 | 27 | 26 | 0 | 0.336 | -0.005 | 28.3% | 35,634 |
| Transfer4 | 9 | 10 | 9 | 0 | 0.195 | -0.008 | 9.8% | 35,634 |
| Early4 | 12 | 10 | 10 | 0 | 0.418 | -0.006 | 10.9% | 7,602 |
| ChildRise8 | 41 | 39 | 38 | 1 | 0.491 | -0.004 | 41.3% | 39,732 |
| Transfer8 | 16 | 16 | 15 | 0 | 0.239 | -0.007 | 16.3% | 39,732 |
| Early8 | 12 | 11 | 11 | 0 | 0.415 | -0.007 | 12.0% | 11,698 |
| ChildRise16 | 68 | 68 | 67 | 0 | 4.556 | -0.003 | 72.8% | 47,928 |
| Transfer16 | 26 | 27 | 26 | 0 | 0.288 | -0.006 | 28.3% | 47,928 |
| Early16 | 25 | 23 | 23 | 0 | 0.616 | -0.006 | 25.0% | 19,890 |
| ChildRise32 | 79 | 78 | 77 | 0 | 6.102 | -0.001 | 83.7% | 64,320 |
| Transfer32 | 30 | 30 | 29 | 0 | 0.359 | -0.005 | 31.5% | 64,320 |
| Early32 | 28 | 28 | 28 | 0 | 0.651 | -0.007 | 30.4% | 36,274 |
| ChildRise64 | 83 | 81 | 81 | 0 | 6.507 | 0.000 | 88.0% | 97,104 |
| Transfer64 | 44 | 45 | 43 | 0 | 1.394 | -0.002 | 46.7% | 97,104 |
| Early64 | 88 | 87 | 87 | 0 | 7.272 | -0.000 | 94.6% | 69,042 |
| Window16 | 31 | 30 | 29 | 0 | 0.363 | -0.005 | 31.5% | 47,922 |

The prespecified comparison requires ChildRise16 to beat both
Early16 and the matched transfer with a positive lower confidence
bound. A nonpositive point difference fails the comparison.
The separate practical target requires at least 74 wins and 80%
of the known address's median old influence. All other budgets
and Window16 are descriptive.

| ChildRise16 vs | Gained | Lost | Shared | Strict gain [95%] | Coverage gain [95%] |
|---|---:|---:|---:|---:|---:|
| Early16 | 54 | 10 | 13 | +34.4 [+24.4, +44.2] | +3.9 [-9.5, +17.5] |
| Transfer16 | 48 | 7 | 19 | +32.0 [+23.4, +40.8] | +28.1 [+19.4, +37.0] |
| Window16 | 41 | 3 | 26 | +29.7 [+21.1, +38.6] | +19.5 [+10.2, +28.6] |
| ChildRise4 | 42 | 1 | 25 | +32.0 [+23.6, +40.5] | +30.5 [+23.6, +37.5] |

Changes in percentage points use 5,000 paired resamples of
63 donor groups. The archive includes the same contrasts
at other budgets. The stories, reader and assignments are reused.

Of the 26 strict wins at four positions, 25 survived at 16.
Another 42 appeared. The gains cleared both primary controls.
The 16-position test reached 72.8% of the known address count
and 62.5% of its 7.292-bit median effect. Both miss 80%.

At 32 positions the count reached 77 and the median 6.102 bits.
This is the first tested ChildRise budget to meet both practical
criteria. At 64 it got 81, while simply opening the first page
got 87. The earlier name starts on that page in 120 of 128
stories. Of the eight later names, ChildRise16 recovered four.
That subgroup is too small to establish transfer to other pages.

## Which addresses were reached?

Any and All count stories where at least one or all four crossings
contain the entire earlier name in the selected positions.
Partial counts strict wins missing full coverage on at least one
crossing. None is the subset missing every letter on every crossing.
Page one is the fraction of reloaded positions from the first 64.
The remaining columns give strict wins by the start position of the
earlier spelling. Positions 64+ are a subset of Other.

| Method | Any | All | Partial | None | Page one | At 0 /32 | At 48 /54 | Other /42 | 64+ /8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ChildRise4 | 27 | 20 | 11 | 1 | 38.7% | 2 | 16 | 8 | 0 |
| Transfer4 | 9 | 7 | 2 | 0 | 38.7% | 0 | 8 | 1 | 0 |
| Early4 | 32 | 32 | 0 | 0 | 100.0% | 10 | 0 | 0 | 0 |
| ChildRise8 | 46 | 33 | 14 | 0 | 39.0% | 4 | 24 | 10 | 0 |
| Transfer8 | 18 | 16 | 1 | 0 | 39.0% | 2 | 11 | 2 | 0 |
| Early8 | 32 | 32 | 0 | 0 | 100.0% | 11 | 0 | 0 | 0 |
| ChildRise16 | 76 | 59 | 19 | 0 | 38.1% | 8 | 44 | 15 | 4 |
| Transfer16 | 26 | 23 | 6 | 0 | 38.1% | 2 | 21 | 3 | 0 |
| Early16 | 54 | 54 | 0 | 0 | 100.0% | 12 | 0 | 11 | 0 |
| ChildRise32 | 98 | 76 | 19 | 0 | 35.3% | 8 | 50 | 19 | 4 |
| Transfer32 | 35 | 30 | 7 | 0 | 35.3% | 1 | 25 | 3 | 0 |
| Early32 | 56 | 56 | 1 | 0 | 100.0% | 13 | 0 | 15 | 0 |
| ChildRise64 | 112 | 95 | 18 | 0 | 38.0% | 8 | 51 | 22 | 5 |
| Transfer64 | 57 | 51 | 9 | 0 | 38.0% | 9 | 27 | 7 | 0 |
| Early64 | 120 | 120 | 0 | 0 | 100.0% | 11 | 54 | 22 | 0 |
| Window16 | 38 | 34 | 4 | 0 | 33.6% | 4 | 18 | 7 | 1 |

## Work and verification

All methods still retain the raw archive. Per crossing the child
index requires 255,792 bytes including roots and raw states, against
227,760 for Early. It adds a provisional query with about
369.9 million projection MACs and 28,032 bytes of attention signals.
The transfer pays for its donor's search. In the actual shared
execution we reuse F218 signals, rank all budgets together and score
16 variants, reloading 203,423,744 raw bytes over 512 crossings.
The archive separates shared costs from standalone estimates.
Dense attention remains quadratic. These are access diagnostics.

Rebuilt every Child signal with future inputs removed, reproduced
all four-position and transfer addresses and seven prior score
arrays. Rechecked each answer with an independent assembly and
CPU audit of logits, addresses, accounting and intervals. Six
focused tests and the shared suite passed. Closed exam sealed.

With archived dependencies and the F146 cache, on the RTX 3090
run from this directory

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight run verify audit
```
