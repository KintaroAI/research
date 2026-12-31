# F568 · Value magnitude found useful memories but cost too much on intact stories

**Spread failed retention and attribution. Value failed the intact cost limit.**
[Plan](../tasks/00556-recsa-headcache.md) · [Checks](../tasks/00556-recsa-headcache.json)
· [Compact reader](../dev/recsa_headcache_read.py) · [Pilot](../dev/recsa_headcache_pilot.py)
· [Scores](../dev/recsa_headcache_score.py) · [Runner](../dev/recsa_headcache.py)
· [Checks in code](../dev/test_recsa_headcache.py) · [CPU audit](../dev/audit568.py)
· Source `7cb8b175` · Tag `exp/00568`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00568/001_headcache/verified.json)

**Keeping the largest value vector in each group of four saved
.03111 bits per subword after interruptions, compared with .02355
for reading every position.** This used 26.89% of the extra
storage for exact readings. Moving just the selection offsets
to the adjacent groups cut that gain to .01624. There was a
tradeoff. Value cost .00115 bits extra on intact stories, above
the .001 limit even with per-subword protection.

The primary test was to let each head in each layer see a
different quarter of the earlier text. This covered all positions
but lost predictive power. It saved .01737 bits per subword,
just 73.74% of Full, below the required 80%.

| Savings vs Age4, bits per subword | Interrupted | Earlier text removed | Intact |
|---|---:|---:|---:|
| Full | .03383 | .00890 | −.00266 |
| Stride | .02391 | .00321 | −.00655 |
| Spread | .02363 | .00398 | −.00574 |
| Layer | .02520 | .00449 | −.00539 |
| Value | .04523 | .00182 | −.01618 |
| Shift | .02201 | .00357 | −.00510 |
| Protected Full | .02355 | .00749 | −.00020 |
| Protected Stride | .01761 | .00620 | −.00052 |
| Protected Spread | .01737 | .00638 | −.00024 |
| Protected Layer | .01781 | .00633 | −.00028 |
| **Protected Value** | **.03111** | **.00914** | **−.00115** |
| Protected Shift | .01624 | .00579 | −.00037 |

Positive savings mean lower log loss. All decisions use the
protected forecasts. All 95% intervals resample 2,048 whole
story triplets together, 5,000 draws with seed 5681.

## Retention and controls

Subtract the saving on Removed from Interrupted to estimate the
additional benefit of having the relevant earlier passage. Each
compact rule must retain 80% of both the Interrupted saving and
this difference relative to Full. Both paired margins over 70%
of Full must have a positive lower bound.

| Reading | Interrupted minus Removed | Retained, Interrupted / difference | Extra intact cost [95%] |
|---|---:|---:|---:|
| Full | .01606 | 100% / 100% | .00020 [.00002, .00038] |
| Stride | .01141 | 74.8% / 71.1% | .00052 [.00031, .00073] |
| Spread | .01099 | 73.7% / 68.4% | .00024 [.00002, .00046] |
| Layer | .01149 | 75.6% / 71.5% | .00028 [.00007, .00050] |
| Value | .02197 | 132.1% / 136.8% | .00115 [.00087, .00143] |
| Shift | .01045 | 69.0% / 65.1% | .00037 [.00017, .00058] |

Only Value retained enough of both gains. Its paired margins
over 70% of Full were .01462 [.01382, .01543] and .01073
[.00994, .01153]. It passed both tests of selection. It saved
.01486 [.01387, .01589] over Shift and .01349 [.01256, .01445]
over Stride, clearing the .0005 threshold with positive lower
bounds. Subtracting the change on Removed still gave .01152
[.01051, .01253] over Shift. The intact interval includes
the .001 safety threshold. Its point miss determines the negative
result. The data leave uncertainty about the size of that violation.

Spread saved .00045 less [.00006, .00084] than Layer on
Interrupted. Its change versus Stride was −.00025 [−.00123,
.00070]. All compact policies except Value met the .001 extra
cost limit including the upper bound on both controls. No
new method passed all the requirements.

## Seeing a repeated word and using it

Among the 262,144 Interrupted predictions, 3,702 repeat complete
words in the earlier passage from the list measured by F543.
Of these, 1,226 had such a word somewhere in Full's chosen
positions. A hit below requires at least one layer and head
to contain an eligible earlier use. Visits count distinct
layer and head combinations that saw one, at most 16 per query.

| Reading | Hits | Visits | Protected saving per repeat | Per other subword |
|---|---:|---:|---:|---:|
| Full | 1,226 | 19,616 | .08202 | .02271 |
| Stride | 353 | 5,648 | .06317 | .01696 |
| Spread | 1,226 | 5,824 | .05803 | .01678 |
| Layer | 1,226 | 5,824 | .05611 | .01727 |
| Value | 1,221 | 6,675 | .11826 | .02986 |
| Shift | 1,202 | 5,695 | .05616 | .01567 |

Value and Shift reached almost the same number of repeated
words. Value also helped on the other 98.59% of predictions.
The comparison indicates that which exact keys and values
survive matters. It does not identify which individual words
caused the gain. Selected pairs also receive a larger share of
the prior weight than they had in Full.

## First choices and harms

| Protected reading | Interrupted, first fixed / lost | Removed | Intact | Worse stories of 2,048 in each layout, in order |
|---|---:|---:|---:|---:|
| Full | 899 / 608 | 715 / 582 | 611 / 661 | 51 / 342 / 1,138 |
| Stride | 823 / 660 | 708 / 618 | 656 / 675 | 212 / 493 / 1,192 |
| Spread | 863 / 698 | 754 / 676 | 705 / 741 | 177 / 470 / 1,157 |
| Layer | 890 / 664 | 724 / 658 | 677 / 740 | 140 / 468 / 1,146 |
| Value | 999 / 697 | 871 / 673 | 710 / 790 | 136 / 453 / 1,266 |
| Shift | 845 / 688 | 755 / 644 | 663 / 723 | 194 / 483 / 1,149 |

Count first choices corrected or lost versus Age4. Value
changed 1,231 more answers to correct than to incorrect on
Interrupted before protection, 302 after protection. The
unguarded worst individual loss was 12.14 bits on Interrupted
and 14.08 on Removed. With protection each cost at most .05
extra. Protected Value still increased the cost of 156,404
individual Interrupted predictions, despite its mean gain.

## Exact pairs from the same 32 positions

Keep every retrieved address, baseline Age4 state and earlier
virtual position from [F559](../00559-recsa-span/README.md). At
each of 128 consecutive questions, change just the memory pairs
used in the current question. The frozen Transformer has four
layers with four attention heads per layer. Split a 32-position
window into eight consecutive quartets. Each head in each layer
gets one exact key and value per quartet, with unit prior weight.
Full gets all 32 with weight ¼. The first key of the originally
selected eight appears at q−128. Its neighbors keep the same
relative timing. The total prior remains eight per head.

| Rule | Offset within each quartet, starting at zero |
|---|---|
| Full from F559 | All four |
| Stride from F559 | Always 1 |
| Spread | (1 + head index + layer index) mod 4 |
| Layer | (1 + layer index) mod 4 |
| Value | Largest squared length of the unnormalized value vector, ties to earliest |
| Shift | Swap Value's offsets between neighboring quartets |

Spread gives each position to one head per layer. Layer gives
it to all four heads in just one layer. Both cover every position
four times in the entire network. Value chooses independently
per head and layer. Shift swaps offsets between quartets 0 and 1,
2 and 3, 4 and 5, 6 and 7 within that window. This keeps offset
counts and changes the local association. Both controls are
determined from completed positions before retrieval.

When the original chronological mean covers fewer than 32
positions, all methods use the original eight exactly. There
are 1,799 such queries on Interrupted and 5,931 in each control.
These cases are part of every score.

## What the cache costs

All compact rules store one pair per quartet over the first
15,360 positions and all pairs over the last 384 in the bank.
That gives 4,224 pairs per layer and head. Each pair holds a
64-coordinate FP32 key and a BF16 value of the same width.
Spread, Layer and Stride can compute positions directly.
Value and Shift also store one offset byte per older quartet
for each layer and head. Count those bytes even though an offset
could fit in two bits.

| Storage for extra openings per history | Exact K/V bytes | Offset bytes | Total |
|---|---:|---:|---:|
| Full | 96,731,136 | 0 | 96,731,136 |
| Spread or Layer | 25,952,256 | 0 | 25,952,256 |
| Value or Shift | 25,952,256 | 61,440 | 26,013,696 |

All new policies physically gather the compact cache at each
layer. The opening takes only this cache as input for old keys
and values. That leaves 26.83% or 26.89% of Full's extra storage.
Value and Shift require the additional norm calculations and
quartet comparisons. For wide openings each head scores eight
reopened keys instead of 32. The rest of the computation remains.
Full prefill, recent exact attention, chronological means and
the locator index still cost work and storage. The evaluation
computes several policies and keeps the original history for
comparisons. These figures describe the extra cache only.
No live incremental updates, total GPU memory reduction or timing
improvement were measured.

## Qualification and replay

Reuse [F543](../00543-recsa-continuous/README.md)'s 2,048
reporting triplets. Interrupted moves the prefix back by 3,072
to 15,360 IDs, Removed substitutes filler and Intact leaves the
story together. All use true preceding subwords. The locator
operates at [F552](../00552-recsa-grid/README.md)'s 1,024
regular positions, once for each subword. We replay its recorded
addresses. This is a reused panel with artificial interruptions.

Check all 786,432 addresses and the original scores from F559.
On 64 pilot questions, opening the supplied eight positions
again saved .571 bits over Age4 and .559 over a displacement
by 64, both above .10. Check the actual stored pairs against
direct slices and include ties, chronological boundaries and
short banks. Alter four unseen suffixes in each layout and
verify unchanged earlier outputs. Check normalization and
the .05-bit per-ID floor within 2 × 10⁻¹¹.

Use the [Makefile](Makefile), F559 and its prerequisites with
a fresh OUT. Run `make test preflight`, inspect and admit, then
`make run verify`. Save the selected Value offsets for all
openings, target and top logits, scales, costs by reference to
the original baseline, first choices, full examples and digests
of all blocks. The CPU audit checks sampled value selections
from the original vectors, repeat exposures, forecast costs,
paired intervals and decisions. No training or closed exam.

All 1,920 pilot logit vectors matched the separate single-query
readings from the original uncompressed states exactly. Fresh
replay reproduced all stored arrays and digests. Independent CPU
verification and both development suites passed.
