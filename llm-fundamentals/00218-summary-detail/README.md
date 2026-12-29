# F218 · Use finer descriptions to choose an address

**Passed the address test. Missed the practical target.**
[Plan](../tasks/00206-summary-detail.md) · [Code](../dev/summary_detail.py)
· [Tests](../dev/test_summary_detail.py) · [Audit](../dev/audit218.py)
· Source `33cfab7a` · `exp/00218`
· [Verified records](/home/user/data/research/llm-fundamentals/exp_00218/001_detail/verified.json)

**Giving the search eight smaller messages per page improved
strict recall from 16 to 26 of 128 pairs.** Scanning every
original state to choose the same four positions also scored 26.
When given the correct address, the identical answering path
got 92. Better descriptions helped. The search rule still
missed most of the useful evidence.

## What the reader knows

Use the frozen [F200](../00200-summary-history/README.md) Dense
1461 reader and the [F204](../00204-summary-query/README.md)
cutoff on the same 128 stories. Replace the first name and cross
the two versions of the older and recent states in all four ways.
A strict win requires both complete-name preferences to follow
the old source with either recent history. Recent states can
already carry information about the original name.

Before the answer, select four consecutive older states. The
search sees one of three descriptions of each 64-state page.

* Root decodes a single learned Ordered message as in F204.
* Child decodes the eight stored messages of eight states each
  from which the root was made. These had to be kept separately.
* Raw scans all original older states to choose an address.

Rank candidate spans from the provisional reader's attention in
the upper two layers. Rise4 sums the positive increases from the
16 preceding queries to the latest query. Mass4 uses the latest
attention itself, Past4 the preceding average. Transfer assigns
addresses chosen on another story with the same cutoff. It keeps
the position distribution and breaks the match to the question.

**Only the address crosses over.** For every method, start the
answering pass with the same reconstructed roots, insert the
four original states at the chosen location, and leave the recent
states unchanged. No candidate letter can change the decision.

## Results

Counts are out of 128. Matched and Swapped distinguish consistent
and conflicting recent histories. Recent counts strict wins for
the recent source. All and Any refer to full coverage of the
earlier name across all four or any of the four crossings.
Influence is the median signed effect of the old source in bits.
Page one counts addresses starting before byte 64 out of 512.

| Address | Strict | Matched | Swapped | Recent | All | Any | Influence | Page one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 94 | 95 | 94 | 0 | — | — | 7.972 | — |
| Ordered | 0 | 0 | 1 | 0 | — | — | 0.176 | — |
| Oracle4 | 92 | 94 | 92 | 0 | 128 | 128 | 7.292 | 480 |
| Early4 | 10 | 12 | 10 | 0 | 32 | 32 | 0.418 | 512 |
| Last4 | 0 | 0 | 1 | 0 | 0 | 0 | 0.193 | 0 |
| Random4 | 1 | 1 | 2 | 0 | 1 | 1 | 0.190 | 156 |
| RootRise4 | 16 | 17 | 17 | 0 | 11 | 16 | 0.187 | 177 |
| RootMass4 | 18 | 18 | 19 | 0 | 12 | 17 | 0.198 | 146 |
| RootPast4 | 2 | 2 | 3 | 0 | 2 | 5 | 0.199 | 104 |
| ChildRise4 | 26 | 26 | 27 | 0 | 20 | 27 | 0.336 | 198 |
| ChildMass4 | 22 | 22 | 23 | 0 | 19 | 26 | 0.325 | 166 |
| ChildPast4 | 1 | 2 | 2 | 0 | 1 | 4 | 0.206 | 98 |
| RawRise4 | 26 | 26 | 27 | 0 | 19 | 27 | 0.349 | 208 |
| RawMass4 | 21 | 21 | 22 | 0 | 13 | 25 | 0.294 | 178 |
| RawPast4 | 0 | 1 | 1 | 0 | 0 | 3 | 0.184 | 95 |
| RootTransferRise4 | 11 | 12 | 12 | 0 | 6 | 10 | 0.170 | 177 |
| RootTransferMass4 | 11 | 11 | 12 | 0 | 8 | 10 | 0.189 | 146 |
| ChildTransferRise4 | 9 | 9 | 10 | 0 | 7 | 9 | 0.195 | 198 |
| ChildTransferMass4 | 6 | 6 | 7 | 0 | 5 | 8 | 0.195 | 166 |
| RawTransferRise4 | 8 | 8 | 9 | 0 | 6 | 8 | 0.195 | 208 |
| RawTransferMass4 | 8 | 8 | 9 | 0 | 5 | 10 | 0.195 | 178 |

Raw in the reference rows uses all old states to **answer**.
RawRise4 only uses them to **select**. Oracle4 knows the earlier
address. ChildRise4 changed 286 of the 512 RootRise4 addresses.
It found 16 of 54 strict pairs starting at position 48, two of
32 at zero, eight of 42 others, and none of the eight beyond
page one. Eleven of 26 wins lacked complete coverage on at least
one crossing. Only one win had no overlap anywhere.

### Primary comparisons

ChildRise4 minus each control in percentage points with paired
95% intervals from 5,000 draws of whole transfer pairs or triples.
The first three coverage gains and all six strict gains needed
positive lower bounds.

| Against | Strict | Coverage on all crossings |
|---|---:|---:|
| RootRise4 | +7.81 [+1.56, +14.29] | +7.03 [+0.78, +13.85] |
| ChildPast4 | +19.53 [+11.72, +27.78] | +14.84 [+7.93, +22.05] |
| ChildTransferRise4 | +13.28 [+6.35, +20.47] | +10.16 [+3.97, +16.41] |
| Early4 | +12.50 [+3.08, +22.83] | -9.38 [-21.71, +2.40] |
| Last4 | +20.31 [+12.50, +28.68] | +15.62 [+8.66, +22.83] |
| Random4 | +19.53 [+11.11, +28.12] | +14.84 [+7.75, +22.48] |

All nine cleared zero. Compared with RootRise4, ChildRise4 gained
14 stories and lost four. Even so, it retained 28% of Oracle4's
strict count and 4.6% of its median influence. Both practical
targets were 80%. Identical counts for RawRise4 and ChildRise4
do not establish equivalent decisions. This test covers one
reader and a reused, position-biased sample.

## Cost and verification

Mean standalone cost per crossing. All paths retain the original
FP32 states and roots. Reads include the address and four
reopened states. Projection work counts the message decoders
separately from provisional routing and the final answer.

| Selector | Bytes kept | Bytes read | Decoded positions | Decoder projection MACs |
|---|---:|---:|---:|---:|
| Root | 227,760 | 7,602 | 219 | 161,464,320 |
| Child | 255,792 | 35,634 | 438 | 304,988,160 |
| Raw | 227,760 | 231,858 | 219 | 161,464,320 |

Child added 28,032 stored and read bytes and an extra decoder
pass. Selection still ranks 216 spans on average, using about
370 million projection MACs and transferring 28,032 bytes of
signals to the CPU. Both provisional and final attention remain
quadratic. The archive itemizes work and sharing across passes.
This is a diagnostic for finding useful evidence. Next test
whether several disjoint spans can help within a limited budget.

Six CPU tests, F204 address reproduction, F200 Children scores,
causal checks, direct reference attention, independent
normalization, replay with a second join, the saved signal audit
and the shared suite passed. No training or closed exam.
Use archived inputs and the F146 cache on the 3090.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```
