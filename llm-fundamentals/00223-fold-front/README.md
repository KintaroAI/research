# F223 · How close to the exact window should detail go?

**Success on placement** · [Design](../tasks/00211-fold-front.md)
· [Code](../dev/fold_front.py) · [Tests](../dev/test_fold_front.py)
· [Independent audit](../dev/audit223.py) · Source `2f0d15f7` · `exp/00223`
· [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00223/001_front/verified.json)

**Moving detail closer to the window lowered loss by 0.01919
and 0.01959 bits/byte** against the same budget split evenly
across age bands. Front64 ran at 1.72× Dense prompt throughput.
It also beat the reversed allocation and passed the separate
loss, speed and medium recall test. Far names still suffered.

## Identical numbers of attention entries

Freeze both [F157](../00157-story-normalized-long/README.md)
Dense readers. Change their attention at inference only. Use
[F220](../00220-fold-votes/README.md) windows of one previous
128-byte block in the first three layers and four in the final
layer, plus the causal part of the current block. Group the remaining
prefix in bands of one, two, four and successively more blocks
going back in time. Average keys and values over adjacent, nearly
equal groups within each band. Add log group size to the attention
score. Ignore empty slots.

* **Fold64** assigns 64 groups per band. **Front64** splits
  two bands 96/32 and keeps one band at 64. With three or more,
  it gives 128 votes to the nearest excluded block, one for each
  key, and divides the rest evenly, favoring nearer bands at ties.
  Six bands use 128, 52, 51, 51, 51, 51.
* **Back64** reverses those counts across the same bands. The
  oldest band can be longer, so 128 votes there need not represent
  individual keys. These three policies have the same real and
  padded counts for every query block.
* **Fold96** and **Fold128** increase the budget in every band.
  They cannot decide the placement comparison.

## What did the extra detail buy?

Each column gives starts 1461 / 1462. Score the same 32 ordinary
passages of 8,192 bytes. Count pairs where changing the first
spelling changes both complete name preferences correctly.
Each gap has 128 stories within the first 2,048 positions.
Medium spans 256–511 intervening bytes, far 640 or more.

| Reader | Bits/byte | Excess vs Dense | Medium | Far | Far change | Combined |
|---|---|---|---|---|---|---|
| Dense | 0.75948 / 0.74983 | +0.00000 / +0.00000 | 95 / 98 | 33 / 41 | +0 / +0 | — |
| Fold64 | 0.80509 / 0.80583 | +0.04561 / +0.05599 | 94 / 99 | 10 / 18 | -23 / -23 | miss |
| Front64 | 0.78590 / 0.78623 | +0.02642 / +0.03640 | 94 / 99 | 10 / 17 | -23 / -24 | pass |
| Back64 | 0.81204 / 0.81369 | +0.05255 / +0.06385 | 94 / 99 | 15 / 20 | -18 / -21 | miss |
| Fold96 | 0.79245 / 0.79275 | +0.03297 / +0.04291 | 95 / 99 | 25 / 31 | -8 / -10 | pass |
| Fold128 | 0.78060 / 0.77727 | +0.02112 / +0.02744 | 95 / 98 | 30 / 38 | -3 / -3 | pass |

Front64 must reduce loss by at least 0.005 bits per byte with
positive lower bounds against both comparators on both starts.
Use 5,000 paired resamples of the 32 passages for 95% intervals.
Positive is an improvement for Front64.

| Start | Compared with | Gain [95%] |
|---|---|---:|
| 1461 | Fold64 | +0.01919 [+0.01804, +0.02042] |
| 1461 | Back64 | +0.02614 [+0.02488, +0.02743] |
| 1462 | Fold64 | +0.01959 [+0.01817, +0.02114] |
| 1462 | Back64 | +0.02746 [+0.02556, +0.02944] |

The separate combined target requires at most 0.05 bits/byte above
Dense, at least 80% of its medium pairs and at least 1.25× its
prompt throughput on **both** starts. The fourth layer can see
the medium names directly. Far is descriptive.

Both starts passed the placement and combined tests for Front64.
Against Fold64, medium counts were unchanged and far counts
stayed at 10 or fell from 18 to 17. Back64 gave up some ordinary
quality but kept more far pairs than Front64.

Fold96 and Fold128 both passed the combined target with higher
budgets. Fold128 came within three far pairs of Dense on each start.
It barely crossed the speed floor, with measured ratios of 1.253
and 1.255 and peak allocated memory roughly 2.9 times Dense.
The endpoints of these stories are early. Check the same gaps
after a real prefix before choosing a training design.

## Cost on one RTX 4090

Time synchronized forward passes of 16 batches of two 8K rows
with resident inputs and weights. Warm each policy in each of
four orders. Include averaging, packing, all layers and logits.
Exclude setup, scoring and data transfers. The four ratios divide
Dense time by that reader's time within each trial. The medians
of times and ratios are calculated separately. Peak is allocated
GPU memory with resident layouts.

| Start | Reader | Four within-order ratios | Median | Seconds | Peak MiB |
|---|---|---|---:|---:|---:|
| 1461 | Dense | 1.000, 1.000, 1.000, 1.000 | 1.000× | 0.3132 | 262.4 |
| 1461 | Fold64 | 1.719, 1.721, 1.716, 1.723 | 1.720× | 0.1822 | 572.1 |
| 1461 | Front64 | 1.718, 1.717, 1.708, 1.716 | 1.716× | 0.1826 | 572.1 |
| 1461 | Back64 | 1.721, 1.725, 1.717, 1.718 | 1.720× | 0.1821 | 572.1 |
| 1461 | Fold96 | 1.454, 1.454, 1.450, 1.456 | 1.454× | 0.2155 | 672.1 |
| 1461 | Fold128 | 1.254, 1.255, 1.252, 1.251 | 1.253× | 0.2499 | 773.2 |
| 1462 | Dense | 1.000, 1.000, 1.000, 1.000 | 1.000× | 0.3141 | 274.4 |
| 1462 | Fold64 | 1.721, 1.724, 1.717, 1.719 | 1.720× | 0.1826 | 584.1 |
| 1462 | Front64 | 1.722, 1.721, 1.716, 1.717 | 1.719× | 0.1828 | 584.1 |
| 1462 | Back64 | 1.722, 1.724, 1.713, 1.720 | 1.721× | 0.1825 | 584.1 |
| 1462 | Fold96 | 1.453, 1.454, 1.450, 1.451 | 1.452× | 0.2164 | 684.2 |
| 1462 | Fold128 | 1.256, 1.255, 1.256, 1.253 | 1.255× | 0.2504 | 785.2 |

Attention entries per head across four layers, with working
rectangles listed separately. Dense has 134,234,112 legal
entries at 8K. The 64-vote variants share the same counts.

| Votes | Legal | Allocated | Static bytes |
|---|---:|---:|---:|
| 64 | 19,415,040 | 23,576,576 | 51,621,348 |
| 96 | 24,502,272 | 29,597,696 | 63,701,988 |
| 128 | 29,589,504 | 35,618,816 | 75,782,628 |

FP32 prefix sums obtain each mean from its endpoints. At fixed
width and block size the scan plus grouping and attention take
O(n log n) work. The archive includes packing and layout costs.
Prompt processing does not establish training or incremental
generation speed.

## Checks

Matched the F220 references, group maps and cost counts.
Checked causal edits, pilot name scoring and FP64 token expansion,
then reloaded and independently verified scores. The CPU audit,
eight focused tests and shared suite passed. The stories and passages
are familiar development inputs. Closed exam sealed.

From this directory with archived dependencies on the 4090,
verification includes the independent audit.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight run verify
```
