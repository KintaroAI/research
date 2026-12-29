# F220 · Give recent history finer resolution

**Passed the placement test. Missed the combined quality target.**
[Plan](../tasks/00208-fold-votes.md) · [Code](../dev/fold_votes.py)
· [Tests](../dev/test_fold_votes.py) · [Audit](../dev/audit220.py)
· Source `f22f0735` · `exp/00220`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00220/001_fold/verified.json)

**Fold32 improved ordinary loss by 0.01031 and 0.00878 bits
per byte against the same number of uniformly spaced averages.**
It processed an 8K prompt at 2.24× Dense throughput. Fold64
retained a 1.72× speed ratio, missing the ordinary quality margin
by 0.006 bits on the second start. At long gaps, even Fold64
recovered only 10 and 18 name pairs out of 128.

## No search

Freeze [F157](../00157-story-normalized-long/README.md) Dense
weights. Keep the current causal block and one preceding block
in layers 1–3, four preceding blocks in layer 4. All blocks are
128 bytes. Divide what lies beyond that window into successive
bands of 1, 2, 4, 8 and more blocks going back in time. Clip
the oldest one to the remaining history.

* Fold32 divides each band into 32 chronological groups. Represent
  each group by its average key and value. Add the log group length
  to the attention score so each average represents the right count.
* Uniform32 divides the entire excluded prefix evenly into the same
  total number of groups. It uses exactly the same number of real
  and padded slots. Unit32 uses the Fold32 means with one vote each.
* Repeat with 8 and 64 groups per band. Empty slots have zero mass.
  The partitions are known before the prompt arrives.

Prefix sums permit each group average to be calculated from two
endpoints. With fixed block size, grouping width and model width,
selection and attention take O(n log n) work. The dense operation
on the first few blocks has a fixed size.

## Ordinary text and paired answers

Use 32 report passages of 8,192 bytes for next-byte prediction.
Edge covers the initial 16 bytes per block. Paired tests use
the original 2,048-byte F210 shape. Count a story only when both
complete name preferences follow the earlier mention. Gaps are
256–511 or 640+ intervening bytes. Each bucket has 128 stories.
Values show starts 1461 / 1462.

| Policy | Bits per byte | Edge | Medium | Far |
|---|---:|---:|---:|---:|
| Dense | 0.75948 / 0.74983 | 0.77059 / 0.76061 | 95 / 98 | 33 / 41 |
| Wide4 | 2.57519 / 2.38685 | 3.36421 / 3.79234 | 92 / 90 | 0 / 0 |
| MeanMass | 0.88798 / 0.92305 | 1.22913 / 1.24470 | 95 / 99 | 1 / 1 |
| Search | 0.78947 / 0.78382 | — | 91 / 93 | 21 / 17 |
| Fold8 | 0.83821 / 0.83819 | 1.08885 / 1.03738 | 95 / 99 | 1 / 2 |
| Uniform8 | 0.84220 / 0.84466 | 1.10227 / 1.05612 | 95 / 99 | 1 / 1 |
| Fold32 | 0.82176 / 0.82251 | 1.01534 / 1.00034 | 94 / 98 | 5 / 8 |
| Uniform32 | 0.83207 / 0.83128 | 1.06804 / 1.02476 | 94 / 98 | 5 / 9 |
| Fold64 | 0.80509 / 0.80583 | 0.92065 / 0.93174 | 94 / 99 | 10 / 18 |
| Uniform64 | 0.82574 / 0.82529 | 1.04225 / 1.01091 | 94 / 99 | 9 / 16 |
| Unit32 | 1.86977 / 1.91660 | 2.54575 / 2.94332 | 93 / 94 | 3 / 1 |

Wide4 and MeanMass are [F215](../00215-remote-votes/README.md)
controls. Search combines the earlier [F189](../00189-search-transfer/README.md)
ordinary and [F212](../00212-prompt-retry/README.md) paired
scores for a policy that selects individual keys. It alone among
the approximations above came within 0.05 bits of Dense while
retaining at least 80% of the medium pairs on both starts.

For Fold32 over Uniform32 the paired 95% gain intervals were
[0.00928, 0.01134] and [0.00786, 0.00981], from 5,000 shared
passage draws. Both gains exceeded 0.005 with positive lower
bounds. This supports allocating finer resolution near the exact
window. Removing multiplicity sharply raised ordinary loss.
High medium recall mostly fits within the exact fourth layer.

## Prompt speed

Eager FP32 on one 4090, TF32 off. Sixteen batches of two 8K
sequences per measurement. Four synchronized orders with one
warmup for each policy each time. Median elapsed seconds and
median within-trial Dense/reader ratios are shown separately.
Peak allocated MiB includes resident layouts. Time includes
prefix sums, gathers, packing, all four layers and output logits.
It excludes setup, scoring and transfers. The F215 MeanMass path
still creates its masks inside the measured forward.

| Reader | Seconds | Dense speed ratio | Peak MiB |
|---|---:|---:|---:|
| Dense | 0.3144 / 0.3143 | 1.000 / 1.000 | 262.4 / 274.4 |
| Fold32 | 0.1402 / 0.1406 | 2.244 / 2.236 | 472.4 / 484.4 |
| Uniform32 | 0.1411 / 0.1412 | 2.230 / 2.230 | 472.4 / 484.4 |
| Unit32 | 0.1400 / 0.1406 | 2.246 / 2.235 | 472.4 / 484.4 |
| Fold8 | 0.1210 / 0.1209 | 2.600 / 2.601 | 397.1 / 409.1 |
| Uniform8 | 0.1205 / 0.1208 | 2.607 / 2.602 | 397.1 / 409.1 |
| Fold64 | 0.1823 / 0.1826 | 1.725 / 1.721 | 572.9 / 584.9 |
| Uniform64 | 0.1825 / 0.1830 | 1.724 / 1.718 | 572.9 / 584.9 |
| MeanMass | 0.1137 / 0.1137 | 2.766 / 2.766 | 352.2 / 364.3 |

No historical speed ratio against Search. The memory peaks exceed
Dense. These measurements cover reading a whole prompt only.
Training, incremental generation and arbitrary input lengths need
their own tests.

| Per-band groups | Legal scores | Allocated scores | Static bytes |
|---:|---:|---:|---:|
| 8 | 10,512,384 | 13,039,616 | 30,480,228 |
| 32 | 14,327,808 | 17,555,456 | 39,540,708 |
| 64 | 19,415,040 | 23,576,576 | 51,621,348 |

Counts cover one head across all four layers at 8K. Dense has
134,234,112 legal scores. Fold32 uses 10.67% of those, plus the
scan and packing work detailed in the archive. A next test could
spend the same budget unevenly across bands to keep more
individual keys immediately outside the exact window.

## Checks

Ten CPU tests, matched partition checks, F215 reproduction,
unchanged prefixes, direct FP64 sums, causal edits, independent
rescoring, the timing and cost audit and the shared suite passed.
These are familiar open tests. No training or closed exam.
Use the F146 cache and the archived dependencies on the 4090.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify
```
