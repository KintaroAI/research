# F168 · Cycle trails Dense by two stories on each start

**Inconclusive on the ten-point margin · 29 December 2026** · Source `exp/00168` · Driver `83c0fc6c` · [Plan](../tasks/00156-channel-names.md) · [Try both names](/home/user/data/research/llm-fundamentals/exp_00168/001_names/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00168/001_names/verified.json)

**Cycle 2,048 tracked both versions in 93 and 101 of 116 stories.**
Same-width Dense got 95 and 103. The observed difference was only
1.72 percentage points on each start. The lower bound was −10.34
points on the first, just outside the −10 requirement. The second
cleared the margin at −8.62. That leaves the prespecified test
inconclusive. The models clearly used earlier information.

## Changing one earlier detail

Take a story that mentions Lily twice. Change the first Lily to
Lucy in one copy. Before the second mention, score both complete
names in **both** versions. A reader earns a point only if it
prefers Lily when it saw Lily and Lucy when it saw Lucy. Predicting
a favorite name can give high original accuracy but zero paired
successes. Both versions have exactly the same length.

Use the [F158 intervention](../00158-normalized-name/README.md) on
the 370 original stories where the entire prefix and candidate
fit within 512 bytes. This leaves 127, 127 and 116 stories per gap.
The 640+ group does not fit. These are the same open examples,
drawn from a shard excluded from training, validation and ordinary
scoring. Each frozen reader saw full causal attention and 40.96M
training targets. No training here.

## Primary result

The two-sided intervals resample the same 116 stories for each pair
5,000 times with replacement. The prespecified primary comparison
is at width 2,048. At least half the stories must work for both
readers, and the lower bound on the difference must stay at or
above −10 percentage points on both starts to claim retention.
An upper bound below that margin on both starts indicates a deficit
when the Dense baseline is strong. Intervals cover variation across
stories. Two starts give little information on training variability.

| Width | Start | Cycle | Dense | Cycle − Dense, points | Paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1024 | 1461 | 85 | 94 | -7.76 | [-15.52, +0.00] |
| 1024 | 1462 | 87 | 95 | -6.90 | [-14.66, +0.86] |
| 2048 | 1461 | 93 | 95 | -1.72 | [-10.34, +6.90] |
| 2048 | 1462 | 101 | 103 | -1.72 | [-8.62, +5.17] |

## All frozen readers

The first column is the fitting group, 1,024 on the 3090 or 2,048
on the 4090. A number in the model name gives its actual width.
Starts appear as 1461 / 1462. Gap columns count stories with both
names correct. The last three columns refer to the longest gaps.
Original is accuracy on unedited stories, balanced gives equal
weight to each variant, and effect is the median shift toward the
supplied name in log₂ odds divided by two.

| Group | Reader | 0–127 | 128–255 | 256–511 | Original % | Balanced % | Effect, bits |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | Butterfly1024 | 127 / 127 | 122 / 121 | 92 / 82 | 97.4 / 97.4 | 89.7 / 85.3 | 6.167 / 7.069 |
| 1024 | Cycle1024 | 127 / 127 | 119 / 120 | 85 / 87 | 97.4 / 96.6 | 86.6 / 87.5 | 6.497 / 7.652 |
| 1024 | Dense1024 | 127 / 127 | 124 / 124 | 94 / 95 | 97.4 / 97.4 | 90.5 / 90.9 | 7.967 / 8.371 |
| 1024 | Dense384 | 127 / 127 | 121 / 121 | 92 / 83 | 97.4 / 95.7 | 89.7 / 85.8 | 6.595 / 7.639 |
| 1024 | Dense512 | 127 / 127 | 122 / 122 | 97 / 96 | 97.4 / 97.4 | 91.8 / 91.4 | 7.277 / 8.787 |
| 1024 | Fixed1024 | 127 / 125 | 122 / 121 | 90 / 86 | 97.4 / 97.4 | 88.8 / 87.1 | 6.417 / 5.966 |
| 2048 | Butterfly2048 | 127 / 127 | 122 / 120 | 97 / 91 | 97.4 / 97.4 | 91.8 / 89.2 | 6.708 / 8.388 |
| 2048 | Cycle2048 | 127 / 127 | 123 / 120 | 93 / 101 | 97.4 / 98.3 | 90.1 / 93.5 | 8.181 / 8.737 |
| 2048 | Dense1024 | 127 / 127 | 122 / 124 | 90 / 96 | 98.3 / 97.4 | 88.8 / 91.4 | 6.855 / 8.719 |
| 2048 | Dense2048 | 127 / 127 | 121 / 123 | 95 / 103 | 99.1 / 97.4 | 90.9 / 94.4 | 8.289 / 9.586 |
| 2048 | Dense512 | 127 / 127 | 122 / 121 | 88 / 98 | 98.3 / 97.4 | 87.9 / 92.2 | 7.851 / 8.574 |
| 2048 | Dense768 | 127 / 126 | 122 / 121 | 102 / 85 | 97.4 / 97.4 | 94.0 / 86.6 | 7.684 / 8.320 |
| 2048 | Fixed2048 | 127 / 127 | 123 / 123 | 92 / 90 | 99.1 / 97.4 | 89.7 / 88.8 | 5.752 / 7.166 |

Why is the interval wide for a two-story difference? On start 1461
the two 2,048-wide models succeeded together 82 times. Cycle alone
got 11 right and Dense alone got 13 right. On start 1462 they got
94 right together, with seven for Cycle alone and nine for Dense
alone. An identical total gap can hide different disagreements.

At 1,024 channels Cycle trailed Dense by nine and eight stories.
On the 4090, the [much faster Dense 512](../00167-channel-budget/README.md)
got 88 and 98, three to five fewer than Cycle. This is descriptive.
Even Fixed reached 92 and 90. Full access to earlier bytes leaves
many ways to carry a familiar name. [F170](../00170-channel-transfer/README.md)
tests whether changing the spelling to an unseen one matters.

## Checks and limits

Rebuilt the original F158 selection from the source JSON and
checked duplicate exclusion. A second assembly reproduced every
byte. The first 32 independent near pilots per reader were separate
from scoring. The same-width Dense controls cleared 75% balanced
accuracy. Copier, reversed and prior-only controls scored as
expected. A future edit at each candidate position did not affect
pre-byte logits in the diagnostic. The independent scorer widens
BF16 outputs exactly to FP32 before transfer to NumPy. The largest
difference in whole-name scores was 2.4e-13 bits using FP64
reductions in both implementations. Checked model weights against
training, per-device verification and aggregate records.

These results measure a forced choice of two familiar names. They
cannot settle spontaneous generation or reasoning. Longer gaps
select different stories and name distributions. The open test has
been used before. No claim extends beyond the training window.

## Reproduce

Use F158, F166 and F167 artifacts, local TinyStories shards and
the original fitting GPUs. Inspect [the gates](../tasks/00156-channel-names.json)
after combining the pilots. Use an empty output directory.

```sh
make test inputs
make preflight WIDE=1024
make preflight WIDE=2048
make admit
make run verify WIDE=1024 & first=$!
make run verify WIDE=2048
wait "$first"
make report page
```

See the [scoring and replay](../dev/channel_names.py) and [viewer](../dev/show_channel_names.py).
