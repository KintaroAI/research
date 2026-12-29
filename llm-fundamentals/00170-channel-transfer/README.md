# F170 · An earlier unfamiliar name can change the odds without winning

**Inconclusive on the ten-point transfer margin · 29 December 2026** · Source `exp/00170` · Driver `ae8bc739` · [Plan](../tasks/00158-channel-transfer.md) · [Change the spelling](/home/user/data/research/llm-fundamentals/exp_00170/001_transfer/comparison.html) · [Verified data](/home/user/data/research/llm-fundamentals/exp_00170/001_transfer/verified.json)

**Cycle followed new spellings in 205 and 196 of 225 paired
stories.** The same readers solved 219 and 222 with Lily and Lucy.
The change was −6.2 and −11.6 points. Both confidence intervals
crossed the −10 point margin. The compact Dense 512 did well on
these unfamiliar choices with 216 and 221. These model rankings
are descriptive. The primary test concerned transfer within Cycle.

## The same story with unfamiliar names

Consider a story that mentions Lily and later refers to her again.
Make two copies, one with Lily in the first mention and one with Lucy.
Stop before the second name. Predict both full names in each copy.
A model succeeds only if it strictly prefers Lily in the first and
Lucy in the second. Repeat with a pair like Riny and Ruvy. Keep
the surrounding words, distances, initial capital, shared first and
last characters, i versus u, and the positions of both differing
letters. Each earlier spelling must change which later spelling wins.
Use the same 225 contexts for both conditions.

[F168](../00168-channel-names/README.md) tested several familiar
pairs. Here keep all the Lily/Lucy cases. Assign each of 16 fresh
pairs to 14 or 15 stories. Give each pair four near cases and
balance assignments separately across the two longer distances.
All 32 invented strings were absent even as case-insensitive
substrings in both training streams. We rebuilt the actual 80,000
training rows per seed with both input and target bytes and checked
all overlapping four-letter sequences. Components of these names
might still be familiar. [See the selection code](../dev/channel_transfer_inputs.py).

## Transfer across all stories

Use the 4090 readers from [F166](../00166-channel-stories/README.md),
[F167](../00167-channel-budget/README.md) and [F169](../00169-channel-groups/README.md)
after 20k updates. Each has four layers, 512 bytes of ordinary
causal context and width 2,048 except for Dense 512. Cycle256
and Layer256 use groups of 256 channels. Freeze all weights.
The primary test uses the original Cycle with groups of 128.
Each row gives two counts out of 225. The change is invented minus
familiar accuracy in percentage points. Balanced accuracy credits
the two story versions separately, with half credit for a tie.
Effect gives half the median shift in log₂ odds toward the first
name when that name replaces its alternative in the prefix.
Both final columns concern invented names.

| Reader | Start | Familiar | Invented | Change | Paired 95% interval | Balanced % | Effect, bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1461 | 217 | 214 | -1.33 | [-7.59, +2.68] | 97.6 | 25.704 |
| Dense | 1462 | 223 | 216 | -3.11 | [-8.37, +0.43] | 98.0 | 27.053 |
| Cycle | 1461 | 219 | 205 | -6.22 | [-20.09, +2.23] | 95.6 | 22.724 |
| Cycle | 1462 | 222 | 196 | -11.56 | [-28.89, +0.89] | 93.6 | 23.470 |
| Fixed | 1461 | 211 | 141 | -31.11 | [-49.12, -13.84] | 81.3 | 10.453 |
| Fixed | 1462 | 215 | 191 | -10.67 | [-26.79, +1.77] | 92.4 | 14.702 |
| Butterfly | 1461 | 221 | 212 | -4.00 | [-11.61, +0.44] | 97.1 | 23.090 |
| Butterfly | 1462 | 214 | 218 | +1.78 | [-0.89, +4.44] | 98.4 | 27.514 |
| Cycle256 | 1461 | 215 | 200 | -6.67 | [-21.43, +3.56] | 94.4 | 22.958 |
| Cycle256 | 1462 | 222 | 216 | -2.67 | [-5.80, +0.00] | 98.0 | 27.238 |
| Layer256 | 1461 | 221 | 209 | -5.33 | [-18.30, +2.22] | 96.4 | 25.445 |
| Layer256 | 1462 | 224 | 198 | -11.56 | [-24.00, -2.22] | 94.0 | 23.780 |
| Dense 512 | 1461 | 213 | 216 | +1.33 | [-5.78, +6.19] | 98.0 | 24.132 |
| Dense 512 | 1462 | 225 | 221 | -1.78 | [-3.12, -0.44] | 99.1 | 24.723 |

Test Cycle only if both Cycle and Dense clear half the familiar
stories on both starts. Require half the invented stories and
a lower bound of at least −10 points on both starts. An upper
bound below −10 on both starts indicates a deficit. Resample
the 16 invented name pairs with replacement 5,000 times with seed
170, preserving all stories and both versions within each cluster.
The intervals describe this set of names on these stories. Two
training starts cannot estimate the full training variability.

## Where does the choice change?

Each cell shows familiar → invented correct pairs. The gap counts
intervening bytes. The groups contain different stories.

| Reader | Start | 0–127 of 64 | 128–255 of 89 | 256–511 of 72 |
|---|---:|---:|---:|---:|
| Dense | 1461 | 64 → 63 | 88 → 86 | 65 → 65 |
| Dense | 1462 | 64 → 63 | 88 → 85 | 71 → 68 |
| Cycle | 1461 | 64 → 60 | 88 → 82 | 67 → 63 |
| Cycle | 1462 | 64 → 56 | 88 → 79 | 70 → 61 |
| Fixed | 1461 | 64 → 47 | 88 → 54 | 59 → 40 |
| Fixed | 1462 | 64 → 57 | 88 → 72 | 63 → 62 |
| Butterfly | 1461 | 64 → 64 | 88 → 84 | 69 → 64 |
| Butterfly | 1462 | 64 → 64 | 87 → 88 | 63 → 66 |
| Cycle256 | 1461 | 63 → 60 | 88 → 80 | 64 → 60 |
| Cycle256 | 1462 | 64 → 64 | 88 → 85 | 70 → 67 |
| Layer256 | 1461 | 64 → 61 | 89 → 82 | 68 → 66 |
| Layer256 | 1462 | 64 → 62 | 89 → 80 | 71 → 56 |
| Dense 512 | 1461 | 64 → 63 | 88 → 87 | 61 → 66 |
| Dense 512 | 1462 | 64 → 64 | 89 → 89 | 72 → 68 |

**One difficult pair accounted for 14 of Cycle’s 20 mistakes
on the first start and 14 of 29 on the second.** In all 14 stories
assigned Qiqy and Qumy, Cycle chose Qumy in both versions on both
starts. Seeing Qiqy first shifted the odds toward Qiqy in 14 and
13 stories respectively. It never changed the winner. Dense 512
solved eight and thirteen of those cases. For Giqy and Guxy, Cycle
solved thirteen and two. This explains why resampling whole pairs
leaves wide intervals. These are exploratory observations after
looking at the results. All pairs remain in the main comparison.
[Recount every spelling](../dev/channel_spelling_errors.py) with
`make spellings`.

Even the near cases show errors on invented names. On one start
Fixed lost 17 of 64 near cases. The new test still allows a guess
from spelling alone on one version. Requiring both versions rules
out a constant preference for the same name.

## Checks and limits

All 14 trained checkpoints passed hash and identity checks.
Both Dense 2,048 models cleared the nearby pilot. The scoring
controls gave all correct, all reversed and zero pairs for a
fixed preference. Suffix edits at every scored position on
the pilots left earlier predictions unchanged. A second input
construction reproduced all bytes. The 225th story was repeated
for batching and counted once. We rescored all choices with an
independent reduction and compared all earlier readers against
their original F168 scores. Maximum absolute difference was
2.03e-13 bits. No optimizer or closed examples were used.

This is a conditional choice between spellings. It cannot tell
whether the reader would write the name spontaneously. Only
one familiar pair was tested. Invented spellings may differ
in sound, letter frequencies and spelling plausibility. Accuracy
can fall even if an earlier name changes the odds in the
right direction. The viewer includes the signed margins.

## Reproduce

Use a fresh output directory and the F146 training cache, F166–F169
artifacts and original 4090. Inspect [admission](../tasks/00158-channel-transfer.json)
before the full test.

```sh
make test preflight
make run verify report page
make spellings
```

See the [driver](../dev/channel_transfer.py), [scorer](../dev/channel_names.py)
and [viewer](../dev/show_channel_transfer.py).
