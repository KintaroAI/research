# F226 · Keep the local prediction and mix in a full read

**Partial recovery test · negative. Full target · negative.**
[Plan](../tasks/00214-bridge-blend.md) · [Code and independent recount](../dev/bridge_blend.py)
· [Tests](../dev/test_bridge_blend.py) · Source `16884a06` · `exp/00226`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00226/001_blend/verified.json)

**A 10% contribution preserved most medium answers but recovered
only two and one far pairs.** It lowered the cost of the correct
far spelling on average. Neither improvement in paired answers
had a strictly positive lower bound. The mixture failed even
the reduced recovery target.

## One fixed share

Use [F225](../00225-bridge-retry/README.md) letter probabilities
from the same frozen Bridge models after 6,144 preceding bytes.
At each of four requested queries, mix the two next-byte distributions
after normalization. Base uses the trained window. Last4 accesses
all past keys at the final layer. In this comparison the original
past states and the candidate prefix are fixed. For example, when
the two reads give a letter probabilities 0.8 and 0.2, its mixed
probability at a 10% Last4 share is 0.74.

For a candidate name, add the log probabilities of each letter
under that mixture. Ignore the unused fourth query for three-letter
names. No mixing of logits, completed name scores or hidden states.
The same rule applies at both gaps and starts. Both complete
preferences must follow the earlier spelling when it changes.
Each gap has 128 stories with 256–511 or 640+ intervening bytes.

The primary share is **10%**. Show the other shares for sensitivity.
**Swap10** keeps Base fixed and gives Last4 the opposite first
mention from the same story. It keeps the candidate and already
supplied letters unchanged. Only the control requires a second
counterfactual prompt. Dense is the reference trained with full
attention. Values show starts 1461 / 1462.

| Reader | Medium | Far | Medium correct bits | Far correct bits | Medium other bits | Far other bits |
|---|---:|---:|---:|---:|---:|---:|
| Base | 125 / 121 | 0 / 0 | 2.270 / 2.373 | 9.537 / 9.417 | 13.914 / 13.478 | 9.553 / 9.435 |
| Mix01 | 125 / 121 | 0 / 0 | 2.287 / 2.385 | 9.439 / 9.328 | 12.925 / 12.486 | 9.492 / 9.380 |
| Mix10 | 121 / 119 | 2 / 1 | 2.456 / 2.535 | 8.988 / 8.949 | 11.466 / 11.156 | 9.244 / 9.158 |
| Mix50 | 90 / 67 | 14 / 14 | 3.507 / 3.605 | 8.317 / 8.431 | 10.299 / 10.077 | 9.120 / 9.114 |
| Last4 | 27 / 25 | 36 / 25 | 8.375 / 8.773 | 8.755 / 9.106 | 11.449 / 11.268 | 10.612 / 10.810 |
| Swap10 | 121 / 119 | 0 / 0 | 2.506 / 2.579 | 9.230 / 9.141 | 10.079 / 10.103 | 8.997 / 8.963 |
| Dense | 121 / 124 | 107 / 105 | 2.461 / 2.456 | 4.921 / 4.852 | 14.179 / 13.056 | 12.861 / 12.761 |

## What changed

Relative to Base on the same stories. Gains in percentage points,
cost changes in bits per complete name. Lower costs mean a
higher geometric mean probability of the spelling. Intervals
use 5,000 paired draws of whole stories. Other shares and all
comparisons with the damaged control are exploratory.

| Start | Gap | Reader | Shared | Gained | Lost | Gain [95%] | Correct cost change [95%] | Other cost change [95%] |
|---|---|---|---:|---:|---:|---|---|---|
| 1461 | medium | Mix01 | 125 | 0 | 0 | +0.000 [+0.000, +0.000] | +0.017 [+0.013, +0.020] | -0.989 [-1.156, -0.825] |
| 1461 | medium | Mix10 | 121 | 0 | 4 | -3.125 [-6.250, -0.781] | +0.186 [+0.156, +0.211] | -2.448 [-2.762, -2.129] |
| 1461 | medium | Mix50 | 90 | 0 | 35 | -27.344 [-35.156, -20.312] | +1.237 [+1.126, +1.341] | -3.615 [-4.087, -3.131] |
| 1461 | medium | Last4 | 26 | 1 | 99 | -76.562 [-84.375, -68.750] | +6.106 [+5.679, +6.551] | -2.465 [-3.126, -1.804] |
| 1461 | medium | Swap10 | 121 | 0 | 4 | -3.125 [-6.250, -0.781] | +0.236 [+0.208, +0.260] | -3.835 [-4.262, -3.409] |
| 1461 | medium | Dense | 120 | 1 | 5 | -3.125 [-7.031, +0.000] | +0.191 [-0.099, +0.495] | +0.265 [-0.193, +0.731] |
| 1461 | far | Mix01 | 0 | 0 | 0 | +0.000 [+0.000, +0.000] | -0.099 [-0.130, -0.071] | -0.061 [-0.088, -0.038] |
| 1461 | far | Mix10 | 0 | 2 | 0 | +1.562 [+0.000, +3.906] | -0.549 [-0.671, -0.436] | -0.309 [-0.412, -0.213] |
| 1461 | far | Mix50 | 0 | 14 | 0 | +10.938 [+6.250, +16.406] | -1.220 [-1.477, -0.965] | -0.433 [-0.671, -0.207] |
| 1461 | far | Last4 | 0 | 36 | 0 | +28.125 [+20.312, +35.938] | -0.783 [-1.207, -0.359] | +1.059 [+0.615, +1.511] |
| 1461 | far | Swap10 | 0 | 0 | 0 | +0.000 [+0.000, +0.000] | -0.307 [-0.410, -0.211] | -0.556 [-0.677, -0.443] |
| 1461 | far | Dense | 0 | 107 | 0 | +83.594 [+76.562, +89.844] | -4.616 [-5.143, -4.118] | +3.309 [+2.741, +3.915] |
| 1462 | medium | Mix01 | 121 | 0 | 0 | +0.000 [+0.000, +0.000] | +0.012 [+0.001, +0.019] | -0.992 [-1.171, -0.813] |
| 1462 | medium | Mix10 | 119 | 0 | 2 | -1.562 [-3.906, +0.000] | +0.162 [+0.106, +0.205] | -2.322 [-2.629, -2.017] |
| 1462 | medium | Mix50 | 67 | 0 | 54 | -42.188 [-50.781, -33.594] | +1.232 [+1.084, +1.363] | -3.401 [-3.814, -2.991] |
| 1462 | medium | Last4 | 25 | 0 | 96 | -75.000 [-82.031, -67.188] | +6.399 [+5.931, +6.877] | -2.210 [-2.772, -1.660] |
| 1462 | medium | Swap10 | 119 | 0 | 2 | -1.562 [-3.906, +0.000] | +0.205 [+0.150, +0.247] | -3.375 [-3.762, -2.990] |
| 1462 | medium | Dense | 119 | 5 | 2 | +2.344 [-1.562, +6.250] | +0.083 [-0.211, +0.389] | -0.422 [-0.843, +0.026] |
| 1462 | far | Mix01 | 0 | 0 | 0 | +0.000 [+0.000, +0.000] | -0.090 [-0.128, -0.058] | -0.055 [-0.081, -0.033] |
| 1462 | far | Mix10 | 0 | 1 | 0 | +0.781 [+0.000, +2.344] | -0.469 [-0.599, -0.349] | -0.277 [-0.389, -0.175] |
| 1462 | far | Mix50 | 0 | 14 | 0 | +10.938 [+6.250, +16.406] | -0.986 [-1.265, -0.722] | -0.321 [-0.579, -0.067] |
| 1462 | far | Last4 | 0 | 25 | 0 | +19.531 [+13.281, +26.562] | -0.311 [-0.774, +0.160] | +1.375 [+0.866, +1.891] |
| 1462 | far | Swap10 | 0 | 0 | 0 | +0.000 [+0.000, +0.000] | -0.276 [-0.389, -0.174] | -0.472 [-0.602, -0.354] |
| 1462 | far | Dense | 0 | 105 | 0 | +82.031 [+75.000, +88.281] | -4.565 [-5.064, -4.083] | +3.326 [+2.734, +3.982] |

Both goals allow at most five fewer medium pairs than Base per
start. Both require a positive lower bound on far gains versus
Base and a lower mean cost for the correct far spelling. The
partial goal requires half the Last4 count, at least 18 and 13
far pairs. The original goal requires 80% of Dense, at least 86
and 84. A missed condition on either start fails the test.

The 10% mixture lost four and two medium wins, within tolerance.
Far correct cost fell by 0.549 and 0.469 bits. Competing spellings
also got cheaper. Even Swap10 reduced the mean cost of the correct
far spelling while getting zero paired answers. Improved average
probability alone cannot tell us if the model followed the name.

The 50% mixture had the lowest mean correct far cost among
the tested mixtures and endpoints. It got 14 far pairs on both
starts while medium fell to 90 and 67. No tested fixed share
satisfied both goals. Preserving the high-quality local answer
and identifying which remote evidence to trust remain distinct
problems.

## What this measures

This was an inexpensive CPU calculation on saved teacher-forced
log probabilities. It used no new model evaluations. A deployed
reader would need the Base window, raw K/V for Last4 and a
second final projection, feed-forward block and normalized
vocabulary output on those queries. Both outputs can share
earlier layers. The experiment says nothing about speed, finding
a question automatically, ordinary prose or free generation.
The share and thresholds were fixed for this study after seeing
F225. These are the same open stories. No closed exam.

Reran the F225 audit, verified the requested positions, letter
array hashes, padding, endpoints and a hand calculation. Checked
the log-space mixture against direct probability arithmetic and
independently recounted decisions and intervals. Five synthetic
tests and the shared suite passed. Use the F146 cache and the
archived F225 dependencies from this directory.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight run verify
```
