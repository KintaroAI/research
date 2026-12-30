# F225 · Reopen the final layer of the trained Bridge reader

**Negative overall** · [Design](../tasks/00213-bridge-retry.md)
· [Code](../dev/bridge_retry.py) · [Tests](../dev/test_bridge_retry.py)
· [Independent audit](../dev/audit225.py) · Source `c0da5673` · `exp/00225`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00225/001_reopen/verified.json)

**Opening the trained window rescued 36 and 25 distant pairs
from zero. It also destroyed most of the medium answers.** On
these late prompts Bridge originally scored 125 and 121 medium
pairs. With the request it scored 27 and 25. Both distance
criteria failed.

## One change at inference

Freeze both [F214](../00214-bridge-long/README.md) Bridge models
after 100,000 updates. Use the [F221](../00221-name-place/README.md)
late stories and matched Dense controls with 6,144 preceding bytes.
Keep the 8,192-byte shape, distractors, FP32 and the RTX 3090.
Use individual checkpoints after both their regular and distance
checks. No additional training.

* **Base** uses the Key tournament and remote means in layers
  one to three and an exact block window in the last layer.
  The 513–640 keys in that window include the entire earlier
  name at every medium query and none at any far query.
* **Last4** computes the same window, then replaces just four
  final attention outputs before projection. Each now has access
  to every key and value through its current position. All other
  positions retain the native window.
* A caller identifies the query before the second spelling.
  This gives neither name, length nor address. We score only
  candidate letters, each conditioned on the preceding ones.
  **Dense** has its own trained weights. [F224](../00224-last-retry/README.md)
  tried the same intervention with Key in the last layer too.

## Paired answers

Both complete name preferences must follow the first mention when
it changes. Values show starts 1461 / 1462. Each gap has 128 pairs.
Medium has 256–511 intervening bytes and far at least 640. Costs
measure mean bits per complete name, lower being more probable.
Same and Different split by initial. Prior counts successes when
the added prefix contains a candidate.

| Gap | Policy | Pairs | Correct bits | Alternative bits | Same | Different | Prior |
|---|---|---:|---:|---:|---:|---:|---:|
| far | Dense | 107 / 105 | 4.92 / 4.85 | 12.86 / 12.76 | 29 / 27 of 35 | 78 / 78 of 93 | 63 / 62 of 78 |
| far | Base | 0 / 0 | 9.54 / 9.42 | 9.55 / 9.44 | 0 / 0 of 35 | 0 / 0 of 93 | 0 / 0 of 78 |
| far | Last4 | 36 / 25 | 8.75 / 9.11 | 10.61 / 10.81 | 3 / 1 of 35 | 33 / 24 of 93 | 14 / 14 of 78 |
| medium | Dense | 121 / 124 | 2.46 / 2.46 | 14.18 / 13.06 | 83 / 84 of 85 | 38 / 40 of 43 | 89 / 91 of 94 |
| medium | Base | 125 / 121 | 2.27 / 2.37 | 13.91 / 13.48 | 83 / 81 of 85 | 42 / 40 of 43 | 91 / 88 of 94 |
| medium | Last4 | 27 / 25 | 8.38 / 8.77 | 11.45 / 11.27 | 9 / 7 of 85 | 18 / 18 of 43 | 6 / 7 of 94 |

**Far recovery · negative.** Require 80% of the Dense count,
a positive lower bound over Base and a lower mean cost for the
correct spelling on both starts.
**Medium preservation · negative.** Require at most five
fewer pairs than Base on each start. This is a count tolerance.
The table shows individual changes as well.

Last4 minus each comparator, with 95% intervals from 5,000
shared whole-story draws. Gains are in percentage points.
Negative cost changes favor the named spelling.

| Start | Gap | Comparator | Shared | Gained | Lost | Gain [95%] | Correct change [95%] | Alternative change [95%] |
|---|---|---|---:|---:|---:|---|---|---|
| 1461 | far | Base | 0 | 36 | 0 | +28.12 [+20.31, +35.94] | -0.78 [-1.20, -0.38] | +1.06 [+0.61, +1.49] |
| 1461 | far | Dense | 34 | 2 | 73 | -55.47 [-64.06, -46.86] | +3.83 [+3.28, +4.37] | -2.25 [-2.84, -1.66] |
| 1461 | medium | Base | 26 | 1 | 99 | -76.56 [-83.59, -68.75] | +6.11 [+5.66, +6.55] | -2.47 [-3.13, -1.81] |
| 1461 | medium | Dense | 26 | 1 | 95 | -73.44 [-81.25, -65.62] | +5.91 [+5.46, +6.39] | -2.73 [-3.36, -2.10] |
| 1462 | far | Base | 0 | 25 | 0 | +19.53 [+13.28, +26.56] | -0.31 [-0.80, +0.15] | +1.37 [+0.86, +1.88] |
| 1462 | far | Dense | 22 | 3 | 83 | -62.50 [-71.09, -53.12] | +4.25 [+3.69, +4.83] | -1.95 [-2.57, -1.35] |
| 1462 | medium | Base | 25 | 0 | 96 | -75.00 [-82.03, -67.19] | +6.40 [+5.92, +6.87] | -2.21 [-2.78, -1.64] |
| 1462 | medium | Dense | 25 | 0 | 99 | -77.34 [-84.38, -69.53] | +6.32 [+5.80, +6.82] | -1.79 [-2.34, -1.23] |

Both far gains over Base have positive lower bounds. Mean
correct cost also fell on both starts, though the second
interval includes zero. The far counts needed to reach 86
and 84. Of the 36 and 25 wins, 33 and 24 involved different
initials. The intervention helped very few pairs that had to
be distinguished after the first character.

At medium distance the extra keys cost 99 and 96 previously
correct answers, with one and zero new wins. Mean correct
spelling cost rose by over six bits on each start. These are
large changes even with an explicit request, a fixed prompt
and identical lower layers. We changed many keys at once.
The comparison cannot locate the cause within that history.

A useful follow-up is to compute a **separate** remote answer
and bound its contribution to the existing local result. Compare
on the same mixture of gaps, with the distance hidden. Include
the original answer, direct replacement and unrelated remote
evidence as controls.

## Work and verification

Each 8K row uses 11,763,712 allocated attention
entries per head across four layers for Base, 11,796,480
for Last4 and 268,435,456 in the Dense rectangles.
Last4 adds four rectangles of length 8,192. With fixed width this
one request adds linear work to the O(n log n) reader. Full
access for every query would cost quadratic work. Storing all
four heads of raw last-layer FP32 K/V requires
16 MiB per input, compared with
1.25 MiB for a hypothetical 640-key cache.

Mean extra legal pairs per input, with unscored fourth reads
counted once per story before the four continuations.

| Gap | Legal | Used to score | Unscored queries /128 |
|---|---:|---:|---:|
| medium | 26,087.2 | 24,199.7 | 37 |
| far | 28,040.1 | 23,538.0 | 82 |

One synchronized scoring pass per policy and start. Peak allocated
memory includes resident models, inputs and buffers. These are
diagnostics of the test harness.

| Start | Policy | Seconds | Peak MiB |
|---|---|---:|---:|
| 1461 | Base | 6.49 | 1041.8 |
| 1461 | Last4 | 6.74 | 1041.8 |
| 1462 | Base | 6.51 | 1041.8 |
| 1462 | Last4 | 6.77 | 1041.8 |

Replayed the original Bridge checks from the 4090 on the 3090.
The largest mean absolute drift was 0 bits,
maximum individual drift 0 bits, with
0 paired flips across both gaps and starts.
Checked shifted Dense pilots, all projected tensors, untouched
outputs outside the request, direct FP64 sums, a parallel full
last layer and causal suffix edits. Reloaded both checkpoints,
checked the saved scores and audited decisions on CPU. Six focused
tests and the shared suite passed.

The query time is known. These reused development prompts measure
preference between supplied spellings. We have no evidence here
about discovering when to read, free generation, an 8K dependency,
ordinary text after a request or cached decoding speed. Closed
exam sealed. With the archived dependencies and F146 cache run

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight run verify audit
```
