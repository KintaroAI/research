# F154 · A smaller rate sustained only Cross

**Negative · 29 December 2026** · [Plan](../tasks/00142-story-small-rate.md) · [Curves and every continuation](/home/user/data/research/llm-fundamentals/exp_00154/001_stories/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00154/001_stories/verified.json)

**Cross reached 0.94129 bits per byte and 79.39% next-byte accuracy
on held-out TinyStories.** This is the first grouped reader in this
series to stay healthy for 100,000 steps. Its generated text contains
recognizable phrases but quickly loses track of the story.

The full Transformer failed the stability rule at 30k and finished
worse than the bigram. That prevents a competitive quality claim.
We finished the first pair and stopped before the second start or
any optional controls. [F152](../00152-story-name/README.md) stopped
before its name pilot.

## One change from F149

Scale every learning rate by 0.4. Keep peak 0.00012 after the
1,000-step ramp through 70,000, then decay to 0.000012. Preserve
the same start 1461, AdamW optimizer, initializations, reshuffling,
data exclusions, precision and CUDA graph as [F149](../00149-story-rate/README.md).
Every fit saw 1,638,400,000 targets in batches of eight 2,048-byte
rows on one 4090. Both readers use width 256 and four layers.
Dense uses 3,215,872 parameters and full attention. Cross uses
1,643,008 with grouped projections and causal summaries of older
blocks. Its attention work scales as T log T at fixed width.

Each cell below is validation bits per byte over 524,288 targets.
Lower is better. Both passed the bigram gate at 10k. Regression by
0.50 or more from a score at or below 1.50 counts as collapse even
if a later checkpoint recovers.

| Start 1461 | 6k | 10k | 20k | 30k | 40k | 50k | 60k | 70k | 80k | 90k | 100k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1.881 | 1.407 | 1.492 | 4.465 | 1.568 | 3.177 | 2.762 | 4.161 | 4.264 | 3.613 | 3.678 |
| Cross | 1.486 | 1.300 | 1.140 | 1.079 | 1.078 | 1.084 | 1.065 | 1.023 | 0.991 | 0.958 | 0.942 |

Dense broke down earlier than at the higher rate. Cross moved in
the other direction. A smaller sum of scheduled rates failed as
a predictor of safety. The largest recorded gradient norm was
327,454 on Dense and 23.89 on Cross.

## Matched results

| Budget | Reader | Updates | Seconds | Loss | Block start | Top byte | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 360 seconds | Dense | 46,100 | 360.34 | 2.38980 | 2.39586 | 50.27% | — |
| 360 seconds | Cross | 39,900 | 360.30 | 1.07384 | 1.12673 | 76.51% | — |
| Same data | Dense | 100,000 | 781.83 | 3.67653 | 3.69861 | 28.31% | 2,339 |
| Same data | Cross | 100,000 | 903.02 | 0.94129 | 0.99084 | 79.39% | 2,467 |

* At six minutes, Cross minus Dense -1.31596 [-1.31816, -1.31369].
* At 100k, Cross minus Dense -2.73524 [-2.73855, -2.73189].

Report loss and accuracy use the same 8,388,608 targets. The block
start column covers the first 16 positions of each 128-byte block.
Intervals resample 128 consecutive blocks of 65,536 held bytes with
replacement 2,000 times (seed 146). They measure story variation for
fixed fits. The differences include a failed reference. One pair
cannot estimate how often either model would train successfully.

Cross needed 15.5% more training time here. The clock includes
device gathers, updates and synchronization every 100 steps. It
excludes evaluation, graph setup and checkpointing. Peak allocation
includes resident data. Erasing remote summaries raised Cross loss
from 0.94129 to 0.94226, a small change of +0.00097. This is below
the required 0.005. A retrained Local comparison was also unavailable.

## Attention diagnostic

As in [F149](../00149-story-rate/README.md), use the last query
of each 128-byte block over eight fixed validation rows and four
heads. Count how many out of 512 give over 99.9% weight to one
position. These are descriptions of the saved checkpoints.

| Reader | Updates | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|---:|
| Dense | 7,700 | 0 | 57 | 0 | 0 |
| Dense | 15,400 | 0 | 186 | 0 | 0 |
| Dense | 23,100 | 343 | 370 | 0 | 1 |
| Dense | 30,800 | 472 | 230 | 0 | 0 |
| Dense | 38,400 | 480 | 352 | 0 | 1 |
| Dense | 46,100 | 508 | 281 | 298 | 0 |
| Dense | 100,000 | 511 | 496 | 123 | 0 |
| Cross | 6,700 | 0 | 0 | 0 | 0 |
| Cross | 13,300 | 0 | 0 | 1 | 0 |
| Cross | 20,000 | 0 | 0 | 2 | 0 |
| Cross | 26,600 | 0 | 0 | 2 | 0 |
| Cross | 33,300 | 0 | 0 | 2 | 0 |
| Cross | 39,900 | 0 | 0 | 2 | 0 |
| Cross | 100,000 | 0 | 254 | 0 | 0 |

Large counts across multiple layers accompanied Dense failure.
Cross shows why a count from one layer is insufficient to diagnose
failure. At 100k it gave nearly all its weight to one position on
254 of 512 layer-two queries, yet it scored its best validation
loss then. See [the attention counts and entropies](/home/user/data/research/llm-fundamentals/exp_00154/001_stories/layers.json).

## What the samples say

All eight Dense continuations dissolved into fragments of words.
Cross generated recognizable names and dialogue. Six of eight
reached the double newline. In the first example Sue visits Tim
but the ending switches to Lily. The second supplies a tree to
look under and drops the lost ball. The apple prompt moves to
a teacher giving juice to soldiers. The bird that could not fly
flies down with no explanation. The box appears repeatedly and
the characters change. The short rain example adds Sue and ends
almost immediately. The dog story loses track of its actors.
Sam's attempt to help becomes a scene about Lily and her mother.
There is little sustained consistency in these eight examples.

Use the linked viewer to compare every pair. All prompts, sampling
seeds and stopping rules come from [F146](../tasks/00134-story-depth.md).
Temperature 0.8, at most 720 new bytes, no rerolls. Every sampled
byte matched a second parallel decode at the same random draws.
Maximum absolute FP64 logit difference was below 1.6 × 10⁻¹⁰.
These examples illustrate specific errors. They do not measure
agreement with human judges.

## Verification and reproduction

All 12 setup checks passed. Every scheduled rate matched a second
calculation. The maximum eight-step difference from eager execution
was 0.0584% of parameter movement. The independent verifier rebuilt
the splits, checked causality and rescored the matched clock and
final checkpoints. The closed exam stayed sealed.

From this directory use a new output folder, the open TinyStories
JSON files, the archived F149 run and the topic PyTorch environment.

```sh
export OUT=/tmp/new-f154/001_stories CACHE=/tmp/new-f154/streams
export CUDA_VISIBLE_DEVICES=1
make -C ../dev test_all
make preflight
make run FITS="Dense-1461 Cross-1461"
make verify attention sample page
make -C ../00149-story-rate layers
make -C ../dev test_all
```

The [runner](../dev/story_small_rate.py) rejects a second start
after an unstable pair. This stop worked as intended. Compare
the [normalized readers](../00156-story-normalized/README.md) at
the higher F149 rate for a controlled test of attention scaling.
