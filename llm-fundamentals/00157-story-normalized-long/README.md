# F157 · Faster 8,192-byte training with an accuracy tradeoff

**Negative · 29 December 2026** · [Plan](../tasks/00145-story-normalized-long.md) · [Curves and samples](/home/user/data/research/llm-fundamentals/exp_00157/001_stories/comparison.html) · [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00157/001_stories/verified.json)

**Cross trained 1.42× as fast on both starts and led at six minutes.
Dense finished ahead at equal data.** The final gaps were +0.08444
and +0.04931 bits per byte. The second met the +0.05 margin by
less than 0.001. Its upper interval limit was 0.04996. The first
missed by a wide margin. We required both starts to clear the
fixed-data and fixed-time checks, so the combined test failed.

The [4090 timing control](../00159-normalized-cost/README.md)
attributes the step savings to pooling. The grouped projections
were more expensive in that benchmark. [F161](../00161-tree-long/README.md)
tests a reader with full projections and the same pooled history.

## What the speed ratio measures

Train a four-layer byte model of width 256 from scratch on the open
TinyStories corpus. Each start uses the same order for both models,
with 100,000 updates of 2 × 8,192 targets. Every training position
occurs once. Dense (3,215,872 parameters) uses full channels and
causal attention over every earlier byte. Cross (1,643,008) exchanges
channel groups between layers and attends to the current and preceding
128-byte blocks plus averages for increasingly large earlier ranges.
It still receives every target. Cross's work for processing T positions
scales as T log T at fixed width. This experiment changes two design
choices together. See [F156](../00156-story-normalized/README.md)
for the shorter factorial comparison.

Use the [F151 scaling](../00151-qk-scale/README.md) before pooling
at every layer. Normalize each query and key to unit RMS in FP32
with epsilon 10⁻⁶. Values and masked positions stay unchanged.
Use BF16 Flash attention, F149 AdamW and graph replay on one RTX 3090.
Ramp to 0.0003 in 1,000 steps, hold to 70k and anneal to 0.00003.
The different GPU, row boundaries, shuffle and length prevent a
controlled comparison against the absolute times or losses at 2,048.

## All 1,638,400,000 training targets

Loss is held-out bits per byte over 8,388,608 targets. Lower is
better. Accuracy is the fraction of exact next-byte hits. Block
start covers the first 16 queries of each 128-byte block. Erasure
cost is the increase in loss from replacing older summaries with
zeros. Peak allocation includes the resident training stream.
Speed is training targets per second relative to the full model on
the same start. Timings include data staging on device and optimizer
work, synchronized every 100 updates. They exclude disk, graph
capture, evaluation and generation.

| Reader | Loss | Accuracy | Block start | Seconds | Speed | Peak MiB | Erasure cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-1461 | 0.76503 | 83.06% | 0.77900 | 3,408.1 | 1.000× | 2,473 | — |
| Cross-1461 | 0.84947 | 81.31% | 0.88794 | 2,401.0 | 1.419× | 2,593 | +0.01036 |
| Dense-1462 | 0.75654 | 83.24% | 0.77053 | 3,415.2 | 1.000× | 2,497 | — |
| Cross-1462 | 0.80584 | 82.21% | 0.84123 | 2,402.1 | 1.422× | 2,569 | +0.00035 |

**The dependence on older text varied by start.** Removing the
pooled keys and values increased loss by 0.01036 on 1461 and
only 0.00035 on 1462. Zeroing them changes their attention scores
as well. [F160](../00160-summary-content/README.md) tests whether
unrelated summaries of the same positions have the same effect.
Multiple short stories share one row. No result here establishes
recall of an individual fact 8,192 bytes back.

## Equal time before learning rate decay

Use the latest jointly eligible minute through six with an allowed
overshoot of four seconds. The original tighter rule allows two.
**Both tolerances selected the same six-minute checkpoints.**
Cross processed about 41% more examples by this time. This matters
for an early screen, but the comparison is too early to describe
the whole curve.

| Reader | Clock | Updates | Seconds | Loss | Block start | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Dense-1461 | clock | 10,600 | 360.98 | 1.37349 | 1.38946 | 70.41% |
| Cross-1461 | clock | 15,000 | 360.21 | 1.27785 | 1.41714 | 72.29% |
| Dense-1462 | clock | 10,600 | 361.81 | 1.39213 | 1.40923 | 70.00% |
| Cross-1462 | clock | 15,000 | 360.40 | 1.20536 | 1.35293 | 73.90% |

## Paired differences

Positive gaps favor Dense. Each interval resamples 128 consecutive
blocks of 65,536 held bytes with replacement 2,000 times, seed 146.
These are intervals over the held text for fixed model weights.
They do not represent uncertainty between training starts.

| Start | Difference | Budget | Gap | 95% interval |
|---|---:|---:|---:|---:|
| 1461 | Cross minus Dense | final | +0.08444 | [+0.08378, +0.08510] |
| 1461 | Cross minus Dense | clock | -0.09564 | [-0.09658, -0.09474] |
| 1462 | Cross minus Dense | final | +0.04931 | [+0.04866, +0.04996] |
| 1462 | Cross minus Dense | clock | -0.18677 | [-0.18811, -0.18545] |

## Time to recorded validation levels

Seconds at the first measured validation score at or below each
level. The first level was planned and the others are descriptive.
We check at steps 500, 1,200, 3,000 and 6,000 and then every
10,000 steps. No interpolation. A dash means never observed.

| Reader | ≤1.5 | ≤1.0 | ≤0.9 | ≤0.8 |
|---|---:|---:|---:|---:|
| Dense-1461 | 340.5 | 1,020.8 | 1,702.5 | 3,066.5 |
| Cross-1461 | 240.2 | 1,200.5 | 2,161.1 | — |
| Dense-1462 | 341.3 | 1,024.9 | 1,711.1 | 3,073.9 |
| Cross-1462 | 240.2 | 961.4 | 1,921.9 | — |

The advantage at six minutes did not persist at every quality
threshold. The first Dense reader reached 0.84571 validation
bits/byte at 70k, roughly the time its Cross partner finished
at 0.84945. On the second start these numbers were 0.83784 and
0.80607, favoring Cross. This comparison is descriptive. At 70k
Dense had just entered the decay part of its schedule, while Cross
had completed it. A fixed-time training comparison with schedules
designed to end at that time remains open.

## Did the stories make sense?

A fresh model reviewer read all 16 pairs without the readers,
training seeds or context size identified. Each row covers eight
fixed prompts at temperature 0.8. Each sample stops at a double
newline or 720 new bytes. Repeated eight means an exact sequence of
eight words occurred twice in the same continuation.

| Reader | Followed prompt | Fluent | Consistent | Stalling loop | End delimiter | Repeated eight |
|---|---:|---:|---:|---:|---:|---:|
| Dense-1461 | 6 | 0 | 0 | 3 | 7 | 0 |
| Cross-1461 | 4 | 1 | 0 | 2 | 7 | 0 |
| Dense-1462 | 2 | 1 | 0 | 2 | 4 | 0 |
| Cross-1462 | 4 | 2 | 0 | 0 | 5 | 0 |

**None of the 32 continuations sustained a consistent sequence
by this review.** On the missing red ball prompt all four looked
under a tree. The first Dense sample switched to a balloon,
the other introduced cubes and a bracelet. The first Cross
sample found pieces of people. The second kept Mia but brought
in a car. All four lost the thread of Tom giving away one of
his two apples. The lack of literal eight-word repetitions missed
the shorter loops. These are illustrative judgments from one
model over a small set of prompts. They cannot rank overall
storytelling quality or establish that long contexts caused this.

[Original masked pairs](/home/user/data/research/llm-fundamentals/exp_00157/001_stories/review/blind.json) · [Notes](/home/user/data/research/llm-fundamentals/exp_00157/001_stories/review/ratings.json) · [Key and totals](/home/user/data/research/llm-fundamentals/exp_00157/001_stories/review/summary.json)

## Verification and reproduction

Train Dense then Cross on start 1461 and reverse the order on 1462.
The first pair stayed stable. Total wall time of 5,896 seconds
plus 5% (6,191 seconds) fit the 7,128 seconds then remaining
before the second-pair cutoff. All 20 admission checks passed.
The setup compared direct attention with both normalized models
at native length, checked the cached decoder on real data and
verified intervention and causality through byte 8,191. FP64
differences were below 1.1 × 10⁻¹⁴ at setup. Every saved checkpoint used in the decision was recovered and
scored again. Maximum logit discrepancy for the final readers against
explicit FP64 attention was 4.23 × 10⁻¹³.

**Verification change after training.** The original independent
audit failed on 278 of the first 16,384 predictions. It rearranged
the same logits into a class-strided FP32 reduction. The largest
absolute error in that batch was 0.00000739 nats. We kept the
[failed check](/home/user/data/research/llm-fundamentals/exp_00157/stride.log)
and the same tolerances. The [new verifier](../dev/story_precise.py)
uses FP64 cross entropy for the reported scores. It also compares
both this and the actual contiguous FP32 training calculation
against direct FP64 log-sum-exp on **every** prediction.

Across 85,983,232 readouts including repeated evaluations, the
strided diagnostic missed tolerance 1,097,056 times. Maximum
absolute errors for the training calculation and FP64 cross
entropy were 0.00000182 and 1.82 × 10⁻¹⁴ nats. Both passed.
The largest change in aggregate loss from the saved evaluations
was under 1.55 × 10⁻⁸ bits per byte. We changed no weights, data
or success criteria. The failed audit interrupted sampling after
two readers. We restarted with all original random draws. Both
completed readers reproduced their stop counts and maximum logit
errors. [Error measurements](/home/user/data/research/llm-fundamentals/exp_00157/001_stories/readout.json).

From this directory use a fresh output and scratch space, the topic
environment, local open TinyStories JSON and archived F148, F149
and F151 as in the [Makefile](Makefile). Verify admission before
training. Use the [masked review procedure](../dev/STORY_REVIEW.md)
for samples. The closed exam stayed sealed.

```sh
export OUT=/tmp/rebuild-f157/001_stories CACHE=/tmp/rebuild-f157/streams
export CUDA_VISIBLE_DEVICES=0
make -C ../dev test_all
make preflight
make run FITS="Dense-1461 Cross-1461"
make run FITS="Cross-1462 Dense-1462"
make sample verify page
../dev/venv/bin/python -B ../dev/story_budget.py "$OUT"
make -C ../dev test_all
```
