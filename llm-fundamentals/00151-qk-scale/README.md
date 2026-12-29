# F151 · Can bounding attention scores prevent high-rate failure?

**Verified · 29 December 2026** · Run revision `ed3a6d65` · [Plan](../tasks/00139-qk-scale.md) · [Model](../dev/qk_scale_model.py) · [Training](../dev/qk_scale.py) · [Viewer](../dev/qk_scale_page.py) · [Makefile](Makefile)

**Both readers kept learning at 0.0015 when we normalized queries
and keys.** Plain Dense and Cross collapsed on this start. Normalized
Dense finished at 0.84477 report bits/byte, Cross at 0.96283.
Normalization added 35.3% and 33.1% to update time respectively.
Both passed the requirements for a longer trial. Cross still trailed
Dense by 0.11806 bits/byte.

[Compare learning, attention and gradients](/home/user/data/research/llm-fundamentals/exp_00151/001_scale/comparison.html) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00151/001_scale/verified.json) · [Training log](/home/user/data/research/llm-fundamentals/exp_00151/train.log)

## What changed

[F148](../00148-rate-check/README.md) found the same high-rate failure
with and without graph replay. Test the [F146 proposal](../00146-story-depth/stability.md)
directly. Apply the following map independently to each 64-component
query and key, per head, token and layer.

```
z = x / sqrt(mean(x²) + 0.000001)
score = dot(z_query, z_key) / 8
```

Compute the map in FP32 and cast to BF16 before attention and before
averaging older keys in Cross. Leave values unchanged. Each vector's
length is at most eight in exact arithmetic. A mean of keys inherits
that bound. The absolute dot product divided by eight is therefore
at most eight before rounding. The added work is linear in sequence
length at fixed width. No weights are added.

[Henry et al.](https://aclanthology.org/2020.findings-emnlp.379/)
normalized each vector's direction and learned a scale. Here the scale
is fixed. [Wortsman et al.](https://arxiv.org/abs/2309.14322) studied
attention score growth at high rates in small Transformers.
[Zhai et al.](https://proceedings.mlr.press/v202/zhai23a.html)
tracked the relationship between entropy and instability. Those
studies motivated the intervention and measurements.

## Quality at matched exposure

Each validation column scores the same 524,288 target bytes. The
last two columns use 8,388,608 separate report targets at 20,000
updates. Lower bits per byte and higher top-one byte accuracy are
better. RMS denotes normalization.

| Reader | 6,000 | 10,000 | 15,400 | 20,000 | Report | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Dense, archived | 0.92489 | 0.86164 | 3.84783 | 4.14627 | 4.14630 | 22.14% |
| Dense + RMS | 0.98240 | 0.90854 | 0.86398 | 0.84258 | 0.84477 | 81.35% |
| Cross | 1.11692 | 2.06949 | 3.41723 | 3.54786 | 3.54563 | 28.90% |
| Cross + RMS | 1.12668 | 1.04055 | 0.98566 | 0.96350 | 0.96283 | 78.89% |

Plain Dense first lost at least half a bit from a best at or below
1.5 at 15,400 updates. Cross did so at 10,000.
At 20,000 the losses were 3.28462 and 2.43094 above their respective
bests. The normalized models scored below 1.5 on both sets and
improved at every sampled validation check. Neither exceeded the
0.10 regression limit from 6,000 onward. Their last validation losses
beat the plain readers' bests by 0.01906 and 0.15342. The planned
rescue criterion allowed up to 0.05 worse.

**A lower rate remains a strong control.** On the same start, F148
plain Dense at 0.0003 with graph replay reached 0.84221 report
bits/byte, slightly better than normalized Dense at 0.0015.
We have no matched low-rate Cross fit here. Test fresh starts at
both rates and compare quality at equal time before choosing a
default. This one start cannot establish a general failure rate or
a speed advantage at equal quality.

## What happened to attention?

At the last query in each of 16 blocks on eight fixed validation
rows, inspect all four first-layer heads in FP64. Count a distribution
as saturated when a single key gets more than 99.9% of its mass.
The denominator is 512 at every checkpoint. Entropy averages those
distributions in bits. The peak is the largest 100-update mean
gradient norm before clipping.

| Reader | Saturated at 10,000 | At 15,400 | At 20,000 | Final entropy | Peak norm |
|---|---:|---:|---:|---:|---:|
| Dense, archived | 0 | 512 | 507 | 0.0023 | 1,069.92 |
| Dense + RMS | 0 | 0 | 0 | 8.7838 | 2.88 |
| Cross | 122 | 191 | 229 | 2.9375 | 295.61 |
| Cross + RMS | 0 | 0 | 0 | 6.8409 | 2.70 |

The normalized models had zero saturated distributions at all ten
checks, within the five allowed from 6,000 onward. At the end, plain
Dense query/key RMS reached 312/287 and Cross reached 99/103.
The normalized values were within 0.00003 of one.
The probe covers just one layer, a subset of queries and saved
weights. Cross has fewer keys and includes empty slots. Compare
changes within a reader. A lack of saturation alone cannot establish
quality. Normalization also changes gradients and the relative
weight of tokens, so this result leaves the causal pathway open.

## Update cost on one RTX 3090

[Fresh measurements](/home/user/data/research/llm-fundamentals/exp_00151/001_scale/timing.json)
for all four readers. Each median uses 15 synchronized samples of
16 updates, five per shuffled round after eight warmups. Include
device gathering, rates, forward, backward, clipping and AdamW. Omit
graph setup and evaluation. The three ratios divide normalized
by plain median update time within each round.

| Reader | Median ms | Round ratios | Peak allocated MiB | Fit seconds |
|---|---:|---|---:|---:|
| Dense | 16.30 | — | 2,518 | Unrecorded |
| Dense + RMS | 22.05 | 1.356, 1.356, 1.347 | 2,623 | 444.79 |
| Cross | 17.68 | — | 2,604 | 356.61 |
| Cross + RMS | 23.53 | 1.335, 1.329, 1.329 | 2,702 | 472.91 |

Fit seconds sum synchronized groups of 100 updates in the three
new runs. Use the fresh timings for all cost ratios. Peak allocations
include the device corpus and grew in later rounds for the same
reader, so their differences cannot isolate the cost of normalization.

## Controls, review and reproduction

Reuse [F143](../00143-crossed/README.md) Dense and Cross with
[F144](../00144-graph/README.md) graph replay. Start at seed 1461
from the same weights within each architecture. Use the first
20,000 batches from F146's permutation of 800,000 TinyStories rows.
At 8 × 2,048 this gives 327,680,000 target bytes per fit. Keep
BF16 Flash attention, FP32 weights and fused AdamW, clipping at
one with betas 0.9 and 0.95, decay 0.05, 1,000 updates of linear
warmup then a constant rate of 0.0015. F148 graph-high is a
historical control, reusing the exact checkpoint sequence on this
device. The only fresh full fits are Cross, Dense + RMS and Cross + RMS.

[All 36 admission checks passed](/home/user/data/research/llm-fundamentals/exp_00151/001_scale/setup.json).
Cache hashes and byte shifts matched. The scorer accepted every
oracle and rejected every rotated byte. Twelve future edits left
earlier logits unchanged. Parameter differences after eight updates
were under 0.072% of eager movement against a 2% limit. On one actual
validation row the explicit FP64 reference matched all logits within
7e-15 and all 48 nonzero layerwise Q/K/V gradients within 5e-15
relative error. BF16 components differed by at most 0.015625 from
the rounded reference, below 0.03125 allowed. No value changed.
Scaling raw queries and keys by 100 produced legal self scores
above 10,000 in magnitude in each layer. After normalization the
computed score bounds stayed below 8.037 against an 8.2 limit.

The [self-review](../dev/qk_scale_verify.py) checked all 40 saved
checkpoints against independent byte scoring and the
[F146 attention diagnostic](../dev/story_attention.py). It reused
the reader for BF16 inference. Explicit attention vectors agreed
within 1.2e-12 in FP64, and the separate F143 reference matched
final CPU logits on one window within 2.3e-11. Topic tests passed
before and after. [Audit log](/home/user/data/research/llm-fundamentals/exp_00151/verify.log)
and [commands](/home/user/data/research/llm-fundamentals/exp_00151/study.sh).

Run from this directory with PyTorch 2.10.0+cu128 and GPU 0 in PCI order.
Export `OUT` as a fresh local directory, `CACHE` as F146's read-only
cache and `BASE` as [the F148 archive](/home/user/data/research/llm-fundamentals/exp_00148/001_rate/).
Run `make preflight` and check [admission](../tasks/00139-qk-scale.json)
before `make run verify page`. Compare the archived
[content hashes](/home/user/data/research/llm-fundamentals/exp_00151/results.sha256). All [37 files matched](/home/user/data/research/llm-fundamentals/exp_00151/archived.log).
Reduced precision can yield different trajectories.
