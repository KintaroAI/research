# F164 · Which layers need full attention in a frozen reader?

**Negative · 29 December 2026** · [Plan](../tasks/00152-sparse-layers.md) · [Try all 16 patterns](/home/user/data/research/llm-fundamentals/exp_00164/001_layers/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00164/001_layers/verified.json)

**No single full layer recovered ordinary prediction.** Keeping just
layer one full helped most among the four single-layer choices, yet
cost 0.14712 and 0.12106 bits per byte. Both frozen readers needed
three full layers to meet our loss and recall thresholds. Restricting
only layer three cost the least. All 16 patterns retained at least
94% of the full reader’s medium-distance name count on both starts.
Good retrieval alone would have hidden the damage.

## What changed

Use the two frozen [F156](../00156-story-normalized/README.md) Dense
readers at a context of 2,048 bytes. Read each pattern left to right
from the first to the fourth layer. **F** keeps all earlier positions
and the current one. **C** uses the [F162](../00162-name-landmarks/README.md)
Capitals rule. Read the causal part of the current block and previous block in
detail, plus 16 exact keys and values per older range of 1, 2, 4, …
blocks. Give priority to each ASCII capital and the next three bytes,
breaking ties with one fixed permutation. All restricted layers see
the same positions. Keep every parameter, projection and position
unchanged. No further training.

The primary question was whether the **same one full layer** on
both starts could keep ordinary validation loss within +0.05 bits
per byte of FFFF and retain at least 75% of its name count at
256–511 intervening bytes. This is a count ratio. Correct pairs
can differ between readers. We also checked all other patterns
descriptively. Every pattern containing an F still has quadratic
attention. No per-pattern speed measurements were made.

## Results

Loss uses 524,288 ordinary validation targets. Δ is the increase
relative to FFFF for that start. Names gives **256–511 / 640+**
counts, each out of 128. Each pair changes a character’s name in an
earlier passage. Credit requires preferring the matching name in
both versions at the next mention. Bold patterns met both thresholds
on both starts. Only the shorter gap enters the decision.

| Layers | 1461 loss | Δ | Names | 1462 loss | Δ | Names |
|---|---:|---:|---:|---:|---:|---:|
| **FFFF** | 0.70390 | +0.00000 | 107 / 52 | 0.69878 | +0.00000 | 116 / 63 |
| FFFC | 0.75802 | +0.05412 | 107 / 65 | 0.75411 | +0.05534 | 111 / 69 |
| **FFCF** | 0.71866 | +0.01476 | 107 / 52 | 0.71238 | +0.01360 | 114 / 66 |
| FFCC | 0.77531 | +0.07141 | 106 / 62 | 0.76983 | +0.07105 | 109 / 72 |
| **FCFF** | 0.75153 | +0.04763 | 108 / 64 | 0.72275 | +0.02398 | 113 / 69 |
| FCFC | 0.81495 | +0.11105 | 109 / 73 | 0.78479 | +0.08602 | 110 / 75 |
| FCCF | 0.77769 | +0.07378 | 108 / 68 | 0.74994 | +0.05116 | 113 / 67 |
| FCCC | 0.85102 | +0.14712 | 109 / 71 | 0.81983 | +0.12106 | 109 / 74 |
| CFFF | 0.86894 | +0.16503 | 104 / 49 | 2.64012 | +1.94135 | 110 / 21 |
| CFFC | 0.93136 | +0.22746 | 102 / 62 | 2.72610 | +2.02732 | 108 / 24 |
| CFCF | 0.87359 | +0.16969 | 104 / 52 | 2.54691 | +1.84814 | 109 / 18 |
| CFCC | 0.93689 | +0.23299 | 102 / 62 | 2.62433 | +1.92555 | 110 / 23 |
| CCFF | 0.97338 | +0.26948 | 105 / 62 | 1.92764 | +1.22886 | 112 / 35 |
| CCFC | 1.05194 | +0.34803 | 105 / 68 | 2.02732 | +1.32854 | 111 / 40 |
| CCCF | 1.02879 | +0.32489 | 106 / 59 | 1.82534 | +1.12657 | 111 / 32 |
| CCCC | 1.11640 | +0.41250 | 106 / 68 | 1.92370 | +1.22492 | 112 / 42 |

With all other layers full, restricting layer three cost 0.01476
and 0.01360. Layer two also passed, with little room on start 1461.
Restricting both together missed on both starts, including a narrow
miss at +0.05116. Restricting only layer four missed by about
0.005 on each. The contrast between starts is greatest when
restricting the first layer alone among the one-restriction tests.
Loss rose by 0.16503 and 1.94135, even as medium-distance counts
were 104 and 110. The longer gap shows more variation, especially
on start 1462.

## How much does each restriction hurt?

Change one layer from F to C for each of the eight settings of the
others. Positive values mean higher loss. The range gives the
smallest and largest effects across those settings.

| Restricted layer | 1461 mean | 1461 range | 1462 mean | 1462 range |
|---|---:|---:|---:|---:|
| 1 | +0.20377 | +0.15493 to +0.26538 | +1.52863 | +1.07540 to +1.97198 |
| 2 | +0.09988 | +0.04763 to +0.17951 | -0.33641 | -0.72157 to +0.05000 |
| 3 | +0.02804 | +0.00465 to +0.06446 | -0.03867 | -0.10362 to +0.03504 |
| 4 | +0.06743 | +0.05412 to +0.08761 | +0.07577 | +0.05534 to +0.09968 |

Restricting the first layer hurt in every combination. Other effects
depend on which layers remain full. On start 1462, changing FFFF to
FCFF cost 0.02398. With layer one already restricted, the same change
from CFFF to CCFF **reduced** loss by 0.71248. In a descriptive check
of the saved rows, CCFF beat CFFF on 256/256 validation rows for
1462 and lost on 255/256 for 1461. A negative average for layer two
therefore does not justify restricting it in a healthy model.

This open diagnostic repeatedly uses the same stories and two starts.
The capital rule favors this particular name task. It tests how a
trained full model reacts to changed inputs. It cannot establish which
layers a model trained with sparse attention from the beginning needs.
Next, test a few exact keys **alongside** pooled history in a reader
trained that way. Require equal-budget random keys, ordinary loss,
paired names and measured cost.

## Verification and reproduction

All 32 model and pattern combinations passed 32/32 nearby controls.
The maximum logit error against independent explicit FP64 attention
was 1.30 × 10⁻¹³. Future edits caused zero measured change. Two
independent name scorers agreed within 5.89 × 10⁻¹⁴ on the pilots,
then within 10⁻⁸ on all main scores. For every validation target the
FP32 cross entropy agreed with direct FP64 log-sum-exp at the planned
tolerance. Maximum absolute difference was 1.92 × 10⁻⁶. Readback
recomputed name scores and averaged saved validation rows, recovering
both F162 endpoint counts and losses. Setup, scoring and verification
took 217.1 seconds on the RTX 3090, inside the ten-minute budget.
The closed exam stayed sealed.

Use the topic environment and F146 cache with the verified F156,
F158 and F162 outputs. Choose an empty output directory.

```sh
export OUT=/tmp/rebuild-f164/001_layers CUDA_VISIBLE_DEVICES=0
make -C ../dev test_all
make test preflight
make run verify
make -C ../dev test_all
make page
```

[Scorer and checks](../dev/sparse_layers.py) · [Reference](../dev/landmark_reference.py) · [Tests](../dev/test_sparse_layers.py) · [Page](../dev/sparse_layers_page.py)
