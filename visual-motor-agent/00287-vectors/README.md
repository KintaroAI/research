# vm-00287 · How much of a Transformer must change to learn D?

**Complete · 2026-12-22.** Source `exp/vm-00287` · [Plan](../tasks/00302-vectors.md) · [Training](../dev/vectors_train.py) · [Evaluation](../dev/vectors_eval.py) · [Checks](../dev/vectors_check.py) · [Makefile](Makefile)

**Changing just 0.586% of the weights gave over 85% joint accuracy by 96k ticks. Both small alternatives learned too slowly to pass at 24k.** At that point even a selector with the answers could have scored at most 77.70% on D using the vector parameters and 66.35% using random parameters.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00287/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00287/images/accuracy.png) · [All readings](/home/user/data/research/visual-motor-agent/exp_00287/summary.json)

![Joint accuracy, forced D performance and private storage](images/accuracy.png)

## What learned

We froze the six-layer [vm-00241](../00241-discs/README.md) predictor at 960k. It knew A (spatial shift) and Discs. For D (letter substitution) we kept an alternative view that replaced selected weights. Each view began identical to the original. All shared frozen [vm-00222](../00222-duration/README.md) vision.

- **Full** trained all 2,699,200 weights in its alternative.
- **Vectors** trained the 15,808 values in one-dimensional tensors, including biases, normalization scales and the blank vector. Matrices and position embeddings stayed shared.
- **Random** trained 15,808 entries drawn once without replacement from the entire predictor, seed 302.

Each arm inherited the selected AdamW moments and clock. The experiment assigned every update to the alternative for 192 new D episodes of 500 ticks. Each complete 24-frame history and eight-frame future gave one update at 0.00003, totaling 90,048 updates without replay.

At evaluation [the selector](../00279-suffix/README.md) asked both views to predict observed frames 17–24 from frames 1–16. It chose the smaller sum of latent and pixel mean squared errors, breaking ties toward the original. This requires two short forecasts and one eight-frame forecast from the full 24-frame history. For diagnosis we computed both full forecasts. Neither model nor selector received a rule label.

## Learning and selection

The table shows percentages with automatic selection. Joint requires both rules correct at +7 on each of 13,349 conflicting cells across 128 open boards at seven ages. D uses all 14,336 letters. Food and poison count positive detections within two pixels at +8 on four open Discs recordings.

| Ticks | Full joint | Vectors joint | Random joint | Full D | Vectors D | Random D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 0.20 | 6.80 | 6.80 | 6.80 |
| 500 | 86.24 | 3.27 | 0.27 | 88.30 | 4.51 | 6.84 |
| 3k | 86.50 | 5.64 | 3.23 | 89.13 | 8.53 | 6.26 |
| 6k | 86.46 | 20.23 | 5.83 | 88.41 | 21.76 | 8.79 |
| 12k | 86.43 | 49.89 | 20.60 | 88.82 | 50.38 | 23.01 |
| 24k | 86.40 | 76.76 | 64.72 | 88.32 | 76.97 | 65.95 |
| 48k | 86.49 | 82.92 | 83.02 | 88.86 | 83.87 | 84.03 |
| 96k | 86.51 | 85.74 | 85.93 | 89.02 | 88.40 | 88.44 |

**Neither small view passed the plan.** Both needed 60% joint, 80% D and 45% food together at 24k, 48k and 96k. Both missed only D at 24k. Food was 55.86–55.91% across all three arms at those checks. Full first passed at 500 ticks and the small views at 48k. Each continued to pass through 96k.

Both finished within the required ten joint points of Full, trailing by 0.76 points for Vectors and 0.58 for Random. Vectors led Random by 12.05 points at 24k. At 96k Random led by just 0.19, far short of the ten-point margin required to prefer a placement.

**The 24k shortfall came from learning D.** All three selectors chose the alternative on all 896 D histories at each required reading, so forcing it gave identical D accuracy. As a follow-up check at 24k, we counted correct D letters from each view for each history and took the larger count. Even with the answers, Vectors could get just 11,139 of 14,336 letters and Random 9,512.

**Keeping the original available mattered.** At 96k all three selectors chose it for all 896 A and 1,024 Discs histories, scoring 88.09% A, 55.91% food and 61.62% poison. Forcing the trained alternative alone gave only 6.34% A and 4.00% food for Vectors, 6.43% and 18.36% for Random, and 6.45% and 19.34% for Full.

## Storage

The frozen predictor takes 10,796,800 bytes once. These are additional bytes in each 96k checkpoint, excluding the shared base and vision. Values and both AdamW moments use 32 bits each. The archive writes 64-bit indices even for layouts recoverable from the model, plus one 64-bit step count.

| Alternative | Values | Two moments | Indices | Clock | Array bytes | File bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 10,796,800 | 21,593,600 | 21,593,600 | 8 | 53,984,008 | 53,985,006 |
| Vectors | 63,232 | 126,464 | 126,464 | 8 | 316,168 | 317,166 |
| Random | 63,232 | 126,464 | 126,464 | 8 | 316,168 | 317,166 |

For prediction alone, Vectors needs 63,232 extra bytes if the layout is implicit. Random needs 189,696 bytes with its explicit indices, which can also be regenerated from seed 302. Full needs 10,796,800 bytes in the natural model order. Training still materialized a full working predictor and gradients and used a 32-bit live optimizer clock. We did not measure speedup or peak memory savings.

## Verification and limits

The initial mask checker failed on a top-level parameter name. After correcting the name check, all three arms matched 16 separate per-parameter AdamW steps exactly, including the selected moments. Full matched [vm-00250 Standard](../00250-third-rule/README.md) on all 90,048 loss pairs and the seven common weight and moment checkpoints. The audit checked all input hashes, masks, saved clocks and choices, and recounted the initial and three required readings from saved forecasts. On 176 histories at each of these four readings, the maximum per-frame RMSE between CPU and GPU forecasts was below 0.19 gray levels on a 0–255 scale. All 113 tests passed. The closed exam stayed unopened.

This is one seed on an RTX 3090 and one new rule with a designated learner. The original was protected throughout. We have yet to test automatic allocation, later interference or how much private storage other skills need.

From this directory use the project CPU and GPU environments and the vm-00222, vm-00241 and vm-00250 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

A clean export of `exp/vm-00287` passed 113 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Increase the learning rate for Vectors alone. It came closer to 80% D at 24k, and the comparison can reuse the same masks, observations and selection rule.
