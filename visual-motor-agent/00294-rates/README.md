# vm-00294 · Faster learning in a small set of weights

**Complete · 2026-12-22.** Source `exp/vm-00294` · [Plan](../tasks/00309-rates.md) · [Rates](../dev/rates.py) · [Optimizer](../dev/vectors_train.py) · [Checks](../dev/rates_check.py) · [Makefile](Makefile)

**The same 15,808 private parameters first met all three targets at 3,000 ticks with the tenfold learning rate.** They needed 48,000 ticks at the original rate and 12,000 with the threefold rate. At 24,000 ticks the tenfold run reached 86.15% joint, 89.11% D and 55.91% food. It held all three thresholds at 48,000 and 96,000.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00294/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00294/summary.json)

![Learning curves, choice counts and examples at the 24k deadline](images/accuracy.png)

## What changed

[vm-00287](../00287-vectors/README.md) kept the original predictor available and assigned the new D rule to a second view. Changing only the one-dimensional parameters of the Transformer, 0.586% of its 2,699,200 values, fell short on D at the 24k deadline. Even choosing the better complete forecast with the answers available could not reach 80% D.

Here we changed only the AdamW learning rate. We used the same 192 D episodes with 469 updates per episode, 90,048 in total, on an RTX 3090. Both views start from vm-00241 at 960k with frozen vm-00222 vision. The trainable view inherits the moments and clock. There is no replay. The old view stays frozen. To choose a forecast for each open history, both views predict frames 17–24 from 1–16. The smaller sum of latent and pixel mean squared errors wins. That view forecasts the next eight frames from all 24 observations.

## Acquisition and retention

The first two rows use the archived controls. Each joint percentage counts the fraction of 13,349 conflicting letter positions where both A and D forecasts are right at +7. Individual D uses all 14,336 letters. Motion uses 2,048 targets each for food and poison at +8, with a two-pixel tolerance.

| View | Rate | First pass | Joint 24k | D 24k | Joint 48k | D 48k | Joint 96k | D 96k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0.00003 | 500 | 86.40 | 88.32 | 86.49 | 88.86 | 86.51 | 89.02 |
| Vectors | 0.00003 | 48k | 76.76 | 76.97 | 82.92 | 83.87 | 85.74 | 88.40 |
| Triple | 0.00009 | 12k | 85.22 | 87.35 | 86.34 | 89.45 | 86.48 | 89.31 |
| Ten | 0.00030 | 3k | 86.15 | 89.11 | 86.35 | 89.18 | 86.64 | 89.66 |

For both new rates, automatic A, food and poison were 88.09%, 55.91% and 61.62% at each of the last three readings. Both passed the required 60% joint, 80% D and 45% food at each of those readings. Neither failed a later reading after its first pass. Triple gained 8.46 joint points and 10.39 D points over Vectors at 24k. Ten gained 9.39 and 12.14 points. Final joint was within 0.14 points of Full for both rates.

Triple was primary. The planned exception selects Ten because its first sustained pass came earlier and it never trailed Triple on joint at any of the three required readings. At that first pass, 3k, it had 80.41% joint and 80.90% D. The 24k, 48k and 96k readings all come from this same run. The slight final advantage over Full does not establish superiority.

**The selector was already finding the new skill.** From 500 ticks onward both faster runs chose the new view on every D history and the original on every A history. They chose the original for all 1,024 motion histories except one for Triple at 500. Forcing the new view gave exactly the same D scores after training began. At 96k, using Ten alone gave only 6.51% A and 0.05% food. Preserving access to the other view is critical.

## Checks and limits

Both rates matched 16 independent per-parameter optimizer steps exactly. The checker verified the input hashes, parameter positions, clocks, state and frozen forecasts, recounted the scores and checked sampled forecasts on CPU. The 132 tests passed. The closed exam stayed sealed.

This measures how quickly one designated learner can acquire one new skill on the same seed as the controls. It supplies no evidence yet that a router will protect the right view during later training. The extra prediction values take 63,232 bytes with implicit positions. Full gradients were still computed.

To reproduce, use the project environments with the vm-00222, vm-00241 and vm-00287 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

A clean export of `exp/vm-00294` passed 132 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Use the selected rate for three private sets of values and optimizer states in one working Transformer. Repeat the long stream with a single disputed assignment to see what is lost and what is recovered.
