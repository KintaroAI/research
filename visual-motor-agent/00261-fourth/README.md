# vm-00261 · One shift update per four substitution updates

**Complete · 2026-12-21.** Source `exp/vm-00261` · [Plan](../tasks/00276-fourth.md) · [Training](../dev/joint_train.py) · [Scores](../dev/joint_scores.py) · [Audit](../dev/joint_check.py) · [Makefile](Makefile)

**The model met all three targets at 24k and again at 48k.** At 24k, it answered both histories correctly on 61.56% of disagreements, predicted 88.78% of new substitutions correctly and located 48.34% of food targets. At 48k the scores were 74.93%, 87.96% and 47.46%, respectively.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00261/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00261/images/accuracy.png) · [Counts and scores](/home/user/data/research/visual-motor-agent/exp_00261/summary.json)

![Accuracy on both rules, each rule separately and Discs](images/accuracy.png)

## Question

The [one-in-eight run](../00260-eighth/README.md) reached 37.00% joint accuracy at 24k. Can doubling the frequency again close the gap to 60%? The only change is the number of D updates between A reminders. We keep the same starting weights, optimizer state and order of experiences within each stream.

In A, every seven ticks the letters shift one position to the right in reading order. In D, each letter changes in place according to a fixed substitution. The histories end on the same grid. At +7, the correct answers differ on 13,349 of 14,336 cells. Joint accuracy counts a hit only if **both histories** produce the correct glyph for that cell. A predictor that uses only the last frame cannot do this.

## Results

Times count new D ticks. All accuracy columns are percentages. The comparison is against [Gentle](../00253-rehearse/README.md), one A update per 16 D updates, at the same D exposure. The last column is the difference in percentage points. Gentle has no 6k reading.

| D ticks | A | D | Food | Joint hits | Joint | Gentle joint | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.09 | 6.80 | 55.91 | 27 | 0.20 | 0.20 | +0.00 |
| 500 | 10.58 | 64.86 | 54.35 | 158 | 1.18 | 0.48 | +0.70 |
| 3,000 | 9.92 | 85.95 | 53.86 | 316 | 2.37 | 0.76 | +1.60 |
| 6,000 | 9.11 | 88.23 | 52.78 | 367 | 2.75 | — | — |
| 12,000 | 13.50 | 89.35 | 50.54 | 1,043 | 7.81 | 2.94 | +4.87 |
| 24,000 | 64.63 | 88.78 | 48.34 | 8,217 | 61.56 | 8.37 | +53.19 |
| 48,000 | 77.10 | 87.96 | 47.46 | 10,003 | 74.93 | 62.73 | +12.20 |

The goal requires at least 8,010 joint hits, 11,469 correct D cells out of 14,336 and 922 food hits out of 2,048 in the same reading. Food accuracy counts predicted centers within two pixels at +8. The first four outcome columns below partition the 13,349 disagreements.

| D ticks | Both | A only | D only | Neither | D hits overall | Food hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 8,217 | 224 | 3,638 | 1,270 | 12,727 | 990 |
| 48,000 | 10,003 | 194 | 1,736 | 1,416 | 12,610 | 972 |

The first simultaneous pass was at 24k. The model got 8,217 disagreements right under both rules, 207 hits above the required count. It had taken 22,512 new updates and 5,628 replay updates. By 48k it got 10,003 right under both rules. Food was closest to its limit at confirmation, with 972 hits against a minimum of 922. The second trial met the goal, so the search ended after two of the 40 allowed experiments.

This is recovery after substantial forgetting. Shift accuracy dropped from 88.09% to 10.58% after the first 500 ticks. D started below 80%, reached 85.95% at 3k and stayed above 80% at subsequent checks. Joint accuracy was still only 7.81% at 12k. Even at 48k the original shift score remained below its starting level. The two successful checkpoints do not establish uninterrupted retention or generalization to other training seeds.

## Change from [vm-00260](../00260-eighth/README.md)

These differences are in percentage points at shared checkpoints. Positive values favor the current trial.

| D ticks | Joint | A | D | Food |
| --- | ---: | ---: | ---: | ---: |
| 500 | +0.46 | +3.36 | -11.06 | -0.83 |
| 3,000 | +0.83 | +1.88 | -2.29 | -0.63 |
| 6,000 | +0.85 | +0.80 | -0.45 | -1.22 |
| 12,000 | +5.94 | +5.59 | +0.31 | -2.83 |
| 24,000 | +24.56 | +23.20 | -0.10 | -3.52 |

## Timing of the prediction

The table shows joint accuracy by the age of the visible grid. At age zero the final input frame is the first showing that grid. Each column has 1,907 disagreements. This breakdown helps interpret the errors and does not affect the stopping rule.

| D ticks | Age 0 | Age 1 | Age 2 | Age 3 | Age 4 | Age 5 | Age 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 4.35 | 70.27 | 73.47 | 76.46 | 73.73 | 73.57 | 59.05 |
| 48,000 | 3.78 | 86.89 | 85.00 | 90.56 | 87.62 | 86.05 | 84.64 |

The first frame of a new grid remains a weak point. At 48k the model got both answers right on 3.78% of disagreements at age zero, compared with at least 84.64% at every other age.

## Design and stopping rule

We restored the [vm-00241](../00241-discs/README.md) seed 1 checkpoint at 960k ticks, including the AdamW moments and step 900,480. We used the same six-layer Transformer, [frozen vm-00222 vision](../00222-duration/README.md) and RTX 3090. Each update observes 24 grayscale frames and jointly forecasts eight more, minimizing pixel and latent squared error. No world labels, weight decay or Discs reminders.

AdamW used 0.00000750. We inserted one previously observed A window before each group of 4 D updates. By 24k the predictor had revisited all twelve A episodes from vm-00253 in their original order. For the extension to 48k we drew twelve more without replacement from the remaining vm-00241 A episodes with seed 275. Each 500-tick episode supplies 469 overlapping windows in time order. No window crosses a boundary. The trial used 45,024 D updates plus 11,256 A updates (25% extra), for 56,280 in all. Increasing the replay frequency changes how much past experience the model revisits and how many optimizer steps it takes.

We took all five scheduled readings through 24k despite the low early scores. Gentle scored 2.94% jointly at 12k and 62.73% at 48k. Only a simultaneous pass by 24k earns the 48k extension. We require all three targets at 24k and 48k for confirmation. Decisions use unrounded counts. The recordings are 1001 and 3001–3003. This is one training history with repeated open evaluations. The final exam remains closed.

## Reproduction

Use the project Python environments, the RTX 3090 and the archived parent results. Run from this directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run tables check media
```

A clean export of `exp/vm-00261` passed 88 tests. Training from the original checkpoint reproduced all saved weights, optimizer states, input hashes, losses and forecasts byte for byte. The scores, chart and video also matched exactly, and the CPU audit passed.

## Next

The remaining problem is the initial loss of the shift rule. A separate experiment could try concentrating the same number of reminders near the switch. Check the first 500 ticks more frequently and keep the 24k and 48k targets unchanged.
