# vm-00260 · One shift update per eight substitution updates

**Complete · 2026-12-21.** Source `exp/vm-00260` · [Plan](../tasks/00275-eighth.md) · [Training](../dev/joint_train.py) · [Scores](../dev/joint_scores.py) · [Audit](../dev/joint_check.py) · [Makefile](Makefile)

**Doubling rehearsal raised joint accuracy from 8.37% to 37.00% at 24k.** The new rule scored 88.87% and food scored 51.86%. Both cleared their targets, but the model still missed the 60% joint requirement.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00260/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00260/images/accuracy.png) · [Counts and scores](/home/user/data/research/visual-motor-agent/exp_00260/summary.json)

![Accuracy on both rules, each rule separately and Discs](images/accuracy.png)

## Question

Can the model recover the old shift rule sooner if it practices it twice as often while learning substitutions? This first trial changes only the replay interval from 16 to eight new updates. It keeps the earlier order of stored episodes.

In A, every seven ticks the letters shift one position to the right in reading order. In D, each letter changes in place according to a fixed substitution. The histories end on the same grid. At +7, the correct answers differ on 13,349 of 14,336 cells. Joint accuracy counts a hit only if **both histories** produce the correct glyph for that cell. A predictor that uses only the last frame cannot do this.

## Results

Times count new D ticks. All accuracy columns are percentages. The comparison is against [Gentle](../00253-rehearse/README.md), one A update per 16 D updates, at the same D exposure. The last column is the difference in percentage points. Gentle has no 6k reading.

| D ticks | A | D | Food | Joint hits | Joint | Gentle joint | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.09 | 6.80 | 55.91 | 27 | 0.20 | 0.20 | +0.00 |
| 500 | 7.23 | 75.92 | 55.18 | 97 | 0.73 | 0.48 | +0.25 |
| 3,000 | 8.04 | 88.24 | 54.49 | 205 | 1.54 | 0.76 | +0.77 |
| 6,000 | 8.31 | 88.68 | 54.00 | 254 | 1.90 | — | — |
| 12,000 | 7.90 | 89.03 | 53.37 | 250 | 1.87 | 2.94 | -1.07 |
| 24,000 | 41.43 | 88.87 | 51.86 | 4,939 | 37.00 | 8.37 | +28.63 |

The goal requires at least 8,010 joint hits, 11,469 correct D cells out of 14,336 and 922 food hits out of 2,048 in the same reading. Food accuracy counts predicted centers within two pixels at +8. The first four outcome columns below partition the 13,349 disagreements.

| D ticks | Both | A only | D only | Neither | D hits overall | Food hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 4,939 | 168 | 6,923 | 1,319 | 12,741 | 1,062 |

Joint accuracy stayed below 2% through 12k, then rose to 37.00% at 24k. The final reading was 3,071 joint hits short. On 6,923 disagreements the model got D right and A wrong. Food was above 45% at every reading. D first cleared 80% at 3k and stayed above it. No reading met all three criteria, so the trial ended at 24k. The late increase makes the result sensitive to where we stop.

## Design and stopping rule

We restored the [vm-00241](../00241-discs/README.md) seed 1 checkpoint at 960k ticks, including the AdamW moments and step 900,480. We used the same six-layer Transformer, [frozen vm-00222 vision](../00222-duration/README.md) and RTX 3090. Each update observes 24 grayscale frames and jointly forecasts eight more, minimizing pixel and latent squared error. No world labels, weight decay or Discs reminders.

AdamW used 0.00000750. We inserted one previously observed A window before each group of 8 D updates. Each 500-tick episode supplies 469 overlapping windows in time order. No window crosses a boundary. The trial used 22,512 D updates plus 2,814 A updates (12.5% extra), for 25,326 in all. Increasing the replay frequency changes how much past experience the model revisits and how many optimizer steps it takes.

We take all five post-fork readings even if the first ones are poor. Gentle scored 2.94% jointly at 12k and 62.73% at 48k. Only a simultaneous pass by 24k earns the 48k extension. We require all three targets at 24k and 48k for confirmation. Decisions use unrounded counts. The recordings are 1001 and 3001–3003. This is one training history with repeated open evaluations. The final exam remains closed.

## Reproduction

Use the project Python environments, the RTX 3090 and the archived parent results. Run from this directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run tables check media
```

A clean export of `exp/vm-00260` passed 88 tests. Training from the original checkpoint reproduced all saved weights, optimizer states, input hashes, losses and forecasts byte for byte. The scores, chart and video also matched exactly, and the CPU audit passed.

## Next

Use one old A update for every four D updates. Keep the optimizer, training stream and stopping rule fixed. The 28.63-point improvement at 24k warrants testing whether a further increase can close the remaining gap without losing D or Discs.
