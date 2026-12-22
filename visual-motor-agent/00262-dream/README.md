# vm-00262 · Rehearsing a frozen predictor’s latent continuations

**Complete · 2026-12-21.** Source `exp/vm-00262` · [Plan](../tasks/00277-dream.md) · [Training](../dev/dream_train.py) · [Evaluation](../dev/dream_exam.py) · [Scores](../dev/joint_scores.py) · [Audit](../dev/dream_check.py) · [Makefile](Makefile)

**Latent rehearsal missed the joint target.** At 24k the learner answered both histories correctly on just 0.67% of disagreements, against 61.56% with old examples. D reached 88.30% and food reached 53.03%. No checkpoint earned an extension.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00262/videos/forecast.mp4) · [First rehearsal](/home/user/data/research/visual-motor-agent/exp_00262/images/dream.png) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00262/images/accuracy.png) · [Counts and scores](/home/user/data/research/visual-motor-agent/exp_00262/summary.json)

![Accuracy on both rules, each rule separately and Discs](images/accuracy.png)

## Question

Can a stable copy of the starting predictor turn current observations into enough examples of its previous skill to teach a changing student? The starting checkpoint contains no online buffer of old A codes. We therefore tested the case with zero stored episodes directly.

In A, every seven ticks the letters shift one position to the right in reading order. In D, each letter changes in place according to a fixed substitution. The histories end on the same grid. At +7, the correct answers differ on 13,349 of 14,336 cells. Joint accuracy counts a hit only if **both histories** produce the correct glyph for that cell. A predictor that uses only the last frame cannot do this.

## Results

Times count new D ticks. All accuracy columns are percentages. The comparison is against [vm-00261](../00261-fourth/README.md), one old A update per four D updates, at the same D exposure. The last column is the difference in percentage points. Differences use the original counts before rounding.

| D ticks | A | D | Food | Joint hits | Joint | 261 joint | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.09 | 6.80 | 55.91 | 27 | 0.20 | 0.20 | +0.00 |
| 500 | 7.84 | 71.85 | 55.42 | 98 | 0.73 | 1.18 | -0.45 |
| 3,000 | 9.09 | 88.10 | 54.88 | 337 | 2.52 | 2.37 | +0.16 |
| 6,000 | 7.14 | 88.31 | 53.08 | 134 | 1.00 | 2.75 | -1.75 |
| 12,000 | 7.55 | 89.29 | 53.32 | 208 | 1.56 | 7.81 | -6.26 |
| 24,000 | 6.72 | 88.30 | 53.03 | 90 | 0.67 | 61.56 | -60.88 |

The goal requires at least 8,010 joint hits, 11,469 correct D cells out of 14,336 and 922 food hits out of 2,048 in the same reading. Food accuracy counts predicted centers within two pixels at +8. The first four outcome columns below partition the 13,349 disagreements.

| D ticks | Both | A only | D only | Neither | D hits overall | Food hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 90 | 82 | 11,696 | 1,481 | 12,658 | 1,086 |

Joint accuracy peaked at 2.52% at 3k and fell to 90 hits by 24k. On 11,696 conflicts the student got only D right. A fell from 88.09% to 6.72%. D and food cleared their thresholds. The first imagined sequence shows some clear moving letters alongside blurred transitions. Training on generated histories and testing on histories encoded from clean pixels may give the model a shortcut. These scores alone cannot distinguish a shortcut from poor synthetic targets or optimization effects.

## Change from vm-00261

These differences are in percentage points at shared checkpoints. Positive values favor the current trial.

| D ticks | Joint | A | D | Food |
| --- | ---: | ---: | ---: | ---: |
| 500 | -0.45 | -2.74 | +7.00 | +1.07 |
| 3,000 | +0.16 | -0.83 | +2.15 | +1.03 |
| 6,000 | -1.75 | -1.97 | +0.08 | +0.29 |
| 12,000 | -6.26 | -5.94 | -0.06 | +2.78 |
| 24,000 | -60.88 | -57.92 | -0.48 | +4.69 |

## Timing of the prediction

The table shows joint accuracy by the age of the visible grid. At age zero the final input frame is the first showing that grid. Each column has 1,907 disagreements. This breakdown helps interpret the errors and does not affect the stopping rule.

| D ticks | Age 0 | Age 1 | Age 2 | Age 3 | Age 4 | Age 5 | Age 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 1.05 | 3.09 | 0.52 | 0.00 | 0.00 | 0.00 | 0.05 |

## Design and stopping rule

We restored the [vm-00241](../00241-discs/README.md) seed 1 checkpoint at 960k ticks, including the AdamW moments and step 900,480. We used the same six-layer Transformer, [frozen vm-00222 vision](../00222-duration/README.md) and RTX 3090. Each live update observes 24 grayscale frames and jointly forecasts eight more, minimizing pixel and latent squared error. No world labels, weight decay or Discs reminders.

AdamW used 0.00000750. Before each group of 4 D updates we took one synthetic update. Each 500-tick episode supplies 469 overlapping live windows in time order. No live window crosses a boundary.

A frozen copy of the starting predictor rolls forward four times from the current 24-frame D history, producing eight future frames per call in latent space. It feeds its predictions back into the rolling history. The student receives the first three generated blocks and learns to predict the fourth, comparing both codes and their decoded pixels. The initial synthetic loss is effectively zero because the teacher and student start identical. Each generated sequence is discarded after one update.

![First rehearsal cue and generated frames](images/dream.png)

The learner receives the initial weights and optimizer state, frozen vision and the incoming D stream. The new stream comes from the D simulator. The rehearsal function gets only the visible part of the current window and frozen networks. It has no stored A frames, codes, episode identifiers or simulator access. The first cue and generated example are archived for inspection only. A separate process scores checkpoints on the open recordings 1001 and 3001–3003. Only the extension decision returns to the learner. The final exam remains closed.

We took all five post-fork readings even if the first ones were poor. In vm-00261 joint accuracy rose from 7.81% at 12k to 61.56% at 24k. Only a simultaneous pass by 24k earns the 48k extension. Confirmation requires all three targets at both 24k and 48k. Decisions use unrounded counts.

## Cost compared with vm-00261

The two methods take the same number of optimizer steps at each shared checkpoint. Each reminder replaces a real A window in vm-00261. That reference could recreate the listed number of old episodes using their IDs and the simulator, with no extra model. Here the extra frozen predictor has 2,699,200 float32 parameters (10.30 MiB). It shares vision and has no optimizer. The last two columns give the respective additional work.

| D ticks | D updates | Reminders | Total updates | Teacher block predictions here | A episodes regenerated in 261 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 22,512 | 5,628 | 28,140 | 22,512 | 12 |

The extra teacher calls replace all access to the twelve old episodes at 24k. This trades storage of example identities and access to the simulator for an additional network and inference work. Timings in the logs use different boundaries because vm-00261 scored during training and this run scores separately.

## Reproduction

Use the project Python environments, the RTX 3090 and the archived parent results. Run from this directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run check media
```

A clean export of `exp/vm-00262` passed 71 tests. Training from the original checkpoint reproduced all saved weights, optimizer states, input hashes, losses and forecasts byte for byte. The scores, figures and video also matched exactly, and the CPU audit passed.

## Next

Test reconstruction from fragments of the current input. Use the frozen predictor to suggest where the fragments belong, then re-encode the reconstructed images. This tests whether cleaner rehearsal inputs help the learner use its old skill on observed histories.
