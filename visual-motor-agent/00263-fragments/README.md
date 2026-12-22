# vm-00263 · Rehearsal from current image patches and inferred motion

**Complete · 2026-12-21.** Source `exp/vm-00263` · [Plan](../tasks/00278-fragments.md) · [Training](../dev/dream_train.py) · [Evaluation](../dev/dream_exam.py) · [Scores](../dev/joint_scores.py) · [Audit](../dev/dream_check.py) · [Makefile](Makefile)

**The student met all three targets at 12k, 24k and 48k without replaying any old episode.** Joint accuracy was 86.16% at 24k and 85.99% at 48k, compared with 61.56% and 74.93% using real replay. The generator inferred the shift from a frozen copy of the starting predictor. The two worlds share the same objects, layout and clock.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00263/videos/forecast.mp4) · [First rehearsal](/home/user/data/research/visual-motor-agent/exp_00263/images/dream.png) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00263/images/accuracy.png) · [Counts and scores](/home/user/data/research/visual-motor-agent/exp_00263/summary.json)

![Accuracy on both rules, each rule separately and Discs](images/accuracy.png)

## Question

Can a frozen predictor suggest where to put sharp pieces of a current image, even when its own long forecasts are blurry? In [vm-00262](../00262-dream/README.md), training on uncorrected latent forecasts reached only 0.67% joint accuracy at 24k. We keep the student and schedule fixed and change how its practice sequence is constructed.

In A, every seven ticks the letters shift one position to the right in reading order. In D, each letter changes in place according to a fixed substitution. The histories end on the same grid. At +7, the correct answers differ on 13,349 of 14,336 cells. Joint accuracy counts a hit only if **both histories** produce the correct glyph for that cell. A predictor that uses only the last frame cannot do this.

## Results

Times count new D ticks. All accuracy columns are percentages. The comparison is against [vm-00261](../00261-fourth/README.md), one old A update per four D updates, at the same D exposure. The last column is the difference in percentage points. Differences use the original counts before rounding.

| D ticks | A | D | Food | Joint hits | Joint | 261 joint | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.09 | 6.80 | 55.91 | 27 | 0.20 | 0.20 | +0.00 |
| 500 | 7.84 | 69.77 | 55.32 | 98 | 0.73 | 1.18 | -0.45 |
| 3,000 | 7.95 | 87.12 | 54.10 | 239 | 1.79 | 2.37 | -0.58 |
| 6,000 | 9.56 | 87.73 | 53.86 | 477 | 3.57 | 2.75 | +0.82 |
| 12,000 | 85.21 | 88.79 | 52.05 | 11,066 | 82.90 | 7.81 | +75.08 |
| 24,000 | 88.59 | 88.67 | 50.88 | 11,502 | 86.16 | 61.56 | +24.61 |
| 48,000 | 88.32 | 87.97 | 51.22 | 11,479 | 85.99 | 74.93 | +11.06 |

The goal requires at least 8,010 joint hits, 11,469 correct D cells out of 14,336 and 922 food hits out of 2,048 in the same reading. Food accuracy counts predicted centers within two pixels at +8. The first four outcome columns below partition the 13,349 disagreements.

| D ticks | Both | A only | D only | Neither | D hits overall | Food hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 11,502 | 335 | 337 | 1,175 | 12,712 | 1,042 |
| 48,000 | 11,479 | 324 | 262 | 1,284 | 12,612 | 1,049 |

A fell from 88.09% to 7.84% in 500 ticks. Joint accuracy was still 3.57% at 6k, then reached 82.90% at 12k. At 24k the student got 11,502 disagreements right under both rules, 3,285 more than vm-00261. Its D score was 0.10 percentage points lower and its food score 2.54 points higher. The 48k extension continued from the 24k weights and moments. Its joint score differed from vm-00261 by +11.06 points.

The main failure is at a change of display. On the first frame of a fresh grid, joint accuracy was 6.50% at 24k and 4.93% at 48k. This one timing accounted for 96.53% and 96.95% of all joint misses. The student recovered the shift skill after a large early loss.

All 96 episodes yielded the same inferred period of seven and the same source indices, moving letters one cell to the right and wrapping the last cell to the first. One forecast per episode sufficed to recover that transformation in this setting. The mapping is used only to construct practice windows. At test time the student predicts on its own. This is one training seed with repeated open tests. It does not show that the method works with missing objects, irregular timing, arbitrary videos or a new visual vocabulary.

## Direct comparison

The open tests use the same histories, targets and fork. Only completed readings appear here.

| Experiment | D ticks | Joint | A | D | Food |
| --- | ---: | ---: | ---: | ---: | ---: |
| vm-00261 | 24,000 | 61.56 | 64.63 | 88.78 | 48.34 |
| vm-00261 | 48,000 | 74.93 | 77.10 | 87.96 | 47.46 |
| vm-00262 | 24,000 | 0.67 | 6.72 | 88.30 | 53.03 |
| vm-00263 | 24,000 | 86.16 | 88.59 | 88.67 | 50.88 |
| vm-00263 | 48,000 | 85.99 | 88.32 | 87.97 | 51.22 |

### Change from vm-00261

These differences are in percentage points at shared checkpoints. Positive values favor the current trial.

| D ticks | Joint | A | D | Food |
| --- | ---: | ---: | ---: | ---: |
| 500 | -0.45 | -2.74 | +4.91 | +0.98 |
| 3,000 | -0.58 | -1.97 | +1.16 | +0.24 |
| 6,000 | +0.82 | +0.45 | -0.50 | +1.07 |
| 12,000 | +75.08 | +71.71 | -0.56 | +1.51 |
| 24,000 | +24.61 | +23.95 | -0.10 | +2.54 |
| 48,000 | +11.06 | +11.22 | +0.01 | +3.76 |

## Timing of the prediction

The table shows joint accuracy by the age of the visible grid. At age zero the final input frame is the first showing that grid. Each column has 1,907 disagreements. This breakdown helps interpret the errors and does not affect the stopping rule.

| D ticks | Age 0 | Age 1 | Age 2 | Age 3 | Age 4 | Age 5 | Age 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 6.50 | 98.27 | 98.90 | 99.95 | 100.00 | 100.00 | 99.53 |
| 48,000 | 4.93 | 98.53 | 98.90 | 100.00 | 99.84 | 99.95 | 99.79 |

## Design and stopping rule

We restored the [vm-00241](../00241-discs/README.md) seed 1 checkpoint at 960k ticks, including the AdamW moments and step 900,480. We used the same six-layer Transformer, [frozen vm-00222 vision](../00222-duration/README.md) and RTX 3090. Each live update observes 24 grayscale frames and jointly forecasts eight more, minimizing pixel and latent squared error. No world labels, weight decay or Discs reminders.

AdamW used 0.00000750. Before each group of 4 D updates we took one synthetic update. Each 500-tick episode supplies 469 overlapping live windows in time order. No live window crosses a boundary.

The teacher makes one eight-frame prediction from the first 24 visible D frames in each episode. We measure the gap between changes in the visible pixels. At that distance into the forecast, each predicted patch selects its closest patch in the last visible image by squared pixel error. We use the 4 × 4 spatial grid of the frozen vision model. The code allows arbitrary matches, including duplicates. It supplies no glyph templates, motion direction or fixed duration.

Each rehearsal starts with the latest visible D image and continues for 32 frames. At each inferred change, the generator rearranges the patches according to the selected source indices. Before the first change, frames can equal the latest observed image. The first 24 synthetic frames are the student’s input. The final eight supply both sharp pixel targets and their frozen codes, exactly as in a live update. Unlike vm-00262, the student sees re-encoded images and the target pixels come directly from the reconstructed images. This tests the whole reconstruction procedure. It cannot assign an effect to sharpness alone.

![First rehearsal cue and generated frames](images/dream.png)

The learner receives the initial weights and optimizer state, frozen vision and the incoming D stream. The new stream comes from the D simulator. The generator uses only those networks, the visible pixels and timing from the current episode. It has no stored A frames, codes, episode identifiers or simulator access. The first cue and generated example are archived for inspection only. A separate process scores checkpoints on the open recordings 1001 and 3001–3003. Only the extension decision returns to the learner. The final exam remains closed.

We took all five scheduled readings through 24k despite the poor early scores. In vm-00261 joint accuracy rose from 7.81% at 12k to 61.56% at 24k. Only a simultaneous pass by 24k earns the 48k extension. Confirmation requires all three targets at both 24k and 48k. Decisions use unrounded counts.

## Cost compared with vm-00261

The two methods take the same number of optimizer steps at each shared checkpoint. Each reminder replaces a real A window in vm-00261. That reference could recreate the listed number of old episodes using their IDs and the simulator, with no extra model. Here the extra frozen predictor has 2,699,200 float32 parameters (10.30 MiB). It shares vision and has no optimizer. The last two columns give the respective additional work.

| D ticks | D updates | Reminders | Total updates | Teacher block predictions here | A episodes regenerated in 261 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 22,512 | 5,628 | 28,140 | 48 | 12 |
| 48,000 | 45,024 | 11,256 | 56,280 | 96 | 24 |

The teacher runs once per live episode, compared with 22,512 teacher predictions by 24k in vm-00262. This adds a predicted patch comparison and synthetic image assembly. At the observed cadence, the working table of repeated patch indices contains 38 × 16 int64 values (4,864 bytes), replaced each episode. No practice inputs persist for later use. Diagnostic files include one example and the inferred indices and interval for each episode. The learner never reads them. The training timers are not a speed comparison because vm-00261 included scoring in its training loop.

## Reproduction

Use the project Python environments, the RTX 3090 and the archived parent results. Run from this directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run check media
```

A clean export of `exp/vm-00263` passed 85 tests. Training from the original checkpoint reproduced all saved weights, optimizer states, input hashes, losses and forecasts byte for byte. The scores, figures and video also matched exactly, and the CPU audit passed.

## Next

Test whether the frozen teacher can be discarded once a correspondence has been learned. Separately test whether the severe first-frame error is shared with the original vision model. Keep the same joint test and add an explicit check on the first frame after each change.
