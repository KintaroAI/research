# vm-00326 · Which of three slots can we reuse?

**Complete · 2026-12-22.** Source `exp/vm-00326` · [Plan](../tasks/00341-retire.md) · [Calibration](../dev/retire_calibration.py) · [Router](../dev/retire_route.py) · [Training](../dev/retire_train.py) · [Checks](../dev/retire_check.py) · [Makefile](Makefile)

**Three slots were enough on this recording, but the planned rule freed the wrong one.** Removing the motion slot reduced food accuracy to 40.53%. The reversed control kept the motion slot, used it for A too, and passed all seven late readings. At 48k it achieved 82.28% A+D, 88.05% D, 88.64% E and 60.84% food.

[Watch both choices](/home/user/data/research/visual-motor-agent/exp_00326/videos/forecast.mp4) · [Calibration](/home/user/data/research/visual-motor-agent/exp_00326/calibration.json) · [Scores](/home/user/data/research/visual-motor-agent/exp_00326/summary.json)

![Recycling a slot reverses the motion outcome](images/accuracy.png)

## Estimate the cost before E arrives

At the [vm-00317](../00317-absence/README.md) handoff, slots 1 and 3 handled low reference errors. Slot 2 held D. Earlier inspections suggested that 1 and 3 overlapped. We tested whether the writer could choose between them using only past prediction losses.

We reconstructed the last 24,000 ticks of that life, starting at the 216k checkpoint. Beginning at tick 216,001 and every 61st tick thereafter, we asked the other familiar slot to predict the same example as the current writer before it learned. Only the original writer trained. Of 394 scheduled probes, 14 fell in pauses. The original losses and complete final checkpoint reproduced exactly. The deployment rule only needs running loss totals. The saved probes and transition checkpoints support verification.

For each writer we divided its peer's total prediction loss by its own. Lower recycles the slot with the smaller ratio. Higher reverses that decision. Training loss sums latent and pixel mean squared errors.

| Writer considered for removal | Probes | Combined loss ratio | Pixel ratio alone | Latent ratio alone |
| --- | ---: | ---: | ---: | ---: |
| 1, usually A | 320 | 1.6055 | 1.1808 | 3.5656 |
| 3, usually Discs | 60 | 1.4564 | 1.3395 | 1.4920 |

The combined ratio favored removing slot 3. The pixel and latent columns are exploratory breakdowns made after observing both short runs. The pixel ratio would favor removing slot 1, the direction that retained motion. This is a hypothesis for a future recording.

## Recycle at the moment of need

We repeated [vm-00325](../00325-tolerance/README.md)'s E stream and admission rule. The first 31 rejected windows requested capacity without altering any slot. At tick 32 the bank added the two familiar key sums and counts together in the surviving slot. Its values and optimizer remained unchanged. We reset the other position from the same vm-00241 base as the previous spare and installed the current observation as its first key. This was also its first update. Neither policy received ground-truth switches or task labels.

Both directions had 47,418 accepted E keys, 31 held requests and 551 outright refusals. They made 44,599 updates at 0.00030 with the shared Transformer matrices and vision frozen. There was no replay during E. After mapping the recycled slot number, the E training losses, private state and optimizer matched between arms. All original D values were preserved.

## Acquisition and retention

Percent correct using only the closest center for prediction. E and D scores agree between arms. Each D and E question has a different correct letter at +7. D+E measures the fraction solved correctly under both histories.

| Ticks | D | E | D+E | Lower food | Higher food | Lower A+D | Higher A+D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.05 | 6.30 | 5.71 | 60.84 | 60.84 | 84.75 | 84.75 |
| 500 | 88.05 | 24.55 | 24.25 | 40.53 | 60.84 | 83.22 | 82.31 |
| 3,000 | 88.05 | 81.03 | 80.50 | 40.53 | 60.84 | 83.18 | 82.28 |
| 6,000 | 88.05 | 85.01 | 84.03 | 40.53 | 60.84 | 83.18 | 82.28 |
| 12,000 | 88.05 | 87.60 | 85.74 | 40.53 | 60.84 | 83.18 | 82.28 |
| 24,000 | 88.05 | 88.66 | 85.99 | 40.53 | 60.84 | 83.18 | 82.28 |
| 28,000 | 88.05 | 88.64 | 85.94 | 40.53 | 60.84 | 83.18 | 82.28 |
| 32,000 | 88.05 | 89.29 | 86.07 | 40.53 | 60.84 | 83.18 | 82.28 |
| 36,000 | 88.05 | 88.46 | 85.91 | 40.53 | 60.84 | 83.18 | 82.28 |
| 40,000 | 88.05 | 88.57 | 86.02 | 40.53 | 60.84 | 83.18 | 82.28 |
| 44,000 | 88.05 | 88.99 | 86.07 | 40.53 | 60.84 | 83.18 | 82.28 |
| 48,000 | 88.05 | 88.64 | 86.04 | 40.53 | 60.84 | 83.18 | 82.28 |

At 48k both readers sent all 1,024 Discs histories to their survivor. Lower reached 85.48% A and 44.43% poison. Higher reached 85.31% A and 66.06% poison. Switching to the more expensive observed-error reader raised Higher to 87.73% A and 84.83% A+D. The visual reader assigned 870 A histories to the survivor, 17 to D and nine to E. Thus even the stronger control lost 1.65 points of visual A and 2.47 of A+D from the opening.

## Memory and limits

There are three routable private vectors and three centers throughout, down from four in the previous experiment. Their stored state totals 667,464 bytes using 15,808 float32 values and two float32 moments per value, a stored int64 clock, 4,096 float64 key sums and two int64 counts per slot. This excludes 126,464 bytes of common index metadata, the shared model, frozen reference, vision, temporary execution buffers and frame window. Reinitialization uses the original reference weights and 126,464 bytes of private optimizer moments plus the base clock from disk. The scripts also load the source checkpoint for verification. We measured learned slot state only.

The favorable direction uses overlap already present in the starting bank. No result yet establishes that the merged slot can keep learning on both familiar worlds. This is one calibration and one E stream, with no second arrival or independent retirement decision.

## Reproduction

The 48k run reproduced the calibration and short screen exactly. Independent checks reconstructed the loss ratios, proposals, reset, clocks, first 1,000 training ticks, sample predictions and open scores. The closed exam stayed sealed. From this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00317 and vm-00318 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use a fresh output directory and END=6000 for the short screen.

A clean export of `exp/vm-00326` matched the source manifest and passed 166 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Use the pixel cost to select a direction, then turn learning back on while A, Discs, D and E alternate. Compare the three-slot and four-slot banks on the same new recording.
