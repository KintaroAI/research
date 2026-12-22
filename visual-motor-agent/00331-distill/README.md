# vm-00331 · Can imagined inputs protect motion?

**Complete · 2026-12-22.** Source `exp/vm-00331` · [Plan](../tasks/00346-distill.md) · [Generator](../dev/distill_stats.py) · [Teacher and student](../dev/distill_train.py) · [Checks](../dev/distill_check.py) · [Makefile](Makefile)

**Synthetic rehearsal protected some motion skill even when the router blocked motion updates.** Matching a teacher on random codes gained 2.78 points of mean food accuracy. Advancing the teacher three times gained 3.46 points over the same control. The extra 0.68 points fell short of our one-point requirement for the rollout.

[Watch generated inputs and forecasts](/home/user/data/research/visual-motor-agent/exp_00331/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00331/summary.json)

![Teacher contexts, temporal change and visual scores](images/accuracy.png)

## Why this case

The three-slot arm of [vm-00328](../00328-buffer/README.md) shared one key between A and Discs. It rejected all 11,628 pure motion windows during a 48,000-tick return to A, Discs, D and E. Its familiar slot learned A and lost motion accuracy. This gives a way to test whether a generator can help when access to old experience is blocked.

We reused those starting weights, decisions and the seed-342 recording. We kept the frozen vision and shared matrices, private AdamW at 0.00030, 32-update blocks and one-block confirmation delay. Each eligible tick still used one gradient and one optimizer step. The control uses the original results. We changed only the additional teacher objective in the two new arms.

## What the teacher retained

During the final 24k of the earlier [steady lifetime](../00317-absence/README.md), slot 3 accepted 3,577 examples. We rebuilt a running mean and standard deviation per latent coordinate over their 21,462 input planes. These are summaries of whatever the slot accepted, with no world labels. Attachment to that slot comes from the inherited routing decision. Generating an example uses neither the recording nor its targets.

The additional persistent state was 71,432 bytes. This included the frozen teacher's 15,808 private values, two arrays of 1,024 numbers each in single precision, and an eight-byte count. The teacher shared the frozen backbone. This is synthetic rehearsal. It costs extra forward passes and an extra loss term. The replay-free four-key method needs neither.

Every eighth applied update to slot 3 drew six independent Gaussian code planes with those coordinate statistics. Raw used them directly. Roll advanced the same draw three times with the frozen teacher, replacing two planes each time. The student matched the teacher's next two latent planes and eight decoded images using the sum of both mean squared errors. That sum had the same coefficient as the current real loss. Of 1,412 such updates in each arm, 1,344 became permanent and 68 were discarded. A rollback did not rewind the draw counter.

## Results

The mean across seven readings from 24k through 48k, every 4k, gives each checkpoint equal weight. All figures below are percentages from visual lookup. Higher is better.

| Method | A | Food | Poison | Paired A+D |
| --- | ---: | ---: | ---: | ---: |
| Three | 85.87 | 54.29 | 59.00 | 83.87 |
| Raw | 85.87 | 57.07 | 64.24 | 83.87 |
| Roll | 85.88 | 57.75 | 63.32 | 83.87 |

Both treatments met the protection criterion of two points on food without losing more than one on A or poison. Roll scored 0.93 points less on poison than Raw. The seven late readings for both arms met all four floors of 60% paired A+D, 80% D, 80% E and 45% food. The two private letter specialists were unaffected. Their D and E histories matched the control.

| Ticks | Food Three | Food Raw | Food Roll | A Raw | A Roll | D both | E both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 60.84 | 60.84 | 60.84 | 85.31 | 85.31 | 88.05 | 88.64 |
| 500 | 59.86 | 60.64 | 60.30 | 85.41 | 85.44 | 88.05 | 88.64 |
| 1,000 | 58.94 | 60.60 | 60.94 | 85.39 | 85.40 | 88.05 | 88.64 |
| 2,000 | 58.98 | 60.06 | 60.45 | 85.46 | 85.50 | 88.05 | 88.64 |
| 3,000 | 58.98 | 60.06 | 60.45 | 85.46 | 85.51 | 89.03 | 88.64 |
| 6,000 | 56.20 | 58.94 | 58.69 | 85.81 | 85.85 | 89.01 | 88.60 |
| 12,000 | 55.27 | 57.96 | 58.25 | 85.56 | 85.54 | 89.33 | 88.87 |
| 24,000 | 52.20 | 56.05 | 57.67 | 85.90 | 85.94 | 89.58 | 89.22 |
| 28,000 | 55.86 | 58.20 | 59.03 | 86.24 | 86.30 | 89.13 | 89.31 |
| 32,000 | 55.37 | 57.86 | 58.20 | 85.49 | 85.50 | 88.87 | 88.68 |
| 36,000 | 55.08 | 57.03 | 57.52 | 86.06 | 86.04 | 89.12 | 88.61 |
| 40,000 | 53.42 | 56.05 | 57.37 | 85.79 | 85.76 | 89.51 | 88.56 |
| 44,000 | 53.08 | 56.64 | 56.93 | 85.87 | 85.93 | 89.50 | 89.01 |
| 48,000 | 55.03 | 57.62 | 57.52 | 85.76 | 85.71 | 89.17 | 88.78 |

The root mean square difference between consecutive planes was 0.1863 in the original sample, 0.2588 in Raw and 0.0573 in Roll. The rollout produced much less temporal change. Neither measure establishes that generated inputs describe real motion. Both treatments remained below [separating the two visual keys](../00329-twokeys/README.md), which reached 58.71% mean food and permitted actual motion updates. That comparison changes the router too.

## Verification and limits

This was one recording with repeated open readings following E at late checkpoints. The closed exam stayed sealed. The 48k runs reproduced the 6k prefixes. The first verification attempt changed the parameter gradient flags of a frozen teacher and failed exact matching on the GPU. Matching the training buffer's flags inside the same no-gradient context fixed the verifier. Training and saved forecasts were unchanged.

We checked every generated context and target by hash, decoded previews, allocation and confirmation timing, independent training through 1k, and the open forecasts. All 219 tests passed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00317, vm-00318, vm-00325, vm-00326, vm-00327 and vm-00328, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 and a fresh directory for the screen.

A clean export of `exp/vm-00331` matched the source manifest and passed 219 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Use the simpler replay-free approach for the main experiment. Test whether an empty router can discover which inputs can share weights.
