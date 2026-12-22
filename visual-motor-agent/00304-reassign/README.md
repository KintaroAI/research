# vm-00304 · What caused the early loss of D?

**Complete · 2026-12-22.** Source `exp/vm-00304` · [Plan](../tasks/00319-reassign.md) · [Training](../dev/reassign_run.py) · [Checks](../dev/reassign_check.py) · [Makefile](Makefile)

**Correcting which slot learned from pure A examples lifted joint accuracy at 6k from 47.35% to 83.65%.** That intervention alone changed the late mean by only 0.07 points. The version that also reassigned examples spanning changes reached 83.54% late joint, 1.59 points above the original run. The improvement fell short of the planned two points.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00304/videos/forecast.mp4) · [Scores and changes](/home/user/data/research/visual-motor-agent/exp_00304/summary.json)

![Joint accuracy, D and the effects of changing which slot learns](images/accuracy.png)

## Change which slot learns from each example

[vm-00297](../00297-transitions/README.md) showed a sharp dip in the second of 32 rapid films. A shifts a letter board and D substitutes the letters every seven ticks. The rule changed without notice after 8–16 actions. We reused every frame, all 95,008 updates, and the same visual lookup for the open tests. Each 3,000-frame movie began with an empty image history. The model retained its weights and optimizer state throughout. No replay.

Each of the three slots had 15,808 private values with its own moments and clock in one working Transformer, with frozen vision and learning rate 0.00030. D began from [Ten at 96k](../00294-rates/README.md), the other slots from vm-00241 at 960k. The router began with visual centers estimated earlier. Only the writer changed.

- **Guard** is the archived All run. It compares the 24-frame visual key with the centers and favors the previous slot if a challenger wins by at most 0.05.
- **Patch** corrects exactly the 777 A examples sent to D among 60,763 single-rule examples. It keeps all 34,245 assignments spanning a rule change. This diagnostic uses hidden boundaries.
- **Radius** uses [each group's historical spread](../00298-radius/README.md) to score every example without boundary labels. In addition to the 777 corrections it moves 8,406 assignments spanning a switch from D to A.

## Recovery on the second film

Joint requires both rules correct on 13,349 conflicting letter positions at +7. D uses all 14,336 letters. The nearest visual center selected a forecast per open history. All three runs directed all D histories to D and all motion histories to the untouched motion slot.

| Tick | Guard joint | Patch joint | Radius joint | Guard D | Patch D | Radius D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86.16 | 86.16 | 86.16 | 89.67 | 89.67 | 89.67 |
| 500 | 84.40 | 84.40 | 81.88 | 87.86 | 87.86 | 88.02 |
| 3,000 | 83.97 | 83.97 | 83.28 | 88.71 | 88.71 | 88.81 |
| 6,000 | 47.35 | 83.65 | 84.01 | 52.88 | 86.44 | 87.60 |
| 12,000 | 82.91 | 82.82 | 81.26 | 88.78 | 88.50 | 88.45 |
| 24,000 | 82.24 | 82.31 | 84.76 | 85.78 | 86.01 | 88.13 |
| 48,000 | 81.55 | 81.71 | 82.88 | 85.92 | 86.10 | 88.26 |
| 96,000 | 82.09 | 82.08 | 82.99 | 86.61 | 86.63 | 87.70 |

Food was 55.91% throughout, measured at +8 with a two-pixel tolerance. Patch and Radius passed the joint, D and food thresholds of 60%, 80% and 45% at every reading. Minimum D was 52.88%, 86.01% and 87.60% for Guard, Patch and Radius. Selecting by suffix prediction error also showed the dip with Guard. It gave 47.74%, 84.10% and 85.94% joint at 6k.

**By 6k only 522 corrections had happened, all in the second film.** Everything else about the Guard and Patch assignments was identical. These 522 decisions account for a 36.29-point joint difference at that reading. Correcting those examples sufficed to avoid the observed failure even while continuing to learn from transitions.

Over 24k, 48k and 96k, Guard averaged 81.96% joint, Patch 82.03% and Radius 83.54%. The second change contributed 1.51 points in that order. Changes can interact during learning. Radius also trailed Patch by 2.52 points at 500 and 1.55 at 12k. The late result is unresolved under the stated criterion.

## Checks and limits

The checker reconstructs the films, assignment differences and input hashes, verifies initial states and common training prefixes, replays through 500 ticks and the first differing decisions and recounts the open scores. All 106 tests passed. The closed exam stayed sealed.

This isolates a cause of one early failure on a known development stream. It says little about discovering skills from empty slots, or what happened between the eight readings. Discs was only tested, never trained here.

Use the CPU and CUDA project environments and archives from vm-00222, vm-00241, vm-00290, vm-00291, vm-00294, vm-00297 and vm-00298.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00304` matched the source manifest and passed 106 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Check the same failure mode when the D slot and the visual centers must both be learned during a single uninterrupted sequence. Measure early and late performance separately.
