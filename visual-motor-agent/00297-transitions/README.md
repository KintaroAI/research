# vm-00297 · Keep learning through hidden rule changes

**Complete · 2026-12-22.** Source `exp/vm-00297` · [Plan](../tasks/00312-transitions.md) · [Films](../dev/transition_inputs.py) · [Training](../dev/transition_train.py) · [Tests](../dev/transition_eval.py) · [Checks](../dev/transition_check.py) · [Makefile](Makefile)

**All three runs lost D on the second film and recovered by tick 12,000.** Skipping every window that contained a rule change gave the best late joint score, 86.20%. That same control suffered the largest early drop, to 18.17% joint. Even a clean training window can go to the wrong writer.

[Watch the window choices and forecasts](/home/user/data/research/visual-motor-agent/exp_00297/videos/forecast.mp4) · [Full results](/home/user/data/research/visual-motor-agent/exp_00297/summary.json)

![Which windows train, joint accuracy through 96k and late differences](images/accuracy.png)

## What the learner knows

On each of 32 fresh 3,000-frame films the board stayed continuous as the transformation switched between moving letters (A) and substituting them (D) every 8–16 actions. A board lasted seven frames. The starting age was random and the starting rule alternated. Only a film boundary cleared the history. The accumulated learning survived all boundaries. No replay.

The [frozen Guard centers](../00296-handoffs/README.md) assigned the writer after seeing each 24-frame history. Eight observations later the latest complete example became eligible for a single update. Each slot had 15,808 private Transformer values with its own moments and clock, using the [packed implementation](../00295-packed/README.md). D began from the [Ten](../00294-rates/README.md) 96k state. A and Discs began from vm-00241 at 960k. Vision stayed frozen and the learning rate stayed at 0.00030.

All used every complete example. Pure used the hidden boundaries to skip only examples spanning a change. Matched skipped a uniform random subset in each film to match Pure's count. Both controls require privileged information. They kept the same Guard decisions on every retained example.

| Run | Single rule to D / A | Mixed to D / A | Total updates | Single-rule mistakes |
| --- | ---: | ---: | ---: | ---: |
| All | 31,262 / 29,501 | 18,244 / 16,001 | 95,008 | 777 |
| Pure | 31,262 / 29,501 | 0 / 0 | 60,763 | 777 |
| Matched | 19,990 / 18,877 | 11,582 / 10,314 | 60,763 | 473 |

The motion slot received no updates. All 777 errors were A examples sent to D. Films 2, 13, 20 and 23 accounted for 522, 6, 143 and 106 respectively. The earlier eight-orbit routing test did not expose this failure. Matched retained 320 of the 522 mistakes on film 2.

## Retention

The primary test selected the nearest mature visual center from the 24 observed frames of each independent history. The same slots served all runs and ticks. The D slot got all 896 D histories and five A histories, A got the remaining 891 and Discs got all 1,024 motion histories. Joint requires both A and D correct at the 13,349 letter positions with conflicting targets at +7. D accuracy uses all 14,336 letters. The food score counts Discs hits within two pixels at +8.

| Tick | All joint | Pure joint | Matched joint | All D | Pure D | Matched D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86.16 | 86.16 | 86.16 | 89.67 | 89.67 | 89.67 |
| 500 | 84.40 | 86.16 | 85.31 | 87.86 | 89.20 | 88.43 |
| 3,000 | 83.97 | 86.07 | 84.69 | 88.71 | 89.93 | 88.91 |
| 6,000 | 47.35 | 18.17 | 26.38 | 52.88 | 24.46 | 32.81 |
| 12,000 | 82.91 | 86.10 | 83.50 | 88.78 | 89.27 | 88.73 |
| 24,000 | 82.24 | 86.23 | 84.45 | 85.78 | 89.67 | 87.61 |
| 48,000 | 81.55 | 86.19 | 84.31 | 85.92 | 89.32 | 88.38 |
| 96,000 | 82.09 | 86.18 | 82.88 | 86.61 | 89.31 | 87.14 |

With the primary visual lookup, food remained at 55.91% throughout, above its 45% floor. Only at 6k did joint and D fall below 60% and 80% respectively. Both the visual and suffix readers selected the D slot for every D history at every reading. Their D scores matched the forced D slot. Choosing independently by prediction error on a visible suffix gave 47.74%, 18.13% and 26.55% joint at 6k. The fixed open lookup did not cause the drop. The repeated wrong writes on film 2 are a candidate explanation. All three runs were exposed to them, to different extents.

**Neither decision criterion passed.** At the last three checks Pure averaged 86.20% joint, All 81.96% and Matched 83.88%. The gaps of 4.24 and 2.32 points were below the planned five points and Pure itself failed early. All trailed Pure by 3.99, 4.64 and 4.09 points at the three late readings. Each exceeded the two-point limit for satisfactory reuse. The final joint changes from the starting point were about −4.08, +0.01 and −3.29 points for All, Pure and Matched.

## Checks and limits

All and Pure matched through their first 37 updates and differed at tick 69. Separate optimizer replays of all three runs matched the first 500 ticks, including losses, values, moments and clocks. We verified all films, visual choices, skip masks, unchanged state and scores. All 67 tests passed. The closed exam stayed sealed.

This is one series of films, two familiar letter rules and an already learned selector. The motion skill was protected by inactivity. We did not score accuracy on the films themselves. The number of overlapping examples overstates the number of independent observations.

Use the project CPU and GPU environments with the vm-00222, vm-00241, vm-00290, vm-00291 and vm-00294 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00297` matched the source manifest and passed 67 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Account for each visual group's observed spread. Then change only the 777 mistaken single-rule assignments on these films. Compare separately to changing the mixed assignments too.
