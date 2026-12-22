# vm-00356 · Local continuity works until entire clips are shuffled

**Complete · 2026-12-22.** Source `exp/vm-00356` · [Plan](../tasks/00371-smooth.md) · [Clips](../dev/smooth_inputs.py) · [Rule](../dev/smooth_route.py) · [Independent checks](../dev/smooth_check.py) · [Makefile](Makefile)

**The router refused all 127 opportunities to allocate a slot on individually shuffled frames.** But it released at tick 75 on both the real movie and the same movie shuffled in eight-frame groups. This rule recognized local continuity. It did not establish that motion stayed predictable through the next group.

[Compare the motion and the decisions](/home/user/data/research/visual-motor-agent/exp_00356/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00356/summary.json)

![Three orders of the same court recording, including shuffled clips](images/accuracy.png)

## One extra condition

[vm-00355](../00355-scramble/README.md) showed how a shuffled recording could be admitted because it was far from familiar keys. We changed only this exception. For the final 24 frames in each completed 32-request block, compare mean absolute pixel change over one tick with change over eight ticks. Admit the exception only when twice the first value is smaller than the second. The original strict consistency rule remains sufficient by itself. The comparison uses the existing image history.

We repeated both previous paths from the vm-00332 bank and shuffled the same 4,096 observations in 512 groups of eight with seed 371. Each path began with the same preceding 31 E images. No switch information, training or replay.

## Decisions

| Order | Preserved steps | Tests | Distance passes | Continuity vetoes | Release | Proposed steps | Would retain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 4095 | 2 | 1 | 0 | 75 | 4033 | 3968 |
| Random | 2 | 127 | 127 | 127 | — | 11 | 0 |
| Chunks | 3584 | 2 | 1 | 0 | 75 | 4033 | 3968 |

None passed strict consistency. Random never reached the required ratio of more than two. Its largest eight-tick to one-tick ratio was 1.323. The 11 proposed E updates in Random were on mixed windows at the start and would all be discarded. The ordered choices and proposed training steps stayed identical to vm-00355.

The first two opportunities per path are below. Differences are on the 0–255 scale and share the same 24 target images.

| Order | Tick | One tick | Eight ticks | Ratio | Isolated | Release |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 43 | 0.4538 | 1.2427 | 2.74 | False | False |
| Ordered | 75 | 0.5758 | 2.0850 | 3.62 | True | True |
| Random | 43 | 2.0197 | 2.3588 | 1.17 | True | False |
| Random | 75 | 2.0850 | 2.3340 | 1.12 | True | False |
| Chunks | 43 | 0.5970 | 2.0192 | 3.38 | False | False |
| Chunks | 75 | 0.5722 | 2.3020 | 4.02 | True | True |

The groups preserved 3,584 of 4,095 transitions. At tick 75, 21 of 24 one-step comparisons were within the original sequence. The few jumps at clip boundaries had little effect on the mean. The longer comparison often spanned different clips, helping the ratio reach 4.02, even higher than the real movie's 3.62. Reordering groups leaves some meaningful local motion, but the policy could already spend its slot before seeing the intended continuous world.

## Checks and limits

The audit checked both reference paths, reconstructed grouped inputs, verified temporal comparisons and reproduced each choice and proposed write. All 150 tests passed. No gradient step was taken. The outcomes say nothing about resulting forecast accuracy. Request blocks overlap in their underlying histories. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00300, vm-00332 and vm-00355, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

All three paths run on CPU.

A clean export of `exp/vm-00356` matched the source manifest and passed 150 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Check the largest one-tick jump instead of the average. Count every later opportunity to falsely release as well as the first decision.
