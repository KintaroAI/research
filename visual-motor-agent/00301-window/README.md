# vm-00301 · Wait for a full window before deciding who learns

**Complete · 2026-12-22.** Source `exp/vm-00301` · [Plan](../tasks/00316-window.md) · [Probes](../dev/window_inputs.py) · [Assignments](../dev/window_run.py) · [Independent checks](../dev/window_check.py) · [Makefile](Makefile)

**Matching the prediction check to the training history raised assignment passes from 6 to 18 out of 18.** On the seed 315 stream, extending the input from 16 to 24 frames removed all 179 false alarms on familiar A episodes with exactly the same targets. Full still made occasional errors in the two older sets of episodes.

[Watch examples across starting phases](/home/user/data/research/visual-motor-agent/exp_00301/videos/route.mp4) · [All assignments and counts](/home/user/data/research/visual-motor-agent/exp_00301/summary.json)

![Three checks on the same episode and the effect of adding earlier frames](images/accuracy.png)

## Timing

Keep [vm-00300](../00300-envelope/README.md)'s maximum recent error of 0.0341093 as the boundary for familiarity. The same frozen vm-00241 predictor and vm-00222 vision compute every probe. The visual key always comes from frames 1–24. The familiarity mark helps decide which slot **would learn** from a completed example. The first update for the sample can only occur when its frame 32 arrives. Frame numbers below are relative to the sample. With offsets of zero to six frames, Full and Short become available at episode frames 32–38.

| Check | Input | Observed target | Decision available |
| --- | --- | --- | ---: |
| Early | 1–16 | 17–24 | 24 |
| Short | 9–24 | 25–32 | 32 |
| Full | 1–24 | 25–32 | 32 |

Early and Short differ in the position of the sample. Short and Full differ only in input length. We used the same [compatibility and visual matching rule](../00299-familiarity/README.md) in each arm, adding one key and one familiarity mark per episode.

**Future forecasts cannot use these targets.** The separate open identification test uses the 24 visible frames alone. It compares one key to occupied slot centers without a familiarity mark, previous assignment or future frame. This is a different readout from vm-00300. Only the writer choices of Early must reproduce Maximum.

## Assigning 1,632 episodes per schedule

Each sample set supplies six permutations of three initial blocks followed by a return to D. To pass, at least 99% of the episodes must map to the intended slots under a single permutation, with no streak longer than two mistakes and at least 95% final open identification per world.

| Sample set | Early correct | Short correct | Full correct | Worst streak Early / Short / Full | Full open A of 896 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original start | 1,632 | 1,620 | 1,625 | 0 / 1 / 1 | 890 |
| Original boards, random starts | 1,300–1,440 | 1,334–1,442 | 1,631 | 71 / 12 / 1 | 891 |
| Seed 315, random starts | 1,157–1,458 | 1,153–1,453 | 1,632 | 250 / 468 / 0 | 889 |

Full passed every order, including zero writer errors on all six seed 315 orders. It identified all 896 open D histories and all 1,024 motion histories at each final reading. Early and Short passed only the original aligned orders. Full met the additional requirements of at most two writer errors per seed 315 order and more passing conditions than Short.

In the D, motion, A order, Full first used slots at zero-based episode indices 0, 192 and 672 for every sample set. It sent every D episode to slot zero and every motion episode to slot one. In the A visit it sent 7, 1 and 0 episodes respectively to slot zero and the rest to slot two. The final D visit always returned to slot zero. Changing the block order can move recruitment early. With A first followed by D and motion at the original start, the second slot opened on the 44th A episode (index 43). The lone error in the older random-start orders repeated one of the seven original errors, on A episode 288 at offset zero.

## What changed inside a history?

All checks marked every D episode unfamiliar and every Discs episode familiar across the three sets. A supplied the differences.

| Sample set | A marked unfamiliar, Early | Short | Full |
| --- | ---: | ---: | ---: |
| Original start | 0 | 12 | 7 |
| Original boards, random starts | 192 | 190 | 1 |
| Seed 315, random starts | 174 | 179 | 0 |

At seed 315, shifting the target removed 96 false alarms and introduced 101. Adding the earlier frames to that shifted check removed all 179 and introduced none. On the ninth A episode, for example, Early scored 0.08079, Short 0.03734 and Full 0.02434. Only Full cleared the familiarity test on this episode.

## Verification and limits

An independent calculation reconstructed the windows, including the seed 315 motion sequence, matched the keys and probe losses, verified all 54 assignment streams and open counts, and confirmed that Early exactly reproduced the earlier Maximum writers. All 54 tests passed. The closed exam stayed sealed.

The observations were already used in earlier experiments. This result tests the context-length explanation and supplies a training candidate. We have not measured how much a wrong episode costs with learning enabled. The result depends on known episode starts, a supplied predictor with two familiar skills and a clean third rule.

Use the CPU environment with archives from vm-00222, vm-00241, vm-00243, vm-00290, vm-00299 and vm-00300.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00301`. That export passed 54 tests and reproduced the media again.

## Next

Test whether requiring repeated evidence avoids the seven isolated errors. Apply the actual updates to a shared Transformer with independent small sets of writable values and measure retention before returning to D.
