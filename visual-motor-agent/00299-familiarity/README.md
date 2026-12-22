# vm-00299 · Can a familiar prediction guide the first assignment?

**Complete · 2026-12-22.** Source `exp/vm-00299` · [Plan](../tasks/00314-familiarity.md) · [Probe](../dev/familiarity_inputs.py) · [Routing](../dev/familiarity_run.py) · [Checks](../dev/familiarity_check.py) · [Makefile](Makefile)

**Asking whether the model beat a simple repeat failed all 12 conditions.** The decision varied with where the 24-frame sample began. An error threshold chosen from open examples separated D from the other worlds. Visual keys separated A from Discs. Together they got every assignment right in every order. That is a development control. We still need a way to set the threshold without those examples.

[See the decisions](/home/user/data/research/visual-motor-agent/exp_00299/videos/route.mp4) · [Per-visit assignments and open tests](/home/user/data/research/visual-motor-agent/exp_00299/summary.json)

![Three ways to decide whether a new observation belongs with an existing group](images/accuracy.png)

## One extra bit of information

The original vm-00241 predictor at 960k can handle A and Discs. It struggles with D. Freeze it alongside the vm-00222 encoder. Given 24 observed frames, ask it to forecast 17–24 from 1–16. Add the latent and unrounded pixel mean squared errors on those eight frames.

- **Relative** marks the history unfamiliar if the predictor fails to beat repeating the latest four-frame latent clip twice and decoding that repetition.
- **Absolute** marks it unfamiliar if the error exceeds 0.125. We chose this value from the gap between the maximum A error (0.0962) and minimum D error (0.1540) on the existing open histories.
- **Visual** uses the same assignment logic without the familiarity check.

Each of three slots stores a sum of unit visual keys, a count and an unfamiliar count. Prefer those with a matching majority. A tie counts as familiar. Claim a free slot if none matches or the best compatible cosine is below 0.50. When all are occupied and none matches, use the visual choice. Keep the previous eligible writer if its cosine is within 0.05 of the best. Update the chosen sum and counts after each assignment. Each open query uses the current slots independently, without changing them.

As in [vm-00290](../00290-spread/README.md), the controller sees only the first 24 images of each 500-frame episode or a sample starting zero to six frames later. Each phase uses the same six permutations of the initial D, motion and A blocks, followed by a D return. These orders reuse data. There are no model updates. The probe costs one additional short prediction per history. Relative also decodes the repeated clip.

## Results

The scoring process maps the three slots to the three worlds once per stream. To pass, at least 99% of episode assignments must be right with no more than two errors in a row, and the final slots must identify at least 95% of open histories for **each** world. Rates below refer to assignment, independent of forecast quality.

| Method | First frame, correct of 1,632 | Random start, correct | Worst streak, first / random | Within-visit changes, first / random | Passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visual | 1,152 | 1,152 or 1,627 | 480 / 480 | 0 / 0 or 3 | 0 / 12 |
| Relative | 1,631 | 1,318 | 1 / 7 | 2 / 329 | 0 / 12 |
| Absolute | 1,632 | 1,632 | 0 / 0 | 0 / 0 | 12 / 12 |

Absolute claimed a slot on the first episode of each new world. With D, Discs and A in that order the zero-based first uses were 0, 192 and 672. It routed all 896 A, 896 D and 1,024 motion queries correctly at the last reading of every order.

Visual frequently put A and D together. At the original start it never used the third slot. With the random start it made only five mistakes when D came before A, including a streak of three. Otherwise it missed all 480 A episodes.

**The repeat baseline was sensitive to timing.** Neither predictor comparison marked any A or Discs histories unfamiliar. Relative marked 671 of 672 D episodes at the original start. On the exceptional D episode the model narrowly beat repeating, with error 0.17288 versus 0.17349. This sent one episode in the final D visit to A.

At random starts in the D, Discs, A order, Relative first used the slots at indices 0, 1 and 192, compared with 0, 192 and 675 for Visual and 0, 192 and 672 for Absolute. Relative marked only 358 D episodes. Of the opening 192 D episodes, 86 went to the wrong slot. The return had 228 wrong of 480. In every order and at both phases only 453 of the 896 open D histories found the D slot. All open A and motion choices were correct.

| Extra frames before the sample | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random-start D histories | 84 | 109 | 104 | 105 | 92 | 85 | 93 |
| Relative marks unfamiliar | 84 | 109 | 104 | 31 | 5 | 0 | 25 |

The old predictor gave useful evidence of unfamiliarity, but evaluating it against a changing repeat baseline erased much of that information. Absolute marked every D episode in both phases and every open D history.

## Checks and limits

An independent implementation recomputed the keys, model errors and repeat errors and checked all 36 assignment streams including the open choices at each visit end. All 29 tests passed. No closed exam data were used. The settings share one previously trained predictor and one set of episodes. These results do not show that the weights can learn safely from the proposed assignments, or that the selected threshold would carry to another model.

Use the project CPU environment with the vm-00222, vm-00241, vm-00243 and vm-00290 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00299`. That export passed 29 tests and reproduced the media again.

## Next

Use the training errors incurred by the original predictor to set a limit before processing new episodes. Check whether the limit transfers across a change in context length from 24 frames in training to 16 in the probe.
