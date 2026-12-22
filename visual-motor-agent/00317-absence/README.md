# vm-00317 · Can the model remember D without seeing it for 240,000 ticks?

**Complete · 2026-12-22.** Source `exp/vm-00317` · [Plan](../tasks/00332-absence.md) · [Recording](../dev/absence_inputs.py) · [Routing](../dev/absence_route.py) · [Training](../dev/absence_train.py) · [Scoring](../dev/absence_eval.py) · [Verification](../dev/absence_check.py) · [Makefile](Makefile)

**Yes. D held at 88.05% with a 31-tick pause after each writer change. Continuous learning dropped it from 88.05% to 0.98%.** Visual lookup picked the original D slot on every D history in both arms. The pause kept its parameters untouched. The control made 4,776 updates to them while seeing only A and Discs. Its correct D predictions fell from 12,623 to 141 out of 14,336 letters.

[Watch the switches and the return to D](/home/user/data/research/visual-motor-agent/exp_00317/videos/forecast.mp4) · [Scores, update counts and parameter changes](/home/user/data/research/visual-motor-agent/exp_00317/summary.json)

![Retention by checkpoint and updates sent to D during its absence](images/accuracy.png)

## What disappeared

We resumed the 48k Steady checkpoint from [vm-00315](../00315-steady/README.md). The A rule shifts a board one cell and D substitutes its letters. After learning both alongside moving Discs, the model saw only A and Discs for another 240,000 ticks. It received 80 fresh blocks of 2,500 A frames and 500 Discs frames, with seed 332, new boards and seven ticks per board. The previous recording ended in motion. We carried its last 31 frames and writer choices into the continuation. The first update opportunity used those 31 frames and the very first new frame. There were no resets between blocks.

We kept the frozen [vision](../00222-duration/README.md), 2,683,392 shared Transformer weights, three sets of 15,808 private values and their AdamW moments and clocks. Each slot remained writable. The router retained its accumulated visual keys and familiarity counts. The opening private state, forecast files and scores in both arms matched the parent byte for byte.

* **Steady** continued the previous rule. It trains on the latest completed window of 24 inputs and eight observed targets only when the last 32 choices of writer agree. A change restarts the 31-tick pause.
* **All** switched off that pause at the start of the absence. It trains once per tick. Both arms learned D with the pause before this comparison began.

Both used the same RTX 4090, learning rate 0.00030, observations, proposed writers and visual lookup decisions. Neither received switch labels, replay or a D example for training. Independent tests for D used copies of the saved states, leaving the training stream and router untouched. The last test measures the first predictions on D before any update back on that rule.

## The first 101 misplaced updates

The control assigned the first 29 completed examples to D's slot. All 29 straddled the change from motion to A. At tick 500, D was already down from 88.05% to 74.35%. By tick 6,000 the same slot had received four groups of updates.

| Additional ticks | Transition | Updates to D under All |
| --- | --- | ---: |
| 1–29 | Discs → A | 29 |
| 2,501–2,521 | A → Discs | 21 |
| 3,001–3,028 | Discs → A | 28 |
| 5,501–5,523 | A → Discs | 23 |

All 101 windows contained two worlds. Forced D accuracy had fallen to 12.25%. Testing the original D slot directly rules out a failure to find the right slot as an explanation for this drop. Steady still scored 88.05%. This affected easy cases too. When at least two frames of the current board were visible in the input, the control went from 12,216 of 12,288 correct D letters to 1,697 of 12,288.

## Why the pause protected D

The frozen starting predictor from vm-00241 marks an example unfamiliar if its observed error exceeds the [calibrated maximum](../00300-envelope/README.md). At the start, slot two had 20,719 committed unfamiliar observations and zero familiar ones. The other slots had 19,562 and 7,620 familiar observations and zero unfamiliar ones. With all slots occupied, the [selection rule](../dev/familiarity_run.py) admits only slots whose majority matches the current mark, so these majorities reinforce themselves. Every unfamiliar observation went to slot two. Visual similarity decided between the two familiar slots, retaining the previous eligible writer when it came within 0.05 cosine similarity of the best match.

The 160 changes of world, including the opening seam, were spaced far apart. Each one appeared in exactly 31 consecutive windows of length 32. If a new choice of slot lasts only while those windows pass through, that slot never trains. A longer run of unfamiliar single-world observations could still cause interference.

Of 4,776 proposals to slot two, 2,292 crossed into A and 1,750 into Discs. Another 728 came from A alone and six from Discs alone. There were 924 separate runs of proposals to this slot. The longest lasted **30 ticks**, short of the 32 needed to learn. Steady therefore gave D zero updates even though it was available for training.

| Arm | Updates to slot 1 | Slot 2 (D) | Slot 3 | Total | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 196,984 | 4,776 | 38,240 | 240,000 | 0 |
| Steady | 187,233 | 0 | 35,590 | 222,823 | 17,177 |

Of those skips, 4,956 were mixed and 12,221 single-world windows. Four mixed updates still went to the A slot. The D slot's values, moments and clock stayed identical under Steady. Although its routing center kept moving, all 896 D histories selected that slot at every reading under both policies. The result demonstrates protection by isolation. With a frozen shared model, an untouched private state and unchanged D retrieval, identical D forecasts follow directly.

## Open scores before a return update

The primary reader uses the nearest committed center from 24 visible frames. Joint counts both A and D correct at +7 on 13,349 positions where the two rules disagree. D counts 14,336 letters at +7. Food measures hits within two pixels at +8 on 2,048 targets. Each cell below gives **joint / D / food** in percent. Directly forcing the D slot gave exactly the D column for both arms.

| Absence ticks | Steady | All | D updates in All |
| ---: | ---: | ---: | ---: |
| 0 | 85.59 / 88.05 / 58.64 | 85.59 / 88.05 / 58.64 | 0 |
| 500 | 85.47 / 88.05 / 58.64 | 72.24 / 74.35 / 58.64 | 29 |
| 3,000 | 85.32 / 88.05 / 60.21 | 37.39 / 39.06 / 60.16 | 50 |
| 6,000 | 85.18 / 88.05 / 58.15 | 11.75 / 12.25 / 58.11 | 101 |
| 12,000 | 85.36 / 88.05 / 60.11 | 8.41 / 8.50 / 60.01 | 202 |
| 24,000 | 85.33 / 88.05 / 59.81 | 7.44 / 12.94 / 59.86 | 469 |
| 48,000 | 85.14 / 88.05 / 58.35 | 2.02 / 4.84 / 58.59 | 874 |
| 96,000 | 84.94 / 88.05 / 59.42 | 0.98 / 3.60 / 58.98 | 2,000 |
| 120,000 | 85.00 / 88.05 / 61.08 | 0.46 / 1.95 / 61.04 | 2,402 |
| 144,000 | 84.88 / 88.05 / 58.59 | 0.73 / 4.12 / 58.74 | 3,095 |
| 168,000 | 84.71 / 88.05 / 60.21 | 0.55 / 2.46 / 60.35 | 3,540 |
| 192,000 | 84.69 / 88.05 / 58.11 | 0.44 / 2.13 / 58.54 | 3,966 |
| 216,000 | 84.90 / 88.05 / 58.45 | 0.16 / 1.56 / 58.64 | 4,371 |
| 240,000 | 84.75 / 88.05 / 60.84 | 0.10 / 0.98 / 60.55 | 4,776 |

The planned test required at least 60% joint, 80% D and 45% food at each of the six readings from 120k through 240k. Both visual and forced D had to stay within two points of their opening scores or improve. Steady passed every check. All failed all six. Its forced and visual D ranged from 0.98–4.12% in this period, while Steady's joint ranged from 84.69–85.00%.

At 240k, Steady scored 86.96% on A and 66.06% on poison. All scored 86.91% and 66.06% respectively. Choosing each forecast by prediction error on already observed frames instead yielded 88.05% D for Steady and 6.19% for All. All 15,808 D parameters differed from their initial values in the control, with an L2 distance of 15.42.

Steady also preserved the old timing weakness. Of 2,048 letters where the input ended on a board's first frame, it got 407 right (19.87%). It got 12,216 of 12,288 right (99.41%) across the other six ages combined.

## Checks and limitations

All 138 tests passed. Starting from a separate source tree, we regenerated the entire recording, clip encodings, frozen probe errors and routing data byte for byte. The audit independently reconstructed the opening state and writer decisions, checked clocks and idle states, replayed the first 1,000 ticks with per-parameter AdamW state and recounted all open scores. It checked sampled forecasts on CPU. We evaluated saved checkpoints while training continued and reused CPU checks only when the source and data fingerprints still matched.

This is a single continuation from an already successful model on a fresh A and Discs recording. The evaluation histories were the established open set. The closed exam stayed sealed. These probes test recognition given a 24-frame history. They do not measure how quickly the live writer would switch on a real return or whether the system could retain another unfamiliar rule.

Use the project environments and the vm-00222, vm-00241, vm-00290, vm-00300, vm-00309 and vm-00315 archives. The main output is `summary.json`. In the individual test files `Key` denotes visual lookup, `Second` forces D's slot and `Auto` chooses by observed prediction error.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Reproduce the runs of proposals to D from the experiment directory.

```sh
../dev/venv/bin/python - <<'PY'
import os
from pathlib import Path
import numpy as np

with np.load(Path(os.environ["OUT"]) / "routing.npz") as f:
    d = f["chosen"] == 1
edges = np.flatnonzero(np.diff(np.r_[False, d, False])).reshape(-1, 2)
lengths = edges[:,1] - edges[:,0]
print(len(edges), lengths.max(), lengths.sum())
print([(int(a+1), int(b)) for a,b in edges if a < 6000])
PY
```

A clean export of `exp/vm-00317` matched the source manifest and passed 138 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Introduce a sustained unfamiliar pattern during D's absence. Keep the pause and measure which slot receives those updates. If they reach D, compare forced accuracy and retrieval before the first return update. That tests the specific limit exposed here.
