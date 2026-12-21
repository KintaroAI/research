# vm-00228 · Does a learned direction survive the opposite world?

**Complete · 2026-12-21.** Source `exp/vm-00228` · [Plan](../tasks/00243-reverse.md) · [Parent](../00226-shift/README.md) · [Training](../dev/shift_train.py) · [Scoring](../dev/shift_scores.py) · [Audit](../dev/shift_check.py) · [Makefile](Makefile)

**One Transformer learned each direction in turn and lost the other.** After 48k ticks of leftward motion, rightward accuracy dropped from 80.93% to 0.26%. Just 6k ticks back on the right brought it to 85.34%, while leftward accuracy fell from 84.47% to 0.27%. The recovery was fast. We found no checkpoint where the model could predict both directions well.

[Watch both directions](/home/user/data/research/visual-motor-agent/exp_00228/videos/forecast.mp4) · [Compare the checkpoints](/home/user/data/research/visual-motor-agent/exp_00228/comparison.html) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00228/summary.json)

![Right and left histories at ages 0 and 6, with the true page and three forecasts at +7](images/forecast.png)

## What changed at the switch?

Each page contains 16 different letters in a shuffled 4 × 4 grid. Every seven ticks the letters move one cell around a ring in reading order. Both observed histories end on **the same page**. The 24 observed frames show which way the letters have been moving. Each forecast covers eight frames together. At +7 the page must have moved exactly once.

We carried forward [Pixels](../00226-shift/README.md), the only model to acquire the rightward rule in the [interface comparison](../00227-symbols/README.md). Its six-layer Transformer, both AdamW moments and update count continued from 45,024 updates. The rightward forecasts at continuation tick 0 matched the parent byte for byte. The [visual system](../00222-duration/README.md) stayed frozen throughout.

Training moved left for 96 episodes of 500 ticks and right for another 12. Each episode began with a fresh permutation and a reset page clock. The model cleared only its observation window. Each complete 32-frame window gave one update on the newest observations. We added 50,652 updates for a total of 95,676. There was no replay, direction label, world ID or optimizer reset.

## How quickly did the skill disappear?

All percentages below score individual letters at +7. Each direction has 14,336 positions across 128 unseen grids and seven display ages. Clear hits satisfy both the letter and legibility checks. Exact pages have all 16 letters right, out of 896 pages per direction.

| Ticks since parent | Training completed | Right % | Left % | Right clear hits % | Left clear hits % | Right exact pages | Left exact pages |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Parent | 80.93 | 0.46 | 77.02 | 0.28 | 529 | 0 |
| 3k | Left 3k | 4.16 | 5.52 | 2.44 | 3.39 | 0 | 0 |
| 12k | Left 12k | 4.40 | 5.39 | 3.03 | 3.85 | 0 | 0 |
| 24k | Left 24k | 5.24 | 6.54 | 3.35 | 4.57 | 0 | 0 |
| 48k | Left 48k | 0.26 | 84.47 | 0.13 | 81.79 | 0 | 601 |
| 50k | Right again 2k | 64.61 | 1.53 | 53.40 | 0.81 | 8 | 0 |
| 54k | Right again 6k | 85.34 | 0.27 | 83.14 | 0.12 | 635 | 0 |

**The old skill was already lost at the first check, 3k ticks in.** Rightward accuracy fell 76.77 percentage points, exceeding the planned ten-point decline and crossing below the 16.25% acquisition threshold. Leftward accuracy was still only 5.52%. At all three checks from 3k through 24k it performed poorly in both directions.

By 48k the left shift met the acquisition test. Its 84.47% beat copying (0%), uniform guessing (6.25%) and the starting left score (0.46%) by more than ten points each. Clear hits improved by 81.51 points, above the two-point requirement. Rightward accuracy had dropped 80.67 points. Neither direction reached the 90% mastery mark.

On returning right, the model regained 64.61% accuracy in 2k ticks. The 6k score **exceeded the starting score by 4.42 points**, above the upper end of the planned ±2-point band. During initial training from scratch the parent had reached only 27.97% by 24k. Fast recovery is consistent with retained useful knowledge. It cannot tell us how much came from the original rule, shared visual skills or optimizer state.

## What did the model predict instead?

At 48k, **82.81% of the right-test letters matched a left shift**. Only 0.31% repeated the last letter in place. After the return, 82.80% of the left-test letters matched a right shift. For a given history the inverse shift also equals the preceding distinct page. Matching it alone cannot distinguish moving the wrong way from retrieving that older page.

| Ticks | Test | Copy last % | Opposite shift % | Correct +1 % | Correct at first shift % | Correct +7 % |
|---|---|---:|---:|---:|---:|---:|
| 0 | Right | 9.31 | 0.47 | 82.42 | 51.01 | 80.93 |
| 0 | Left | 0.71 | 81.21 | 17.48 | 1.08 | 0.46 |
| 48k | Right | 0.31 | 82.81 | 24.95 | 0.50 | 0.26 |
| 48k | Left | 9.28 | 0.15 | 81.88 | 57.34 | 84.47 |
| 54k | Right | 8.01 | 0.21 | 79.93 | 60.03 | 85.34 |
| 54k | Left | 0.21 | 82.80 | 27.80 | 0.52 | 0.27 |

Copy and opposite matches are measured at +7. At +1, copying alone gets 85.71% because six of the seven ages still show the last page. The first shift occurs at +7 minus the age of that page. Timing remained uneven. At 48k the leftward +7 scores by age 0 through 6 were 6.93%, 87.40%, 99.90%, 100%, 100%, 100% and 97.02%. True-clip reconstruction at +7 averaged 89.38% left and 89.57% right, both below the 95% vision check.

An additional comparison matched the two histories by current grid, age and cell. At 48k the model gave **the left answer under both histories in 11,627 cells** (81.10%). It gave the correct answer for each history in just 17 cells. At 54k it gave the right answer under both histories in 11,686 cells (81.52%) and answered both correctly in 18. Changing the evidence about direction rarely elicited both correct responses.

### Which input page best explains the errors?

We also checked a simple explanation after seeing the results. At 48k, shift the **second-to-last input frame** one cell left, regardless of the history. This matches 26,588 of the 28,672 predicted letters across the two tests (92.73%). Applying the same shift to the last input matches 83.64%. Copying a single fixed frame from the 24 observations does best at eight ticks before the last input, with 46.57% agreement. These percentages measure agreement with the model's guesses. The accuracy scores above use the true future.

Only at age 0 do the last two inputs differ. At that age, shifting the second-to-last frame left matches 68.51% of predictions. Shifting the last frame left matches 4.83%. The analogous right shift of the second-to-last frame matches 88.33% across all ages before reversal and 92.16% after the return. This offers a possible explanation for age 0 errors. The output comparison alone cannot establish which frames the Transformer uses internally.

## Paired changes

Each row follows the same 14,336 positions within one test. The last two rows compare the saved forecasts directly across the return. All earlier rows use the continuation start as the reference.

| Test | Interval | Stayed correct | Became correct | Became wrong | Stayed wrong |
|---|---|---:|---:|---:|---:|
| Right | 0 to 48k | 14 | 23 | 11,588 | 2,711 |
| Left | 0 to 48k | 37 | 12,072 | 29 | 2,198 |
| Right | 0 to 54k | 11,423 | 812 | 179 | 1,922 |
| Left | 0 to 54k | 19 | 19 | 47 | 14,251 |
| Right | 48k to 54k | 16 | 12,219 | 21 | 2,080 |
| Left | 48k to 54k | 20 | 18 | 12,089 | 2,209 |

This is evidence of catastrophic forgetting in the predictor's behavior with fixed vision. The run used one seed and the same open recordings for selection and evaluation. The seven ages are correlated. Training and evaluation grids were disjoint even up to rotation. The final exam stayed closed. There was no same-direction continuation control to measure drift over time, and no test of whether the model can learn both rules under mixed training.

## Reproduction

Use the archived vm-00226 checkpoint and vm-00222 vision weights. The Makefile reads them from the experiment data directory through `PARENT` and `VISION`. From this directory run the following commands.

```sh
export OUT="$(mktemp -d)"
export CARD=1
make test parity
make run score
make tables check media
make verify
```

The optimizer matched 32 reference updates. The independent audit checked the parent state, training windows, grids, clocks, sampled forecasts and readouts. To reproduce the additional comparisons from `../dev`, set `OUT` to the completed run and use the saved forecasts.

```python
import os
from pathlib import Path
import numpy as np
from shift_data import exam
from shift_scores import GLYPHS, paired, predictions, targets

folder = Path(os.environ["OUT"]) / "Run"
right, left = [targets(t)[0][:, :, 0] for t in ("right", "left")]
past = np.stack([GLYPHS[exam(t)["history"]] for t in ("right", "left")])
for tick, direction in ((0, 1), (48000, -1), (54000, 1)):
    a, b = [predictions(folder / f"{t}_forecast_{tick}.npz", "Pixels")
            ["external"][0][:, :, 0] for t in ("right", "left")]
    hits = (a == right, b == left)
    print(tick, ((a == left) & (b == left)).sum(),
          ((a == right) & (b == right)).sum(), (hits[0] & hits[1]).sum())
    guesses = np.stack([a, b])
    for frame in (-1, -2):
        match = guesses == np.roll(past[:, :, :, frame], direction, axis=-1)
        print(frame, match.sum(), match.mean(), match[:, 0].mean())
    copies = (guesses[:, :, :, None, :] == past).sum((0, 1, 2, 4))
    print("Best lag and matches", 23 - copies.argmax(), copies.max())
    if tick == 48000:
        before = hits
    elif tick == 54000:
        print([paired(x, y) for x, y in zip(before, hits)])
```

A clean export of `exp/vm-00228` matched the recorded source and configuration hashes, passed all 57 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summary, figure, movie and interactive comparison.

## Next

Try alternating the two directions by episode with the same single predictor and no replay. Test the same current page under opposite histories. If both answers improve together, we can use the interval between switches to study retention. If the model still gives one direction for both, first investigate whether it can use the direction evidence in its history.
