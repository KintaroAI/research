# vm-00231 · Does alternating after each update help?

**Complete · 2026-12-21.** Source `exp/vm-00231` · [Plan](../tasks/00246-interleave.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**Alternating after each update led to much earlier success on this run.** At 96k ticks the predictor got 50.71% of cells right under both histories, versus 0.38% for 500-tick visits. By 480k the gap was just 0.24 percentage points. Two live streams made early learning easier here, with no clear advantage in final accuracy.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00231/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00231/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00231/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00231/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Train two live streams in parallel. At each offset, train once on the newest right window, then once on the newest left window. The observation histories remain separate. Count both 500-tick episodes as 1,000 ticks of training exposure. The initialization, 960 episode hashes and set of 450,240 windows matched [vm-00230](../00230-long-alternation/README.md). The optimizer sees the examples in a different order. This control requires access to both streams at the same time. It used the RTX 3090, while the references used the RTX 4090.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last indicates the most recent update. Both streams end together, with left trained second. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 24000 | L | 6.40 | 6.70 | 0.19 | 0.09 | 0 | 2.32 | 2.71 |
| 48000 | L | 26.40 | 25.88 | 2.59 | 0.89 | 0 | 16.24 | 16.20 |
| 72000 | L | 36.02 | 42.34 | 10.99 | 6.94 | 0 | 17.24 | 22.40 |
| 95000 | L | 68.28 | 69.06 | 51.05 | 43.72 | 31 | 7.03 | 7.26 |
| 96000 | L | 69.15 | 67.79 | 50.71 | 44.73 | 36 | 8.90 | 8.07 |
| 192000 | L | 87.83 | 87.47 | 85.32 | 84.10 | 659 | 0.12 | 0.13 |
| 288000 | L | 89.09 | 89.11 | 86.74 | 85.54 | 744 | 0.10 | 0.12 |
| 384000 | L | 89.41 | 89.48 | 87.05 | 85.84 | 758 | 0.07 | 0.09 |
| 479000 | L | 89.42 | 89.79 | 87.12 | 85.87 | 766 | 0.08 | 0.12 |
| 480000 | L | 89.15 | 89.20 | 86.80 | 85.83 | 764 | 0.08 | 0.12 |

## Reading the result

At 96,000 ticks paired accuracy was 50.71% against 0.38% in [vm-00229](../00229-alternate/README.md). The result is a material gain. At 480,000 ticks paired accuracy was 86.80% against 86.56% in [vm-00230](../00230-long-alternation/README.md). The result is below the ten-point margin for a material difference.

Both comparisons use equal numbers of windows at the shared endpoint. The two final checks here both follow a left update, a thousand ticks apart. They measure stability across recent training, without comparing opposite visit endings. Device-dependent numerical differences may also affect the trajectory. Treat any difference below ten points as inconclusive.

With both adjacent checks required, 96,000 ticks passed reliability and failed the strong criterion. 480,000 ticks passed reliability and passed the strong criterion.

At 480,000 ticks, the model solved both histories for 12,444 of 14,336 cells and 764 of 896 whole grids. The highest observed joint rate was 87.12% at tick 479,000. At the final save, the two histories received the same rightward answer in 0.08% of cells and the same leftward answer in 0.12%. Across display ages, paired accuracy ranged from 7.81% to 100.00%.

### Does waiting one more tick help?

We checked an additional question after seeing the age breakdown. At age 0 the input page has just changed. The same new target is due at +7 and +8. With individual updates, joint accuracy at this age jumped from **160 of 2,048 cells (7.81%) to 1,203 (58.74%)** over those two predictions. For 500-tick visits it went from 128 (6.25%) to 1,118 (54.59%). Both forecasts were made together, without another observation or any further learning. The change shows a strong dependence on timing. It cannot by itself identify whether the encoder, predictor or decoder is responsible.

To repeat this additional comparison from the project’s `dev` directory with the archived 480k runs, use the public glyph reader and the same phase and position on each side.

```python
from pathlib import Path
import numpy as np
from folio_eval import decode
from shift_data import exam
from shift_scores import GLYPHS

for number in (230, 231):
    folder = Path.home() / f"data/research/visual-motor-agent/exp_{number:05}/Run"
    hits = []
    for test in ("right", "left"):
        with np.load(folder / f"{test}_forecast_480000.npz") as archive:
            frames = archive["pixels"][0, :, -2:]
        ids, _ = decode(frames, np.broadcast_to(np.arange(16), (128, 2, 16)))
        target = GLYPHS[exam(test)["future"][0, :, -2:]]
        np.testing.assert_array_equal(target[:, 0], target[:, 1])
        hits.append(ids == target)
    print(number, (hits[0] & hits[1]).sum((0, 2)))
```

The lowest accuracy across the last two checks was 89.15% on the right at tick 480000. The lower joint score was 86.80%.

**Reliable use of direction passed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance passed.** This requires 70% per direction and 60% joint at both checks.

At 479,000 ticks the acquisition results were right pass and left pass. At 480,000 ticks the acquisition results were right pass and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 479000 | R | 80.70 | 64.49 | 89.42 | 87.12 | 767 | 6.45 | 0.18 |
| 479000 | L | 80.81 | 64.80 | 89.79 | 87.17 | 767 | 6.26 | 0.13 |
| 480000 | R | 81.12 | 63.66 | 89.15 | 87.09 | 767 | 6.68 | 0.15 |
| 480000 | L | 81.19 | 63.86 | 89.20 | 87.02 | 765 | 6.60 | 0.13 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 479000 | 0 | 25.98 | 28.56 | 9.96 | 1.81 | 0 |
| 479000 | 1 | 99.95 | 100.00 | 99.95 | 99.95 | 127 |
| 479000 | 2 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479000 | 3 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479000 | 4 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479000 | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479000 | 6 | 100.00 | 99.95 | 99.95 | 99.37 | 127 |
| 480000 | 0 | 24.12 | 24.56 | 7.81 | 1.56 | 0 |
| 480000 | 1 | 99.95 | 100.00 | 99.95 | 99.90 | 127 |
| 480000 | 2 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 3 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 4 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 6 | 100.00 | 99.85 | 99.85 | 99.37 | 125 |

The same frozen encoder and decoder recover 89.57% right and 89.38% left given the true future clips. This misses the 95% vision target. It measures reconstruction separately from forecasting. One seed and one rule give an exploratory result. The open grids were checked for overlap with all training pages up to rotation. The final exam stayed closed.

## Reproduction

A fresh six-layer seed 1 predictor used [frozen vision](../00222-duration/README.md), AdamW at 0.00003 with zero weight decay, and summed mean squared errors in codes and pixels. We reset the observation window and page clock every 500 ticks. We kept the predictor weights and both moments across episodes. The newest complete 32-frame window trained once for 450,240 updates over 960 episodes. No replay, labels, world ID or phase input entered training.

Use the archived vm-00222 vision weights. From this directory run the following commands.

```sh
export OUT="$(mktemp -d)"
export CARD=0
make test parity
make run score
make tables check media
make verify
```

The independent CPU audit rebuilds the training pages, checks the optimizer clocks and saved inputs, samples predictions and recounts every score from the stored forecasts.

A clean export of `exp/vm-00231` matched the recorded source and configuration hashes, passed all 104 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Test retention after withdrawing one direction for 240k ticks. Compare interruptions beginning after 192k and 480k ticks of single-stream alternation.
