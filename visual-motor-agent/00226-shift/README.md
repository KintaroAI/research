# vm-00226 · Can a single Transformer predict a deterministic page?

**Complete · 2026-12-21.** Source `exp/vm-00226` · [Plan](../tasks/00241-shift.md) · [World](../dev/shift_data.py) · [Training](../dev/shift_train.py) · [Scores](../dev/shift_scores.py) · [Audit](../dev/shift_check.py) · [Makefile](Makefile)

**The Transformer learned to shift letters on pages it had never seen.** At 48k ticks it predicted 80.93% of the letters correctly seven ticks ahead and got all 16 letters right on 529 of 896 pages (59.04%). Timing mattered. Ages 0 and 1 accounted for 2,564 of the 2,734 errors.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00226/videos/forecast.mp4) · [Explore the ages and checkpoints](/home/user/data/research/visual-motor-agent/exp_00226/comparison.html) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00226/summary.json)

![Last input, true page, reconstruction and forecast at +7 for ages 0, 2, 4 and 6](images/forecast.png)

## A rule that copying cannot solve

We replaced the Shakespeare text in [vm-00225](../00225-hold/README.md) with a shuffled 4 × 4 grid containing one of each letter from ‘a’ to ‘p’. Every seven ticks each letter moves one cell to the right in reading order, crossing row boundaries and wrapping from cell 16 to cell 1. Shifting within each row would repeat the page after four moves, letting the model copy an earlier frame. With a single ring of 16 cells, the next page never appears in the 24 observed frames.

The model predicts eight frames together. If the last observed page has age *p* from 0 to 6, the first shift occurs at +7−*p*. **At +7 every case requires exactly one shift.** Copying the last frame or shifting left scores zero. Shifting right scores 100%. A uniform guess among the 16 letters averages 6.25%.

## How much did it learn?

Each row scores 14,336 cells at +7. Clear hits require a correct and legible letter. The last two columns count matches to the old letter at that position or to a one-step shift in the opposite direction.

| Ticks | Correct | Exact % | Clear hits % | Exact pages / 896 | Copy % | Left % |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 25 | 0.17 | 0.05 | 0 | 75.36 | 18.62 |
| 3k | 243 | 1.70 | 0.84 | 0 | 42.40 | 13.11 |
| 12k | 96 | 0.67 | 0.52 | 0 | 67.72 | 16.13 |
| 24k | 4,010 | 27.97 | 16.35 | 0 | 11.60 | 5.04 |
| 48k | 11,602 | 80.93 | 77.02 | 529 | 9.31 | 0.47 |

**The run passed the planned acquisition test.** Exact accuracy beat copying by 80.93 percentage points, uniform guessing by 74.68 and initialization by 80.75. Each margin had to reach ten points. Clear hits improved by 76.97 points against a two-point requirement. The model remained 19.07 points short of perfect. Mastery required over 90% correct.

On the same cells, 17 were right at both initialization and 48k, 11,585 became correct, eight became wrong and 2,726 stayed wrong. At 48k, 11,042 letters were clear hits and 500 pages had all 16 letters clear and correct. The reader returned 86 blanks. Only 68 guesses matched the left shift, compared with 1,335 matches to the previous page.

## When does the model shift?

At +1, copying scored 85.71%, ahead of the model’s 82.42%. Only age 6 required a shift that soon, and the model got 99.56% right there. At age 5, the model often shifted early. At +1, 1,447 of 2,048 cells already matched the page due at +2. This last count comes from a separate read of the saved forecasts.

Each age has 2,048 cells. All scores below are exact character percentages at 48k. Reconstruction passes the true future through the frozen visual system.

| Age | First shift | Forecast +1 | Copy +1 | Forecast at shift | Forecast +7 | Rebuilt at shift | Rebuilt +7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | +7 | 100.00 | 100.00 | 4.64 | 4.64 | 27.93 | 27.93 |
| 1 | +6 | 100.00 | 100.00 | 69.58 | 70.17 | 100.00 | 100.00 |
| 2 | +5 | 99.95 | 100.00 | 98.83 | 99.02 | 94.73 | 100.00 |
| 3 | +4 | 98.93 | 100.00 | 0.44 | 100.00 | 0.10 | 100.00 |
| 4 | +3 | 73.63 | 100.00 | 3.47 | 100.00 | 27.93 | 100.00 |
| 5 | +2 | 4.88 | 100.00 | 80.57 | 100.00 | 100.00 | 100.00 |
| 6 | +1 | 99.56 | 0.00 | 99.56 | 92.68 | 94.73 | 99.07 |
| All | — | 82.42 | 85.71 | 51.01 | 80.93 | 63.63 | 89.57 |

The visual system handles four frames together. At age 3, the first future clip has three old frames and one shifted frame. Both forecast and reconstruction scored below 1% on that first shifted frame. At +7, inside a clip containing only the new page, both reached 100%.

**Vision missed the 95% reconstruction check.** At +7 it recovered 12,841 letters (89.57%) and 749 whole pages. At age 0 even reconstruction struggled, while at age 1 it was perfect and the forecast reached only 70.17%. This comparison cannot isolate the cause of each error or set a hard ceiling on forecasting.

## Method and limits

We reused the frozen [80k visual system](../00222-duration/README.md) and the same fresh seed 1 six-layer Transformer as vm-00225. Each of 96 episodes began with a new permutation. History and the page clock reset every 500 ticks. Each episode supplied 469 consecutive 32-frame windows for 45,024 updates in total. Each update used the newest window once, without replay, letter labels, phase input or world ID. AdamW used a learning rate of 0.00003, zero weight decay and the sum of mean squared errors in latent codes and pixels.

Each open recording (1001 and 3001–3003) supplied 32 held-out grids. All 128 were distinct even under rotation and disjoint from training. The seven ages reuse the same grids and are correlated. The final exam stayed closed. The reader compares each 16 × 16 cell with 65 glyphs and blank paper. Ties count as blank. Clear hits require cell RMSE at most 20% of the ink-to-paper contrast. This one-seed pilot tests a fixed visual rule. It says little about predicting natural text.

## Reproduction

Use the archived visual weights from vm-00222. From this directory run the following commands in a fresh output folder.

```sh
export OUT="$(mktemp -d)"
export CARD=1
make test parity
make run score
make tables check media
make verify
```

Weights and moments matched a per-parameter AdamW reference over 32 updates. The independent CPU audit checked rotations, inputs, clocks, optimizer states, sampled predictions and every reported count from the saved pixels.

A clean export of `exp/vm-00226` matched the recorded source and configuration hashes, passed all 57 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summary, figure, movie and interactive comparison.

## Next

Repeat the same sequence with [directly encoded letters](../tasks/00242-symbols.md). Take the stronger qualifying predictor into the [direction reversal test](../tasks/00243-reverse.md) and measure what remains of the right shift after training on the left shift.
