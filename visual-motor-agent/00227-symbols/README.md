# vm-00227 · Direct letters against rendered pages

**Complete · 2026-12-21.** Source `exp/vm-00227` · [Plan](../tasks/00242-symbols.md) · [Pixels reference](../00226-shift/README.md) · [World](../dev/shift_data.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/shift_scores.py) · [Audit](../dev/shift_check.py) · [Makefile](Makefile)

**The fixed letter interface reconstructed every target perfectly, yet its Transformer predicted only 7.41% of shifted letters correctly.** The model using the frozen visual system reached 80.93% on the same targets. Reading the letter model's 16 scores directly gave just 1.24% correct. Its most common behavior was to repeat a recent frame.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00227/videos/forecast.mp4) · [Explore phases and checkpoints offline](/home/user/data/research/visual-motor-agent/exp_00227/comparison.html) · [All scores](/home/user/data/research/visual-motor-agent/exp_00227/summary.json) · [Paired outcomes](/home/user/data/research/visual-motor-agent/exp_00227/comparison.json)

![Four held-out grids with the last input, actual shift, reconstruction and Symbols forecast at +7](images/forecast.png)

## A shift that copying cannot predict

Each 4 × 4 page contains the letters a through p exactly once. Every seven ticks they move one cell to the right in reading order, wrapping from the last cell to the first. The model observes 24 frames and predicts eight together. At age *p* from 0 to 6, the last page has appeared *p* + 1 times. The shift first appears at +7−*p*. At **+7** it has happened exactly once for every age.

We tested 128 held-out shuffles from four open recordings at all seven ages. That gives 896 pages and 14,336 cells per horizon. The seven views of a shuffle are related. A uniform guess averages 6.25%. Copying the last input scores 85.71% at +1 because six ages still show the old page. It scores zero at +7.

## Same Transformer, different input and output

**Pixels** uses the [frozen visual system](../00222-duration/README.md). **Symbols** encodes each cell with a one-hot vector of length 16. Stacking four frames in order gives 64 channels at each grid location. The renderer starts with the mean glyph and adds the weighted deviations of the 16 glyphs from that mean. A one-hot input recovers the exact letter. Predictions remain continuous during training.

Both runs started with identical six-layer Transformer weights and fresh AdamW state on seed 1. They saw the same 96 shuffled episodes of 500 ticks. Each completed 32-frame window gave one update, for 45,024 updates in 48k ticks. Both minimized the sum of mean squared errors in code space and rendered pixels. Changing the interface changes both mappings and the meaning of a code error. This one run per interface cannot isolate the encoder, decoder or loss as the cause.

Our primary reader compares rendered cells with 65 glyphs and blank paper. Ties count as blank. A clear hit must be correct and have a pixel root mean square error at most 20% of the ink-to-paper contrast. The separate direct reading chooses the largest of the 16 symbol scores before rendering.

## What changed during training?

All entries are percentages at +7. Clear hits use all target cells as the denominator.

| Ticks | Pixels correct | Pixels clear hits | Symbols correct | Symbols clear hits | Symbols direct |
|---|---:|---:|---:|---:|---:|
| 0 | 0.17 | 0.05 | 0.00 | 0.00 | 0.00 |
| 3k | 1.70 | 0.84 | 0.00 | 0.00 | 0.00 |
| 12k | 0.67 | 0.52 | 0.00 | 0.00 | 0.00 |
| 24k | 27.97 | 16.35 | 0.00 | 0.00 | 0.00 |
| 48k | 80.93 | 77.02 | 7.41 | 1.23 | 1.24 |

At 48k Pixels led by **73.52 percentage points in accuracy and 75.79 in clear hits**, exceeding the two-point requirement on both. Only Pixels met the acquisition rule of ten points over copying, uniform guessing and initialization, plus two points over initial clear hits. Neither reached 90% accuracy.

Passing the true future through the two interfaces separately recovered 100% of Symbols letters and 89.57% of Pixels letters at +7. Pixels fell short of the 95% reconstruction check. The forecasting comparison includes that limitation.

| Paired outcomes at 48k, +7 | Both | Pixels only | Symbols only | Neither |
|---|---:|---:|---:|---:|
| Correct cells | 1,009 | 10,593 | 53 | 2,681 |
| Clear, correct cells | 166 | 10,876 | 11 | 3,283 |
| All 16 cells correct | 0 | 529 | 0 | 367 |
| All 16 clear and correct | 0 | 500 | 0 | 396 |

Symbols produced 1,062 correct rendered letters, including 177 clear hits. The direct reading matched 178 targets. Only **146 cells** were correct by both readings. A continuous mixture can resemble the target glyph even when another letter has the largest individual score.

## Why did the guesses look like copying?

The predictor adds a learned change to the last four-frame clip. At initialization that change is zero, so the forecast repeats the clip twice. The seventh predicted frame therefore starts from the **penultimate input**. At age 0 that input is one shift behind the last page. It looks exactly like a left shift. At ages 1–6 it is identical to the last page.

At every saved checkpoint through 24k, both Symbols readings matched that repeated clip on all 114,688 cells across the eight forecast frames. At 48k, 13,985 of 14,336 direct guesses at +7 still matched the penultimate input, as did 10,280 rendered guesses. An opposite-direction match can therefore come from repeating the previous clip.

| 48k reading | Correct +1 | Correct at first shift | Correct +7 | Last page at +7 | Opposite shift at +7 |
|---|---:|---:|---:|---:|---:|
| Pixels | 82.42% | 51.01% | 80.93% | 9.31% | 0.47% |
| Symbols | 39.40% | 6.86% | 7.41% | 63.77% | 10.29% |
| Symbols direct | 42.44% | 1.19% | 1.24% | 83.91% | 13.90% |

The timing matters even for a correct shift. At age 3, Pixels matched just 9 of 2,048 letters when the page first moved at +4 and all 2,048 by +7. Symbols peaked at 13.23% at +7 for age 5. Each row below covers 2,048 cells at 48k.

| Age | First shift | Pixels at shift | Pixels +7 | Symbols at shift | Symbols +7 | Symbols direct +7 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | +7 | 4.64% | 4.64% | 2.29% | 2.29% | 0.15% |
| 1 | +6 | 69.58% | 70.17% | 4.30% | 1.27% | 0.10% |
| 2 | +5 | 98.83% | 99.02% | 5.18% | 3.42% | 0.49% |
| 3 | +4 | 0.44% | 100.00% | 0.68% | 8.98% | 1.32% |
| 4 | +3 | 3.47% | 100.00% | 7.62% | 12.60% | 2.34% |
| 5 | +2 | 80.57% | 100.00% | 15.87% | 13.23% | 2.34% |
| 6 | +1 | 99.56% | 92.68% | 12.11% | 10.06% | 1.95% |

## Reproduction

Use the archived visual weights from vm-00222 and the Pixels run from vm-00226. Run from this directory. Both runs used the RTX 4090 on card 1. The Makefile defaults to card 0.

```sh
export OUT="$(mktemp -d)"
export CARD=1
make test parity
make run score
make tables check media
make verify
```

The optimizer matched a per-parameter AdamW reference over 32 updates. The CPU audit checked the input grids, optimizer clocks, sampled predictions, all saved scores and the paired outcomes across both runs.

A clean export of `exp/vm-00227` matched the recorded source and configuration hashes, passed all 57 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summary, figure, movie and interactive comparison.

## Next

[Reverse the shift](../tasks/00243-reverse.md) using the Pixels checkpoint that acquired the rule. Keep its weights and optimizer state through 48k ticks moving left and 6k back to the right. Test both directions before and after each change.
