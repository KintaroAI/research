# vm-00225 · Seven ticks per page

**Complete · 2026-12-21.** Source `exp/vm-00225` · [Plan](../tasks/00240-hold-pages.md) · [One-tick reference](../00224-folio/README.md) · [Data](../dev/held_data.py) · [Training](../dev/folio_train.py) · [Scoring](../dev/held_scores.py) · [Audit](../dev/held_check.py) · [Makefile](Makefile)

**Holding each page for seven ticks made the real text much easier to reconstruct. Forecasts of the next page got worse.** On the same 16-character continuations, the frozen visual system recovered 89.79% of characters with the longer display, up from 21.30%. After 48k ticks the Transformer predicted 3.56% correctly, down from 4.99%. Copying the last page scored 4.97%.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00225/videos/forecast.mp4) · [Explore the ages and checkpoints](/home/user/data/research/visual-motor-agent/exp_00225/comparison.html) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00225/summary.json)

![The same continuation at one tick per page and three ages of the seven-tick display](images/forecast.png)

## When does a prediction need new text?

**Page** prints a new 4 × 4 grid of Shakespeare characters every tick. **Hold7** shows each grid for seven ticks including its first appearance. Both models observe 24 frames and predict eight together. If the last observed page has age *p* from 0 to 6, the first unseen page appears at +7−*p*. It is always on screen at +7. We compare Hold7 at +7 with Page at +1.

At +1, Hold7 appeared to get **76.79%** right. In six of the seven ages the page stays unchanged, so simply copying the last frame scored **86.42%**. At age 6, the only case where +1 needs a new page, the model scored 3.55%. Across all ages it scored 4.32% at the first appearance of the unseen page.

Each column below gives exact character accuracy in percent. Reconstruction passes the actual future through the frozen encoder and decoder. Forecasting uses the observed history alone. Each age has 8,192 target cells.

| Age | First appearance | Forecast +1 | Copy +1 | Forecast at appearance | Forecast +7 | Rebuilt at appearance | Rebuilt +7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | +7 | 88.35 | 100.00 | 4.69 | 4.69 | 31.41 | 31.41 |
| 1 | +6 | 97.92 | 100.00 | 3.70 | 3.66 | 99.73 | 98.43 |
| 2 | +5 | 98.69 | 100.00 | 3.37 | 3.21 | 94.82 | 100.00 |
| 3 | +4 | 98.03 | 100.00 | 4.74 | 3.37 | 9.16 | 100.00 |
| 4 | +3 | 97.45 | 100.00 | 4.97 | 3.38 | 31.41 | 100.00 |
| 5 | +2 | 53.52 | 100.00 | 5.22 | 3.38 | 99.73 | 100.00 |
| 6 | +1 | 3.55 | 4.97 | 3.55 | 3.21 | 94.82 | 98.72 |
| All | — | 76.79 | 86.42 | 4.32 | 3.56 | 65.87 | 89.79 |

The visual system encodes four frames together. At age 3, the first clip contains three frames of the old page and one of the new page. Only 9.16% of the new characters survive at +4. All four frames of the second clip contain the new page, and reconstruction reaches 100% at +7. Even there, the forecast scores just 3.37%.

Overall, reconstruction at +7 gained 68.49 percentage points and recovered all 16 characters on 2,865 of 3,584 pages, compared with 0 of 512 for Page. The average character score still missed the 95% visual fidelity threshold. The reconstruction check measures the encoder and decoder together and gives no hard ceiling on forecast accuracy.

## Can the Transformer predict an unseen page?

The primary test requires a gain of at least two percentage points over Page and a higher rate of clear, correct letters. Useful prediction also requires beating both copying and the training frequency control by two points. **Hold7 failed both tests.** From the unrounded rates, exact accuracy fell by 1.44 points and clear hits fell by 1.73 points. Neither model predicted an entire new page correctly at the final save.

| 48k or control | Correct | Exact % | Clear hits % | Nonspace % | Blanks | First 8 exact % |
|---|---:|---:|---:|---:|---:|---:|
| Copy last page | 407 / 8,192 | 4.97 | 4.97 | 3.53 | 0 | 5.18 |
| Always space | 1,199 / 8,192 | 14.64 | 14.64 | 0.00 | 0 | 14.58 |
| Bigram | 1,283 / 8,192 | 15.66 | 15.66 | 1.40 | 0 | 16.63 |
| Page +1 | 409 / 8,192 | 4.99 | 2.26 | 6.12 | 479 | 5.27 |
| Hold7 +7 | 2,040 / 57,344 | 3.56 | 0.53 | 3.70 | 2,735 | 3.64 |

The same 512 continuations were tested at seven equally weighted ages. For the paired comparison we repeat the Page answer once per age. Both models matched 90 cells, Hold7 alone matched 1,950 and Page alone matched 2,773. Both missed 52,531. These are correlated comparisons of the same 8,192 targets. The first eight characters alone also favored Page, with 216 of 4,096 correct against 1,044 of 28,672 for Hold7.

The reader most often chose ‘r’ for Hold7 at +7, in 19,597 of 57,344 cells (34.17%). For Page it chose ‘o’ in 7,129 of 8,192 (87.02%). A nearest match can be a poor drawing. Only 302 Hold7 and 185 Page predictions were both correct and clear.

| Ticks | Page +1 exact % | Clear hits % | Hold7 +7 exact % | Clear hits % |
|---|---:|---:|---:|---:|
| 0 | 4.27 | 1.94 | 4.79 | 4.49 |
| 3k | 4.90 | 2.64 | 5.34 | 4.48 |
| 12k | 4.25 | 1.71 | 3.49 | 0.55 |
| 24k | 3.91 | 0.06 | 4.98 | 1.52 |
| 48k | 4.99 | 2.26 | 3.56 | 0.53 |

## Method and limits

Both runs started from the same fresh seed 1 Transformer and used the frozen [80k visual system](../00222-duration/README.md). Training began at character 200,000. Each 500-tick episode contributed 469 complete 32-frame windows, each trained once. Observation history reset at each boundary while the page clock continued. AdamW used a learning rate of 0.00003, zero weight decay and the sum of squared errors in latent codes and pixels.

Both runs made 45,024 updates. Hold7 saw 6,857 full displays and one tick of the next, covering 109,728 training characters against 768,000 for Page. A 24-frame history covered four or five distinct pages instead of 24. This one-seed pilot changes repetition, text exposure and context together.

We reused the four open recordings 1001 and 3001–3003. The final exam stayed closed. The reader compares each 16 × 16 cell with 65 templates and blank paper. Ties count as blank. A clear hit also requires cell RMSE at most 20% of the ink-to-paper contrast. Nonspace excludes spaces and line breaks. The frequency and bigram controls count the entire training split and render exact glyphs. The bigram advances from the last observed character without receiving subsequent answers.

## Reproduction

Use the archived corpus from vm-00219, visual weights from vm-00222 and Page results from vm-00224. From this directory run the following commands in a fresh output folder.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
```

The optimizer matched a per-parameter AdamW reference over 32 updates. The independent CPU audit checked training inputs, clocks, weights, sampled losses, paired pages and every reported count from the saved pixels.

A clean export of `exp/vm-00225` matched the recorded source and configuration hashes, passed all 70 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summary, figure, movie and interactive comparison.

## Next

Keep seven ticks per page and give the model a predictable rule. Rotate 16 distinct letters one position to the right. Compare visual input with a direct letter encoding. If a model learns the shift, test how well it retains the rule after training on the opposite direction.
