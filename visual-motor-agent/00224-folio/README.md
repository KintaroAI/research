# vm-00224 · One Transformer reading letters or whole pages

**Complete · 2026-12-20.** Source `exp/vm-00224` · [Plan](../tasks/00239-text-rate.md) · [Data](../dev/folio_data.py) · [Training](../dev/folio_train.py) · [Scoring](../dev/folio_eval.py) · [Independent checks](../dev/folio_check.py) · [Makefile](Makefile)

**Printing a full page every tick did not improve prediction.** Of the same first eight new characters, the reader matched 6.30% for Char and 5.27% for Page after 48k frames. Always choosing a space matched 14.58%. A bigram matched 16.63%. Neither model passed the prediction test.

The strongest limitation appears before forecasting. On the actual future clips, the frozen visual system preserved 99.99% of new characters in Char and 22.67% in Page. No complete Page frame survived. This run shows what the two systems can do together. It cannot tell us whether a Transformer with a better representation of fast-changing text would benefit from whole pages.

[Watch both formats](/home/user/data/research/visual-motor-agent/exp_00224/videos/forecast.mp4) · [Scrub examples and checkpoints](/home/user/data/research/visual-motor-agent/exp_00224/comparison.html) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00224/summary.json)

![Paired next-character forecasts](images/forecast.png)

## What the model sees

Char adds one character to a 4 × 4 page every tick. Page replaces the whole page with the next 16 consecutive characters. Both render 16 × 16 glyphs in reading order on 64 × 64 frames, with separate visible marks for spaces and line breaks. A single fresh six-layer Transformer learns from pixels in each run. Each sees 24 frames and predicts the next eight jointly. Rolling those predictions forward one more time gives 16 frames and two further blocks reach 32. No future pixels or character identities enter a forecast.

| Format | New characters per frame | Characters arriving in 24 input frames | Next eight frames | Next 16 frames | Next 32 frames |
|---|---:|---:|---:|---:|---:|
| Char | 1 | 24 | 8 | 16 | 32 |
| Page | 16 | 384 | 128 | 256 | 512 |

Char can also see an earlier prefix of the current page at the start of a history. In each of 512 paired examples, the next unseen character is identical in both formats. The first eight characters span eight Char frames and the top half of one Page frame. A frame-level comparison asks a different question because it covers 16 times as many characters in Page.

## Can the visual system read the true clips?

We first give the frozen encoder and decoder the actual future frames in disjoint four-frame clips. This checks how well the visual system preserves the data. It does not measure forecasting ability. The counts below include every newly arriving character in the 32-frame test. A format below 95% is flagged as visually compromised.

| Format | Correct | Correct % | Clear and correct % | All new cells right |
|---|---:|---:|---:|---:|
| Char | 16,382 / 16,384 | 99.99 | 99.98 | 16,382 / 16,384 |
| Page | 59,441 / 262,144 | 22.67 | 12.70 | 0 / 16,384 |

The 80k [shared vision model](../00222-duration/README.md) was trained on clips where the text usually stays in place and one glyph changes. With Page, all 16 cells get new content in each frame. Many letters are already lost in reconstruction. This test cannot separate the contribution of the encoder from that of the decoder. A predictor could still generate a readable glyph by selecting a different latent code.

An [exploratory reading](../dev/folio_positions.py) of the same true clips found that decoded letters in frame three matched the previous frame in the same cell 15,707 times out of 65,536 (23.97%). They matched the intended frame 13,137 times (20.05%). This is consistent with mixing information across time. Repeats and frequent letters can also produce matches.

## Paired comparison on the first eight new characters

There are 4,096 target positions per format. We count the nearest glyph and separately require the predicted cell to look like that glyph. To prefer a format at equal updates, its exact rate must lead by at least two points and its clear-correct rate must also improve. To call either predictive it must beat both copy and frequency by at least two points. Nonspace excludes spaces and line breaks. Space and bigram use exact glyphs by construction.

| Format | Ticks or control | Hits | Exact % | Clear hits % | Nonspace % | Clear nonspace hits % | Blanks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Char | Copy | 54 | 1.32 | 1.32 | 0.84 | 0.84 | 2944 |
| Char | Space | 597 | 14.58 | 14.58 | 0.00 | 0.00 | 0 |
| Char | Bigram | 681 | 16.63 | 16.63 | 2.79 | 2.79 | 0 |
| Char | 0 | 77 | 1.88 | 1.88 | 1.23 | 1.23 | 2560 |
| Char | 3k | 211 | 5.15 | 1.49 | 2.49 | 0.78 | 1227 |
| Char | 12k | 210 | 5.13 | 1.95 | 4.25 | 1.32 | 416 |
| Char | 24k | 166 | 4.05 | 1.93 | 2.91 | 1.20 | 376 |
| Char | 48k | 258 | 6.30 | 0.98 | 5.00 | 0.36 | 141 |
| Page | Copy | 212 | 5.18 | 5.18 | 3.74 | 3.74 | 0 |
| Page | Space | 597 | 14.58 | 14.58 | 0.00 | 0.00 | 0 |
| Page | Bigram | 681 | 16.63 | 16.63 | 2.79 | 2.79 | 0 |
| Page | 0 | 178 | 4.35 | 2.20 | 3.74 | 1.98 | 37 |
| Page | 3k | 208 | 5.08 | 2.88 | 4.04 | 2.67 | 54 |
| Page | 12k | 178 | 4.35 | 1.90 | 5.06 | 2.25 | 36 |
| Page | 24k | 173 | 4.22 | 0.10 | 4.19 | 0.12 | 203 |
| Page | 48k | 216 | 5.27 | 2.20 | 6.47 | 2.70 | 4 |

At equal updates Char gained 42 matches over Page, or 1.03 percentage points. Clear hits went the opposite way, with 40 for Char and 90 for Page. Neither format met both criteria. At equal updates Char trailed the bigram by 10.33 points and Page by 11.35 points. At equal training characters compare Char at 48k with Page at 3k. The direction holds, 258 versus 208 matches and 40 versus 118 clear hits. This is a single paired run.

### What the reader calls an ‘o’

In an [exploratory count](../dev/folio_distribution.py) of those same 4,096 positions at 48k, only 232 targets were lowercase ‘o’. The nearest glyph was ‘o’ for 2,349 Char predictions (57.35%) and 3,704 Page predictions (90.43%). Of the 216 Page hits, 206 came from matching ‘o’. A constant ‘o’ would have earned 232 hits.

We also averaged the glyph images with weights given by character frequency in the entire training split. This gives the best single constant image for plain pixel squared error before rounding. The nearest glyph after rounding was ‘o’, below the clarity threshold. This suggests that some guesses may be averages of many possible letters. The predictor also optimizes latent error, and this check cannot identify the cause of its outputs.

### Same character offsets in both formats

Each separate offset has 512 targets. The last two columns pool all positions up to the indicated offset. Entries are percentages.

| Format | Ticks or control | +1 | +2 | +4 | +8 | +16 | +32 | First 16 | First 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Char | Copy | 0.00 | 0.78 | 0.78 | 2.15 | 3.71 | 7.23 | 2.50 | 2.67 |
| Char | Space | 13.28 | 13.67 | 16.02 | 12.50 | 13.09 | 16.41 | 14.64 | 14.84 |
| Char | Bigram | 27.15 | 16.02 | 16.02 | 12.50 | 13.09 | 16.41 | 15.66 | 15.36 |
| Char | 0 | 1.56 | 1.56 | 0.78 | 2.15 | 3.71 | 7.23 | 3.00 | 3.19 |
| Char | 3k | 3.52 | 6.05 | 4.88 | 3.71 | 3.71 | 6.05 | 4.81 | 4.22 |
| Char | 48k | 4.88 | 6.25 | 4.88 | 7.23 | 4.69 | 7.03 | 6.16 | 4.93 |
| Page | Copy | 5.66 | 5.86 | 4.69 | 4.49 | 3.71 | 7.23 | 4.97 | 5.07 |
| Page | Space | 13.28 | 13.67 | 16.02 | 12.50 | 13.09 | 16.41 | 14.64 | 14.84 |
| Page | Bigram | 27.15 | 16.02 | 16.02 | 12.50 | 13.09 | 16.41 | 15.66 | 15.36 |
| Page | 0 | 3.91 | 3.71 | 3.91 | 4.88 | 0.20 | 5.66 | 4.27 | 4.71 |
| Page | 3k | 5.47 | 4.30 | 5.47 | 5.66 | 0.78 | 5.86 | 4.90 | 5.60 |
| Page | 48k | 6.05 | 4.88 | 4.10 | 5.66 | 0.59 | 6.25 | 4.99 | 5.43 |

For just the next character, Page led Char 31 to 25 out of 512 at 48k. Only 10 and 4, respectively, also passed clarity. The frequency control got 68 and the bigram got 139. This small reversal at the first character does not carry through the eight-character comparison.

### Same frame offsets

Here a hit means one correctly recognized new character. The final column counts first frames with every new character correct. For Char this means one cell. For Page all 16 have to match. The full counts include clear-frame hits at each horizon.

| Format | Ticks or control | +1 | +2 | +4 | +8 | +16 | +32 | First 8 % | Whole +1 of 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Char | Copy | 0.00 | 0.78 | 0.78 | 2.15 | 3.71 | 7.23 | 1.32 | 0 |
| Char | Space | 13.28 | 13.67 | 16.02 | 12.50 | 13.09 | 16.41 | 14.58 | 68 |
| Char | Bigram | 27.15 | 16.02 | 16.02 | 12.50 | 13.09 | 16.41 | 16.63 | 139 |
| Char | True clips | 100.00 | 100.00 | 99.80 | 100.00 | 99.80 | 100.00 | 99.98 | 512 |
| Char | 0 | 1.56 | 1.56 | 0.78 | 2.15 | 3.71 | 7.23 | 1.88 | 8 |
| Char | 3k | 3.52 | 6.05 | 4.88 | 3.71 | 3.71 | 6.05 | 5.15 | 18 |
| Char | 48k | 4.88 | 6.25 | 4.88 | 7.23 | 4.69 | 7.03 | 6.30 | 25 |
| Page | Copy | 4.97 | 5.18 | 6.69 | 5.36 | 5.33 | 5.24 | 5.50 | 0 |
| Page | Space | 14.64 | 15.05 | 15.36 | 15.73 | 15.14 | 14.77 | 15.04 | 0 |
| Page | Bigram | 15.66 | 15.05 | 15.36 | 15.73 | 15.14 | 14.77 | 15.17 | 0 |
| Page | True clips | 21.30 | 24.30 | 23.73 | 24.34 | 24.17 | 24.63 | 22.41 | 0 |
| Page | 0 | 4.27 | 5.14 | 4.26 | 3.87 | 4.48 | 4.02 | 4.50 | 0 |
| Page | 3k | 4.90 | 6.31 | 4.69 | 4.26 | 5.62 | 5.65 | 5.23 | 0 |
| Page | 48k | 4.99 | 5.86 | 5.24 | 5.40 | 4.77 | 1.71 | 5.48 | 0 |

Over the first eight predicted frames, Page got 3,591 of 65,536 characters right and no complete frames out of 4,096. Copying the last visible page scored 5.50% by character compared with 5.48% for the trained model.

## Training and evaluation

The paired runs use one seed. Both start with the first random predictor draw from seed 1 of [vm-00223](../00223-four/README.md), 2,699,200 parameters, fresh AdamW moments, a 0.00003 learning rate and zero weight decay. The 80k encoder and decoder stay frozen. Every complete 32-frame window trains once with no replay. The loss adds squared error in latent codes and decoded pixels. We clear the frame history at 500-frame episode boundaries. Both models read from character 200,000 of the training split of Tiny Shakespeare.

| Save | Updates | Char training characters | Page training characters |
|---|---:|---:|---:|
| 3k | 2,814 | 3,000 | 48,000 |
| 12k | 11,256 | 12,000 | 192,000 |
| 24k | 22,512 | 24,000 | 384,000 |
| 48k | 45,024 | 48,000 | 768,000 |

We compared equal numbers of frames and separately the first 48,000 characters in the same order. The latter compares 96 Char episodes with six Page episodes. Neither comparison equalizes every exposure. The open recordings are 1001 and 3001–3003. Each contributes 16 validation passages with eight origins per passage. The target starts at passage offset 384 plus the registered origin minus 23. The repeated passages and overlapping targets make the counts dependent. The final exam stayed closed.

The reader compares a target cell to 65 templates and blank paper. Ties count as blank. A clear hit requires the right character and cell root mean square error at most 20% of the ink-to-paper contrast. A copied frame uses the target cell in the final observed image. Frequency and bigram count the whole training split. The bigram uses only the final observed character and marginalizes intervening characters. These two controls need no visual encoding.

## Reproduction

Use the original corpus from vm-00219 and the frozen 80k visual checkpoint from vm-00222. Use a fresh directory. The Makefile lists the paths and Python environments.

```sh
export OUT="$(mktemp -d)"
make test
make -j2 optics
make optical-tables
make -j2 parity
make -j2 run
make -j2 score
make tables check media
make -j2 verify
(cd ../dev && venv/bin/python folio_positions.py --out "$OUT" --corpus "$HOME/data/research/visual-motor-agent/exp_00219/src/input.txt") > "$OUT/optical_positions.json"
```

For the exploratory prediction histogram, run the following command after the score tables.

```sh
(cd ../dev && venv/bin/python folio_distribution.py --out "$OUT" --corpus "$HOME/data/research/visual-motor-agent/exp_00219/src/input.txt") > "$OUT/distribution.json"
```

Before training, both GPUs matched a separate per-parameter AdamW reference over 32 updates, including weights and moments. The CPU audit reproduced the training inputs, exam histories, cell identities, controls and all reported forecast counts. It also sampled losses and replayed 16 examples at each checkpoint. The initial check on true clips flagged CPU rounding differences of one gray level. The final check compares root mean square error in each eight-frame block, requiring less than 0.25 gray levels on true clips and one on forecasts. The largest block error averaged over the 16 examples was 0.137 gray levels. The pixel archives used for scoring stayed unchanged.

A clean export of `exp/vm-00224` matched the recorded source and configuration hashes, passed all 55 tests and repeated both training runs from scratch. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summary, figure, movie and interactive comparison.

## Next

Visual changes are deferred. When that work resumes, test whether one shared visual system can represent both display rates accurately. If both pass the visual check, use the same single-predictor comparison. Accurate reconstruction in Char shows that supplied glyphs survive. It leaves open whether predicting their latent codes or drawing a legible new letter is difficult.
