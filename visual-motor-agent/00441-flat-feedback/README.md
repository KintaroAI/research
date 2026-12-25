# vm-00441 · Keeping command squares uniform during feedback

**Complete · 2026-12-25.** Source `exp/vm-00441` · [Plan](../tasks/00456-flat-feedback.md) · [Reproduce](Makefile)

**Averaging the command squares after every reconstruction kept 784 of 792 boards correct through all 1,000 passes.** With the game's speckled command, final accuracy rose from 59.2% to 98.99% for clean starts and from 53.2% to 98.99% at σ 25. The same eight boards failed each time. The model always kept the right command lit.

[Interactive comparison](/home/user/data/research/visual-motor-agent/exp_00441/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00441/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00441/summary.json) · [Failures by layout](/home/user/data/research/visual-motor-agent/exp_00441/failures.json)

![Layout 37 loses the cursor in ordinary feedback. Averaging the command squares keeps the cursor visible. The enlarged tiles show the Up square above the cursor.](images/accuracy.png)

On layout 37 with zero blocks and a clean Speckled start, compare passes 1, 50 and 1,000. **Regular raw** shows the previous experiment's output. **New raw** shows what the decoder produced when the earlier outputs went through averaging. **Next input** shows the same image with each command square filled at its own average brightness. Only the command squares change between the last two columns.

## What changed?

In [vm-00440](../00440-command-texture/README.md), making the initial square solid helped briefly. The decoder soon drew speckles back. This time we left the starting image untouched and scored the raw 8-bit decoder output on every pass. Before the next pass we filled each of the five 8×8 squares with its own predicted mean, rounded to the nearest integer with ties to even. We computed the means independently for each frame. The operation uses no command label or winning-square selection. The gaps, board and every other pixel pass through unchanged.

We used the frozen [40k encoder and decoder](../00439-many-obstacles/README.md), the exact vm-00440 inputs and its verified ordinary feedback results. The three initial displays were Speckled (the usual changing command pattern), Uniform (a solid active square at 181) and Off (no command). Each had the same 72 base positions with 0 to 10 obstacles, tested clean and with matched Gaussian noise of σ 25 added once at the start. All 4,752 first-pass reconstructions matched the earlier run pixel for pixel.

## Board retention

A correct board has every tile classified as the right object by the sharp game templates, in all four frames. Each row covers 792 clips. Throughout means no error on any of the 1,000 passes. All scores use the raw outputs.

| Initial display | σ | Regular at end | Averaged at end | Net gain | Regular throughout | Averaged throughout |
|---|---:|---:|---:|---:|---:|---:|
| Speckled | 0 | 469 | 784 | +315 | 459 | 784 |
| Speckled | 25 | 421 | 784 | +363 | 413 | 784 |
| Uniform | 0 | 462 | 784 | +322 | 460 | 784 |
| Uniform | 25 | 445 | 784 | +339 | 438 | 784 |
| Off | 0 | 792 | 792 | 0 | 792 | 792 |
| Off | 25 | 792 | 792 | 0 | 792 | 792 |

Both lit starts passed the planned improvement test at both noise levels. Each gained at least 40 correct boards without reducing uninterrupted accuracy. Every lit command remained uniquely brightest and above the activation threshold on every pass. No unlit board triggered a false command. The stricter 99% retention criterion required 785 of 792. Both lit starts fell **one board short**.

The change also introduced a few failures. For the clean Speckled start, averaging saved 320 boards that failed under ordinary feedback and lost five that previously passed. At σ 25 it saved 370 and lost seven.

| Pass | Regular Speckled, clean | Regular Speckled, σ 25 | Averaged, all four lit conditions |
|---:|---:|---:|---:|
| 1 | 792 | 792 | 792 |
| 2 | 792 | 792 | 792 |
| 5 | 788 | 791 | 792 |
| 10 | 730 | 683 | 792 |
| 50 | 552 | 512 | 784 |
| 100 | 503 | 463 | 784 |
| 1,000 | 469 | 421 | 784 |

## The remaining failure

After scoring we grouped failures by their original layout. All eight failures in each lit condition were versions of **layout 14**, where Down is lit, the cursor is in the bottom-left corner and the ring is in row 2, column 2. With 0, 1, 2, 5, 6, 7, 8 or 9 blocks, a second cursor appeared inside the ring. The real cursor stayed in place. In all four frames at pass 1,000 the only misclassified tile was the ring, which read as a ring and cross together. All obstacles remained correct at the end. With 3, 4 or 10 blocks that layout passed. The first failures occurred between passes 18 and 44 and persisted.

The viewer includes layout 14 as the Down example chosen after inspecting the results. Select zero obstacles and compare the target at input and pass 50. The repeated failures share a base position and a command. This test cannot separate the effects of that geometry and that command.

## What did the decoder itself produce?

Under a clean Speckled start at pass 1,000, the average brightness spread within the active square fell from 64.3 to 17.2 gray levels in the raw output. The square's mean brightness rose from 187.0 to 210.8. The average absolute pixel difference between adjacent frames of each clip fell from 57.4 to 14.2. After averaging, the spatial spread was zero by construction, while frame-to-frame variation remained at 5.4. The filter still lets the decoder change the signal over time.

Mean absolute board error fell from 1.034 to 0.188 gray levels for clean Speckled starts. Exact object retention allows small pixel changes. The result supports suppressing spatial variation during repeated feedback, though it does not isolate texture from downstream changes in brightness and temporal variation.

## Scope and reproduction

This is a hand-designed operation at known command coordinates, tested on one frozen model. All boards were static. No Transformer, training, game moves, simulator corrections or additional observations entered this loop. The test cannot establish accuracy on imagined future moves. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm441-copy` in this directory with a fresh output path and the vm-00439 and vm-00440 archives. Run `../dev/venv/bin/python ../dev/flatstrip_failures.py --out /tmp/vm441-copy` for the follow-up by layout. The run regenerated the next inputs from the saved raw frames with the same averaging function. The viewer combines the saved feedback strip with the unchanged raw board. Pass 1,000 shows a preview only. Independent checks covered the raw and averaged snapshots, transitions, paired scores and 264 sampled CPU reconstructions within one gray level.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00441/tag-verification.log) passed 116 tests, the visual audits and CPU checks. It regenerated the scores, still image, interactive viewer and video byte for byte. A separate clean replay of the same evaluation code reproduced all 4,752,000 pass records and all saved reconstructions byte for byte.

## Next

Keep the same frozen model and try all five commands on each base layout. This would show whether the remaining error follows the position of the lit square, the ring, or their alignment. A separate test could look for a learned feedback rule that works without knowing the command coordinates.
