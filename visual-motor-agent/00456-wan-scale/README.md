# 00456 · Does scaling the whole board help Wan see the cursor?

**Complete · 2026-12-26.** Source `exp/vm-00456` · [Plan](../tasks/00471-wan-scale.md) · [Reproduce](Makefile)

**At 256 × 256, frozen Wan 2.1 restored the correct board and command on all 5,760 clean frames. At this size each code held 16 times as many values as at 64 × 64.** The last eight boards and commands were all correct on 0/180 clips at 64, 5/180 at 128 and 180/180 at 256. This was reconstruction of supplied images.

[Compare individual frames](/home/user/data/research/visual-motor-agent/exp_00456/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00456/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00456/summary.json)

![True cursor board beside the three Wan reconstructions and cursor crops](images/accuracy.png)

## Reconstructing the same movements

Each run had the correct images in hand. We reused the 180 clean films and the original Wan outputs from [vm446](../00446-wan-vision/README.md). For the two new sizes we copied every pixel of every image into a 2 × 2 or 4 × 4 square. The cursor, target ring, grid, obstacle and command lights all grew in proportion. The paths and lamp textures stayed identical. This tests the frozen Wan 2.1 encoder and decoder. There was no movement prediction or training.

| Final eight frames | 64 × 64 | 128 × 128 | 256 × 256 |
| --- | ---: | ---: | ---: |
| Correct single cursor | 106 | 906 | 1,440 |
| Best location if forced to choose | 1,218 | 1,430 | 1,440 |
| Correct target ring | 929 | 1,317 | 1,440 |
| Exact obstacle set | 942 | 1,318 | 1,440 |
| Readable command | 1,440 | 1,440 | 1,440 |
| Exact board | 95 | 893 | 1,440 |
| All eight boards and commands, out of 180 | 0 | 5 | 180 |

The frame counts are out of 1,440. A complete clip needs all 36 tiles and the command right for each of eight consecutive frames. The vm446 target of 99% needs at least 179 of 180 clips. On this test the game-trained [Moving codec](../00444-moving-board/README.md) at 64 × 64 kept 178, with 1,440 cursor positions and 1,438 full boards correct.

**256 × 256 cleared the target.** Its restored pixels still differed slightly from the original. Every difference left the game state and command readable. The same reader at 128 × 128 got 893 boards right but only five entire clips. Scaling the whole image to 256 × 256 also did better here than [thickening just the cursor](../00455-wan-cursor/README.md), which preserved 314 cursor positions and zero complete clips at 64 × 64.

### Did a cross survive, or can we just guess its position?

| Cursor read | 64 × 64 | 128 × 128 | 256 × 256 |
| --- | ---: | ---: | ---: |
| Correct away from target, out of 1,149 | 105 | 881 | 1,149 |
| Correct on target, out of 291 | 1 | 25 | 291 |
| No recognized cross | 1,329 | 534 | 0 |
| Multiple crosses | 0 | 0 | 0 |
| One cross in the wrong cell | 5 | 0 | 0 |
| Any tile tie | 0 | 0 | 0 |

The strict reader labels each tile by its closest clean template. The cursor must appear exactly once, in the right cell, with no tied tiles. The first two rows split correct locations by whether the cursor overlaps the target. The remaining rows split failures. The forced read picks whichever cell benefits most from allowing a cross, even when the reader prefers an empty cell or another object there. A tied best location fails. A command must win uniquely among the five squares and meet the vm446 brightness threshold.

At 128, the best guess located the cursor on all 1,149 frames where it was away from the target. The strict reader recognized 881 of those crosses. On the ring, the strict reader found just 25 of 291. At 256 it found all 291. See [the cursor by itself](/home/user/data/research/visual-motor-agent/exp_00456/comparison.html#clip/1/25/native) and [the cursor on the ring](/home/user/data/research/visual-motor-agent/exp_00456/comparison.html#clip/1/30/native) in the same sequence.

### Comparing the same decisions and clips

| Same frames or clips | Cursor | Board | Complete clips |
| --- | ---: | ---: | ---: |
| 64 to 128 | 816 gained, 16 lost | 807 gained, 9 lost | 5 gained, 0 lost |
| 128 to 256 | 534 gained, 0 lost | 547 gained, 0 lost | 175 gained, 0 lost |
| 64 to 256 | 1,334 gained, 0 lost | 1,345 gained, 0 lost | 180 gained, 0 lost |

A gain is a failure at the smaller size that becomes correct at the larger size. Losses go the other way. These observations are paired across resolutions. Adjacent frames within the same clip are correlated.

| Full sequences | 64 × 64 | 128 × 128 | 256 × 256 |
| --- | ---: | ---: | ---: |
| Cursor out of 5,760 | 300 | 3,470 | 5,760 |
| Exact boards out of 5,760 | 258 | 3,436 | 5,760 |
| Readable commands out of 5,760 | 5,758 | 5,760 | 5,760 |
| 32 boards and commands out of 180 | 0 | 0 | 180 |

## Does reducing the images for scoring change the conclusion?

We preserved the decoded grayscale bytes at each resolution. For the main scores we averaged each aligned block back to one pixel, rounded half-integers to the nearest even byte and applied the original 64 × 64 reader. As a check, we also compared native pixels directly to enlarged clean templates and read the native command squares.

| Native scoring | Cursor | Board | Command | All eight | Different tile labels | Different clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 106 | 95 | 1,440 | 0 | 0 | 0 |
| 128 | 907 | 894 | 1,440 | 5 | 1 | 0 |
| 256 | 1,440 | 1,440 | 1,440 | 180 | 0 | 0 |

At 128, rounding changed one tile decision. At 256 every tile decision still matched. No clip changed status. The last two columns count disagreements with the main reader out of 51,840 tile decisions and 180 clip decisions. [Native scores](/home/user/data/research/visual-motor-agent/exp_00456/native.json) · [Direct reader](../dev/wanscale_native.py)

## Cost and limits

| Side | Cursor span | Grid | Values per code | All nine codes | Native MAE | Pooled MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 5 | 8 × 8 | 1,024 | 9,216 | 4.27 | 4.27 |
| 128 | 10 | 16 × 16 | 4,096 | 36,864 | 2.23 | 1.84 |
| 256 | 20 | 32 × 32 | 16,384 | 147,456 | 1.07 | 0.81 |

Each code has 16 channels. The nine time positions encode one starting image, 24 observed movements and eight further real movements. We discard the first decoded image. Mean absolute error (MAE) is in gray levels out of 255 over the final eight frames. Native error compares against the enlarged input at that size. Pooled error compares against the original 64 × 64 input.

The larger images contain no extra information about the scene. They let Wan allocate more spatial values to the same objects. A 256 × 256 code carries 16 times as many values as the 64 × 64 code. This test does not establish whether a Transformer can forecast the larger representation or whether the improvement transfers to natural video, noisy inputs or paired maze frames.

## Checks and reproduction

The [reconstruction script](../dev/wanscale.py) checks the cached Wan weights and vm446 data. It repeats grayscale across RGB, uses the posterior mean in float32 and converts decoded RGB back to grayscale. The [scorer](../dev/wanscale_scores.py) uses the original cursor shape. The [independent verifier](../dev/wanscale_verify.py) rebuilds the films and hashes of the enlarged inputs, checks both native files, repeats the averaging with integer arithmetic and recomputes the labels and comparisons. The [viewer](../dev/wanscale_media.py) contains the last eight frames of 32 selected clips including examples of changes. All counts use all 180 films.

Use `make test run OUT=/tmp/vm456-copy` with the vm446 archive and cached Wan files, then `make replay OUT=/tmp/vm456-copy`. If the isolated dependencies or weights are missing, use `make setup fetch` with a fresh `EXTRA` path and keep that path for later commands. The 128 and 256 runs used batches of four and one respectively on the RTX 3090. During the first 256 × 256 batch, CUDA logged failed allocation requests. Processing continued at full resolution. [Settings](/home/user/data/research/visual-motor-agent/exp_00456/run.json) · [128 run](/home/user/data/research/visual-motor-agent/exp_00456/run_128.json) · [256 run](/home/user/data/research/visual-motor-agent/exp_00456/run_256.json) · [Log](/home/user/data/research/visual-motor-agent/exp_00456/logs/reconstruct.log) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00456/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00456/tag-verification.log) passed 124 tests, the visual audits and CPU checks. It regenerated the first and last batches at each new size on GPU, matching all native pixels on eight 128-pixel clips and two 256-pixel clips. It checked the scores on every saved frame. The scores, images, viewer and video matched byte for byte.

## Next

Try 192 × 192, a threefold enlargement that would use 9,216 values per code. Keep the same complete-clip target. Before changing the prediction model, test vision on the current paired maze frames and account for the cost of predicting larger codes.
