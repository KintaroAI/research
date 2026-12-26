# 00457 · Is 192 × 192 enough to restore the cursor?

**Complete · 2026-12-26.** Source `exp/vm-00457` · [Plan](../tasks/00472-wan-middle.md) · [Reproduce](Makefile)

**At 192 × 192, frozen Wan restored all eight boards and commands on 121/180 cursor clips. At 256 it restored 180/180.** The 192 version used 43.75% fewer latent values and preserved 1,374/1,440 cursor positions.

[Compare individual frames](/home/user/data/research/visual-motor-agent/exp_00457/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00457/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00457/summary.json)

![True cursor board beside the four Wan reconstructions and cursor crops](images/accuracy.png)

## Reconstructing the same movements

Each run had the correct images in hand. We reused the 180 clean films and the original Wan outputs from [vm446](../00446-wan-vision/README.md). We reused the 128 and 256 reconstructions from [vm456](../00456-wan-scale/README.md) and added 192 × 192 by copying every pixel into a 3 × 3 square. The cursor, target ring, grid, obstacle and command lights all grew in proportion. The paths and lamp textures stayed identical. This tests the frozen Wan 2.1 encoder and decoder. There was no movement prediction or training.

| Final eight frames | 64 × 64 | 128 × 128 | 192 × 192 | 256 × 256 |
| --- | ---: | ---: | ---: | ---: |
| Correct single cursor | 106 | 906 | 1,374 | 1,440 |
| Best location if forced to choose | 1,218 | 1,430 | 1,440 | 1,440 |
| Correct target ring | 929 | 1,317 | 1,404 | 1,440 |
| Exact obstacle set | 942 | 1,318 | 1,404 | 1,440 |
| Readable command | 1,440 | 1,440 | 1,440 | 1,440 |
| Exact board | 95 | 893 | 1,374 | 1,440 |
| All eight boards and commands, out of 180 | 0 | 5 | 121 | 180 |

The frame counts are out of 1,440. A complete clip needs all 36 tiles and the command right for each of eight consecutive frames. The vm446 target of 99% needs at least 179 of 180 clips. On this test the game-trained [Moving codec](../00444-moving-board/README.md) at 64 × 64 kept 178, with 1,440 cursor positions and 1,438 full boards correct.

**192 missed the 99% target.** It preserved 95.4% of the individual boards but only 67.2% of the eight-frame sequences. Across all 32 frames just 47 of 180 clips stayed readable throughout. Of these four sizes only 256 met the target.

### Did a cross survive, or can we just guess its position?

| Cursor read | 64 × 64 | 128 × 128 | 192 × 192 | 256 × 256 |
| --- | ---: | ---: | ---: | ---: |
| Correct away from target, out of 1,149 | 105 | 881 | 1,149 | 1,149 |
| Correct on target, out of 291 | 1 | 25 | 225 | 291 |
| No recognized cross | 1,329 | 534 | 66 | 0 |
| Multiple crosses | 0 | 0 | 0 | 0 |
| One cross in the wrong cell | 5 | 0 | 0 | 0 |
| Any tile tie | 0 | 0 | 0 | 0 |

The strict reader labels each tile by its closest clean template. The cursor must appear exactly once, in the right cell, with no tied tiles. The first two rows split correct locations by whether the cursor overlaps the target. The remaining rows split failures. The forced read picks whichever cell benefits most from allowing a cross, even when the reader prefers an empty cell or another object there. A tied best location fails. A command must win uniquely among the five squares and meet the vm446 brightness threshold.

At 192 the forced read located the cursor in every case. The strict read failed on 66 frames. All 66 involved the cursor overlapping the ring and in every one the reader chose no cross. The command was always readable in the last eight frames. This concentrates the failure in recognizing the combined symbol. The high forced score suggests there may still be enough signal to locate the cross with a different reader. Compare [an isolated cross](/home/user/data/research/visual-motor-agent/exp_00457/comparison.html#clip/1/25/native) and [a failed overlap](/home/user/data/research/visual-motor-agent/exp_00457/comparison.html#clip/4/26/native).

### Comparing the same decisions and clips

| Same frames or clips | Cursor | Board | Complete clips |
| --- | ---: | ---: | ---: |
| 64 to 128 | 816 gained, 16 lost | 807 gained, 9 lost | 5 gained, 0 lost |
| 128 to 192 | 468 gained, 0 lost | 481 gained, 0 lost | 116 gained, 0 lost |
| 192 to 256 | 66 gained, 0 lost | 66 gained, 0 lost | 59 gained, 0 lost |

A gain is a failure at the smaller size that becomes correct at the larger size. Losses go the other way. These observations are paired across resolutions. Adjacent frames within the same clip are correlated.

| Full sequences | 64 × 64 | 128 × 128 | 192 × 192 | 256 × 256 |
| --- | ---: | ---: | ---: | ---: |
| Cursor out of 5,760 | 300 | 3,470 | 5,523 | 5,760 |
| Exact boards out of 5,760 | 258 | 3,436 | 5,523 | 5,760 |
| Readable commands out of 5,760 | 5,758 | 5,760 | 5,760 | 5,760 |
| 32 boards and commands out of 180 | 0 | 0 | 47 | 180 |

## Does reducing the images for scoring change the conclusion?

We preserved the decoded grayscale bytes at each resolution. For the main scores we averaged each aligned block back to one pixel, rounded half-integers to the nearest even byte and applied the original 64 × 64 reader. As a check, we also compared native pixels directly to enlarged clean templates and read the native command squares.

| Native scoring | Cursor | Board | Command | All eight | Different tile labels | Different clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 106 | 95 | 1,440 | 0 | 0 | 0 |
| 128 | 907 | 894 | 1,440 | 5 | 1 | 0 |
| 192 | 1,375 | 1,375 | 1,440 | 122 | 1 | 1 |
| 256 | 1,440 | 1,440 | 1,440 | 180 | 0 | 0 |

Reading the native 192-pixel images directly recovered one extra clip, still far below 179. The last two columns count disagreements with the main reader out of 51,840 tile decisions and 180 clip decisions. [Native scores](/home/user/data/research/visual-motor-agent/exp_00457/native.json) · [Direct reader](../dev/wanscale_native.py)

## Cost and limits

| Side | Cursor span | Grid | Values per code | All nine codes | Native MAE | Pooled MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 5 | 8 × 8 | 1,024 | 9,216 | 4.27 | 4.27 |
| 128 | 10 | 16 × 16 | 4,096 | 36,864 | 2.23 | 1.84 |
| 192 | 15 | 24 × 24 | 9,216 | 82,944 | 1.47 | 1.14 |
| 256 | 20 | 32 × 32 | 16,384 | 147,456 | 1.07 | 0.81 |

Each code has 16 channels. The nine time positions encode one starting image, 24 observed movements and eight further real movements. We discard the first decoded image. Mean absolute error (MAE) is in gray levels out of 255 over the final eight frames. Native error compares against the enlarged input at that size. Pooled error compares against the original 64 × 64 input.

At 192, a code has 9,216 values, nine times as many as at 64 and 43.75% fewer than at 256. Increasing the size allocates more space to the same scene. In the new run Wan took one 33-frame clip at a time on the RTX 3090. Peak PyTorch allocation was 10.29 GiB. A [separate reading](/home/user/data/research/visual-motor-agent/exp_00457/logs/memory.txt) during the run showed 20,440 MiB for the whole process, including cached memory and CUDA overhead. These readings overlap. This test does not establish whether a Transformer can forecast the larger representation or whether the improvement transfers to natural video, noisy inputs or paired maze frames.

## Checks and reproduction

The [reconstruction script](../dev/wanscale.py) checks the cached Wan weights and vm446 data. It repeats grayscale across RGB, uses the posterior mean in float32 and converts decoded RGB back to grayscale. The [scorer](../dev/wanscale_scores.py) uses the original cursor shape. The [independent verifier](../dev/wanscale_verify.py) rebuilds the films and hashes of the enlarged inputs, checks the three enlarged files, repeats the averaging with integer arithmetic and recomputes the labels and comparisons. The [viewer](../dev/wanmiddle_media.py) contains 32 selected clips including examples of changes. All counts use all 180 films.

Use `make test run OUT=/tmp/vm457-copy` with the vm446 and vm456 archives and cached Wan files, then `make replay OUT=/tmp/vm457-copy`. If the isolated dependencies or weights are missing, use `make setup fetch` with a fresh `EXTRA` path and keep that path for later commands. [Settings](/home/user/data/research/visual-motor-agent/exp_00457/run.json) · [192 run](/home/user/data/research/visual-motor-agent/exp_00457/run_192.json) · [Log](/home/user/data/research/visual-motor-agent/exp_00457/logs/reconstruct.log) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00457/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00457/tag-verification.log) passed 139 tests, the visual audits and CPU checks. It regenerated the first and last 192-pixel clips on GPU and matched all 32 native frames in each. It checked the scores on every saved frame. The scores, images, viewer and video matched byte for byte.

## Next

Measure the effect on moving Discs with identical clip lengths. Before using Wan for movement prediction, check that it also preserves the paired command and result images used in the maze and budget for the larger codes.
