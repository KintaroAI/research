# 00455 · Can Wan restore a larger cursor?

**Complete · 2026-12-25.** Source `exp/vm-00455` · [Plan](../tasks/00470-wan-cursor.md) · [Reproduce](Makefile)

**A wider cross made Wan’s restored cursor easier to spot in some frames. Strict location accuracy rose from 106 to 314 of 1,440 frames, mostly on the target. Neither size preserved a complete eight-move sequence out of 180.**

[Compare the two sizes](/home/user/data/research/visual-motor-agent/exp_00455/comparison.html) · [Watch them move](/home/user/data/research/visual-motor-agent/exp_00455/videos/forecast.mp4) · [All counts](/home/user/data/research/visual-motor-agent/exp_00455/summary.json)

![Original and enlarged inputs beside their Wan reconstructions](images/accuracy.png)

## The same 180 sequences

We repeated the primary clean reconstruction test from [vm446](../00446-wan-vision/README.md). Both runs gave frozen Wan 2.1 the true images including all future frames. This measures the encoder and decoder in isolation. No Transformer chose a move or predicted the board.

| Last eight frames | Original | Enlarged | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Single cursor in the right cell | 106/1,440 | 314/1,440 | 305 | 97 |
| Best location if forced to choose | 1,218/1,440 | 1,220/1,440 | 179 | 177 |
| Target ring | 929/1,440 | 883/1,440 | 99 | 145 |
| Exact obstacle set | 942/1,440 | 229/1,440 | 106 | 819 |
| All 36 tiles | 95/1,440 | 202/1,440 | 198 | 91 |
| Readable command | 1,440/1,440 | 1,440/1,440 | 0 | 0 |
| All eight boards and commands | 0/180 | 0/180 | 0 | 0 |

Gains and losses are on the same frames, or on the same complete sequences in the last row. For comparison the [game-trained Moving codec](../00444-moving-board/README.md) on the original images preserved all eight boards and commands on 178/180 sequences in vm446.

## Can we still see it when the template fails?

| Cursor | Correct | Missing | Multiple | Wrong cell | Tie |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 106 | 1,329 | 0 | 5 | 0 |
| Enlarged | 314 | 1,087 | 1 | 38 | 0 |

| Cursor and target | Frames | Strict small | Strict large | Best guess small | Best guess large |
| --- | ---: | ---: | ---: | ---: | ---: |
| Different cells | 1,149 | 105 | 119 | 1,037 | 934 |
| Same cell | 291 | 1 | 195 | 181 | 286 |

Most of the improvement came when the cursor touched the ring. On those 291 frames the strict score rose from 1 to 195. Away from the ring it rose only from 105 to 119. If we require the reader to guess a single location, the overall difference shrinks to two frames, with 179 gains and 177 losses.

The low obstacle score includes **extra obstacles**. In a [separate breakdown](/home/user/data/research/visual-motor-agent/exp_00455/confusion.json) of the saved labels, the true obstacle was still classified correctly in 1,435/1,440 enlarged frames. The reader also saw at least one extra obstacle in 1,208 frames. When the cross was away from its target, its own tile looked most like an obstacle 1,029/1,149 times with the large cross, compared with once for the small cross. For the small cross the most common label on that tile was empty, on 1,043 frames.

See [clip 1, frame 25](/home/user/data/research/visual-motor-agent/exp_00455/comparison.html#clip/1/25) for a bright patch that the reader calls an obstacle. Advance to [frame 30](/home/user/data/research/visual-motor-agent/exp_00455/comparison.html#clip/1/30) to see how the larger cursor helps on the ring. “No cursor” in the viewer means the tile reader found no cross. The image can still contain a visible mark.

The strict reader finds the closest of five clean templates inside every 7 × 7 tile. It uses the appropriate cursor shape in each case and requires a single correctly located cursor and no tile ties. A tie anywhere on the board is a separate failure. The best-location test instead selects the tile where allowing a cross most reduces squared error compared with the best non-cursor template. It can pick a cell even if all 36 look more like something else. A tied best result fails. This distinction matters when a cross remains visible to the eye but appears too faint or blurred for the strict reader.

Across all 5,760 frames the original and enlarged cursors scored 300 and 1,643 strict hits. The two sizes preserved all boards and commands throughout the full 32 moves on 0 and 0 of 180 sequences.

## How the comparison works

The [renderer](../dev/wancursor.py) extends the gray plus from a 5-pixel span and one-pixel stroke to a 9-pixel span and three-pixel stroke. It keeps the same center, gray value 168, grid, command lights, obstacle and target ring. The larger cross covers 45 pixels before overlap or edge clipping, up from nine. Its tips enter the one-pixel gutters. The bottom tip clips at the bottom image edge. Where the cursor meets the target, the ring stays on top. No extra pixels enter neighboring tile interiors. The change applies to the anchor as well as the 32 video frames.

We reused the original vm446 reconstructions and ran Wan on all 180 enlarged sequences. A GPU replay of the first eight sequences and the final four matched all 32 decoded frames byte for byte at both sizes.

We used the [same Wan weights and settings](../dev/wanboard.py). An unscored anchor precedes 24 observed movements and the eight scored continuations. Grayscale inputs at 64 × 64 are repeated across RGB. Wan encodes the 33 images to nine latent steps. We decode the posterior mean, average channels, and round to byte intensities. Commands must win outright and meet the original brightness threshold. Both the size and the stroke changed. The two matched templates make this a test of readability for each rendering. We did not repeat the shorter noise tests, retrain anything or open the closed exam.

Run `make test run OUT=/tmp/vm455-copy` here with the vm446 archive and cached Wan weights. Then run `make replay OUT=/tmp/vm455-copy`. Use `make setup fetch` with a fresh `EXTRA` directory if the dependencies and weights are missing. The original comparison used Diffusers 0.36.0. The [scores](../dev/wancursor_scores.py) include the original vm446 reader as a cross-check. The [tile breakdown](../dev/wancursor_confusion.py) counts extra obstacles separately after inspecting the first results. The [verifier](../dev/wancursor_verify.py) independently checks the inputs, labels and counts. [Viewer code](../dev/wancursor_media.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00455/run.json) · [Hashes](/home/user/data/research/visual-motor-agent/exp_00455/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00455/tag-verification.log) passed 96 tests, the visual audits and CPU checks. It regenerated both cursor sizes on 12 sequences each with exact GPU pixel matches and checked every score from the saved images. The scores, images, viewer and video matched byte for byte.

## Next

Keep the paired game codec for prediction. To revisit Wan, try a shape or intensity that stays distinct from a solid obstacle after blurring, then repeat the same 180 clips.
