# 00458 · How much resolution does Wan need for moving Discs?

**Complete · 2026-12-26.** Source `exp/vm-00458` · [Plan](../tasks/00473-wan-discs.md) · [Reproduce](Makefile)

**The reader located all 5,760 disc centers within two pixels in Wan’s 128 × 128 reconstructions. At 192, all were exact.** The 192 run used 10.29 GiB peak active memory and 19.96 GiB for the process at the final reading. At 256 the edge contrast was 93.8% of the original.

[Compare frames](/home/user/data/research/visual-motor-agent/exp_00458/comparison.html) · [Watch the motion](/home/user/data/research/visual-motor-agent/exp_00458/videos/forecast.mp4) · [Full results](/home/user/data/research/visual-motor-agent/exp_00458/summary.json)

![Original Discs and the frozen Wan reconstructions at four sizes](images/accuracy.png)

## Can we still find the discs?

Wan received the actual moving images at each resolution. The question was whether the frozen encoder and decoder preserve the positions and movement of four discs. We used 180 clips from four open recordings. Each of the last eight frames has two food and two poison discs. The counts below are out of 2,880 per kind. A perfect clip requires all 32 centers exactly right.

| Input | Food ≤2 px | Exact food | Missed food | Poison ≤2 px | Exact poison | Missed poison | Perfect clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 2,880 | 2,880 | 0 | 2,880 | 2,880 | 0 | 180 |
| copy | 2,841 | 5 | 0 | 2,880 | 408 | 0 | 0 |
| 64 | 2,880 | 2,878 | 0 | 1,460 | 1,303 | 1,413 | 0 |
| 128 | 2,880 | 2,880 | 0 | 2,880 | 2,864 | 0 | 165 |
| 192 | 2,880 | 2,880 | 0 | 2,880 | 2,880 | 0 | 180 |
| 256 | 2,880 | 2,880 | 0 | 2,880 | 2,880 | 0 | 180 |

The project reader searches for translations of each known mask around the true location. It uses the other objects and background as a reference. It is a test of what survived reconstruction, with access to the original scene. It counts a detection only when fitting that object improves the match. A miss has no positive improvement. A detected center can still fall outside the two-pixel radius. The exact count requires a zero-pixel shift. The clean row checks how well this reader works on the originals. The copy row uses the preceding real frame at each step.

At 64, the larger solid food discs were almost always centered. The smaller poison discs with a 2 × 2 checker pattern accounted for all 1,413 misses. Size, speed and texture all differ between the two kinds. This comparison cannot isolate their effects. See the [checker pattern across resolutions](/home/user/data/research/visual-motor-agent/exp_00458/comparison.html#clip/1/25/3/native).

Copying one frame already kept 5,721 of 5,760 centers within two pixels, yet only 413 were exact. This is why we also checked the strict counts. At 128, all 16 displaced centers belonged to poison discs. At 192 the center readout had no remaining errors across the four recordings.

Here are the counts of exact positions by recording, out of 1,440 each.

| Recording | 64 | 128 | 192 | 256 |
| --- | ---: | ---: | ---: | ---: |
| 1001 | 1,011 | 1,435 | 1,440 | 1,440 |
| 3001 | 1,047 | 1,437 | 1,440 | 1,440 |
| 3002 | 1,068 | 1,435 | 1,440 | 1,440 |
| 3003 | 1,055 | 1,437 | 1,440 | 1,440 |

## How sharp are the edges, and how well does motion survive?

These numbers cover the last eight frames of each clip and include the change from the last history frame to the first of the eight.

| Input | MAE | RMSE | Edge RMSE | Contrast, % | Motion MAE | Motion RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 |
| copy | 3.15 | 16.16 | 37.44 | 56.18 | 3.15 | 16.16 |
| 64 | 4.15 | 12.93 | 37.13 | 43.82 | 4.38 | 12.93 |
| 128 | 1.79 | 5.87 | 17.29 | 71.00 | 1.89 | 6.49 |
| 192 | 0.90 | 3.13 | 9.36 | 87.50 | 1.09 | 4.06 |
| 256 | 0.59 | 1.98 | 5.93 | 93.81 | 0.76 | 2.69 |

Edges are horizontal or vertical neighbor pairs that differ by at least 32 gray levels in the original. Edge RMSE measures error at both endpoints of each pair. Contrast measures how much of the signed change across those edges survives, relative to the original. A value of 100% matches the original total. Motion error compares the changes between successive decoded frames against the actual changes. Copy implies zero change from each previous true frame. MAE and RMSE are mean absolute and root mean square errors in gray levels out of 255.

The jump from 64 to 128 cut the motion error from 12.93 to 6.49. At 192 every center was right while the edges still had only 87.5% of the original contrast. At 256, motion error was 2.69 and edge RMSE was 5.93. These measures still distinguish the decoded images when counting centers cannot.

For all 5,760 scored frames and 5,580 transitions within the 180 clips we get the following.

| Input | MAE | RMSE | Edge RMSE | Contrast, % | Motion MAE | Motion RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 |
| copy | 3.15 | 16.18 | 37.46 | 56.18 | 3.15 | 16.18 |
| 64 | 4.10 | 12.76 | 36.57 | 45.37 | 4.38 | 12.88 |
| 128 | 1.81 | 5.85 | 17.23 | 71.53 | 1.93 | 6.53 |
| 192 | 0.92 | 3.08 | 9.17 | 88.13 | 1.12 | 4.04 |
| 256 | 0.63 | 1.97 | 5.85 | 94.04 | 0.80 | 2.68 |

## How much GPU memory does it use?

| Side | Values per code | Peak allocated, GiB | Peak reserved, GiB | Process, GiB | Seconds per clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| [64](/home/user/data/research/visual-motor-agent/exp_00458/run_64.json) | 1,024 | 0.57 | 0.61 | 0.91 | 0.54 |
| [128](/home/user/data/research/visual-motor-agent/exp_00458/run_128.json) | 4,096 | 10.03 | 10.14 | 10.43 | 1.59 |
| [192](/home/user/data/research/visual-motor-agent/exp_00458/run_192.json) | 9,216 | 10.29 | 19.67 | 19.96 | 2.96 |
| [256](/home/user/data/research/visual-motor-agent/exp_00458/run_256.json) | 16,384 | 10.39 | 19.53 | 19.82 | 4.76 |

Each size ran in a fresh process on the RTX 3090 with a batch of one. Wan 2.1 has 126,892,531 parameters. Its float32 weights occupy 484.06 MiB, already included in the allocations. PyTorch's peak allocation measures active memory. Its reservation also includes the allocator cache. The process column is a single `nvidia-smi` reading after the last clip, with the model loaded, and includes CUDA overhead. It can differ from the peak. The columns overlap and should never be added. These measurements apply to this inference configuration. They do not establish the minimum required VRAM.

The time covers the complete reconstruction loop for 180 clips, including resizing and writing the output array, divided by 180. Model loading, scoring and playback are excluded. Each clip produces nine codes, each with 16 channels and spatial dimensions equal to one eighth of the enlarged side. There was no Transformer or training.

At 256, CUDA logged four failed requests of roughly 36.5 to 37.0 GiB during the first clip. Wan still processed the full 256 × 256 images on the 24 GiB card. Failed requests do not enter the successful allocation figures. The nonmonotonic reservations show why the process footprint cannot be estimated by simply multiplying the image area by a constant. We did not trace the internal choice of CUDA kernels.

## What we held fixed

We took 45 evenly spaced regular starts from each of the [four open Discs recordings](../dev/cross_discs.py). The local indices are `floor((j+0.5) × 256 / 45)` for j from 0 to 44. At each start s we fed the clean frame at s−24 as an anchor, 24 frames ending at s, then eight more actual frames. We scored the 32 non-anchor frames. Samples within a clip are correlated. The closed exam stayed sealed.

We copied each original pixel to a 1 × 1, 2 × 2, 3 × 3 or 4 × 4 square and passed grayscale through all three RGB channels. We decoded posterior means, saved native grayscale bytes, averaged each aligned footprint back to one original pixel and rounded ties to the nearest even byte. All four conditions used the same clips, masks and detector. This measures reconstruction. Successful tracking here does not show that a predictor can generate the next frame.

On the cursor test in [vm457](../00457-wan-middle/README.md), the same four resolutions restored all eight boards and commands in 0, 5, 121 and 180 of 180 clips. For Discs we used the center of each known object as the test. The cursor reader demanded a recognizable cross, a correct board and a command. Those criteria differ. In particular, 192 is sufficient for locating these discs but the cursor reader still struggles when the cross and ring coincide.

## Checks and reproduction

[Reconstruction](../dev/wandiscs.py) · [Scoring](../dev/wandiscs_scores.py) · [Independent checks](../dev/wandiscs_verify.py) · [Viewer and video](../dev/wandiscs_media.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00458/run.json) · [Log](/home/user/data/research/visual-motor-agent/exp_00458/logs/reconstruct.log) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00458/SHA256RESULT)

From this directory run `make test run OUT=/tmp/vm458-copy` and `make replay OUT=/tmp/vm458-copy` with the cached Wan files. If needed run `make setup fetch` first with a fresh `EXTRA` directory and reuse the path. Keep the default four sizes for the full comparison. The viewer includes 16 selected clips, and the video follows one disc in each recording. All results use all 180 clips. The verifier rebuilds the original films from simulator physics, checks hashes and independently recomputes positions and pixel errors from saved reconstructions.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00458/tag-verification.log) passed 76 tests, the visual audits and CPU checks. It regenerated the source films and matched all 32 native frames from the first and last clips at each size on GPU. It checked the scores on every saved frame. The scores, images, viewer and video matched byte for byte.

## Next

For Discs, use 128 if the two-pixel tolerance is enough or 192 if exact centers matter. For a shared system, check paired maze frames before replacing the game-trained encoder and decoder. To see whether Wan could fit alongside a predictor, measure the same batch with a smaller inference workspace or lower precision and repeat the quality checks.
