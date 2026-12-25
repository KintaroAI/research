# vm-00439 · Board vision with zero to ten obstacles

**Complete · 2026-12-25.** Source `exp/vm-00439` · [Plan](../tasks/00454-many-obstacles.md) · [Reproduce](Makefile)

**The new model improved 1,000-pass retention from 50.8% to 79.6% on clean starts and from 50.9% to 76.6% at σ 25.** Every board with the command strip off stayed correct throughout the new model's test. With one square lit, only 59.2% and 53.2% of boards respectively were correct at the end. The command itself always stayed readable.

[Compare individual frames](/home/user/data/research/visual-motor-agent/exp_00439/comparison.html) · [Watch the feedback test](/home/user/data/research/visual-motor-agent/exp_00439/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00439/summary.json) · [40k checkpoint](/home/user/data/research/visual-motor-agent/exp_00439/Once/vision_40000.pt)

![The same board with zero, five and ten obstacles, then ten after 1,000 passes.](images/accuracy.png)

In the viewer, try layout 37 with zero obstacles, σ 0, frame 1 and pass 1,000. Switch the command from Unlit to Lit. In the Once column the cursor disappears even though the Up square stays lit.

## Does a single pass preserve the board?

The viewer labels the previous [20k Denoise model](../00437-board-vision/README.md) **Prior**. **Once** is the new 40k model. Both used one reconstruction per training example and started from [shared vision](../00222-duration/README.md). Here we ask whether more varied boards, milder noise and longer training together improve the stability of repeated reconstruction seen in [vm-00438](../00438-vision-loop/README.md).

We tested 60 held cursor–target pairs and 12 held positions where the cursor touches the target. For each position we increased the obstacle count one block at a time from 0 to 10. Each had two versions, with and without a lit command square. The same lighting and Gaussian noise draws apply across counts. Each accuracy column below is out of 1,584 clips. A clip passes only if all 36 cells match their expected objects across all four frames. We classify each 7×7 tile by nearest sharp game template. A tie fails the frame. Exact object placement allows pixel differences.

| Input or training step | Correct σ 0 | σ 12 | σ 25 | Board error σ 0 | σ 25 | Edge error σ 0 | σ 25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Input | 1584 | 1584 | 1584 | 0.000 | 18.784 | 0.000 | 25.625 |
| Prior | 1584 | 1584 | 1584 | 0.657 | 0.696 | 3.361 | 3.585 |
| 500 | 1584 | 1584 | 1584 | 2.035 | 2.348 | 7.119 | 8.465 |
| 3000 | 1584 | 1584 | 1584 | 0.498 | 0.663 | 1.513 | 2.244 |
| 6000 | 1584 | 1584 | 1584 | 0.317 | 0.443 | 1.056 | 1.578 |
| 12000 | 1584 | 1584 | 1584 | 0.273 | 0.394 | 0.944 | 1.387 |
| 20000 | 1584 | 1584 | 1584 | 0.255 | 0.345 | 0.954 | 1.292 |
| 30000 | 1584 | 1584 | 1584 | 0.165 | 0.235 | 0.775 | 1.146 |
| 40000 | 1584 | 1584 | 1584 | 0.150 | 0.211 | 0.747 | 1.095 |

Board error is the mean absolute pixel difference over the 48×48 game area. Edge error measures the mean absolute error in horizontal and vertical differences where neighboring clean pixels differ by at least 64. Both errors are measured in gray levels.

Even the raw σ 25 inputs passed every object check. All checkpoints also read 792/792 lit commands correctly with zero false activations on the 792 unlit clips at each noise level. The planned 99% first-pass target was easy here. Pixel and edge errors reveal the improvement that object counts miss. At σ 25 the final model reduced average edge error from Prior's 3.585 to 1.095. Both board and edge errors fell from 30k to 40k at both noise endpoints.

## What happens when a reconstruction becomes the next input?

We froze both models and ran 1,000 passes including the initial reconstruction. Each later pass received the previous four decoded frames together, rounded to ordinary 8-bit game pixels. Only the starting image receives noise. There is no averaging, command execution, Transformer or learning in this loop. Both models face exactly the same boards here. The earlier report used different layouts and a higher noise level.

| Pass | Prior σ 0 | Once σ 0 | Prior σ 25 | Once σ 25 | Once board error σ 0 | σ 25 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1584 | 1584 | 1584 | 1584 | 0.150 | 0.211 |
| 2 | 1504 | 1584 | 1490 | 1584 | 0.172 | 0.170 |
| 10 | 912 | 1522 | 905 | 1475 | 0.295 | 0.312 |
| 100 | 818 | 1295 | 816 | 1255 | 0.503 | 0.550 |
| 1000 | 804 | 1261 | 807 | 1213 | 0.566 | 0.608 |

Once made its first object errors at pass 5 in both conditions. With σ 25, the second pass actually improved average board error from 0.211 to 0.170 before the deterioration. By pass 1,000 both models missed the planned 99% board retention threshold. Since every board passed on the first pass, final accuracy and retention have identical denominators.

### The remaining failures are concentrated on boards with a lit command

We split the traces by command presence after inspecting the results. Each cell counts fully correct boards out of 792. “Throughout” requires correct objects on all 1,000 passes.

| Start | Command strip | Prior at end | Once at end | Once throughout |
|---|---|---:|---:|---:|
| Clean | Off | 426 | 792 | 792 |
| Clean | Lit | 378 | 469 | 459 |
| σ 25 | Off | 426 | 792 | 792 |
| σ 25 | Lit | 381 | 421 | 413 |

The new model preserved 1,251 clean and 1,205 noisy clips without interruption. Ten clean and eight noisy clips recovered by the final pass. Both models kept all 792 lit commands readable by the brightest-square rule at every pass and never falsely activated an unlit strip. The originally active square can remain the brightest even as objects elsewhere change.

The clean comparison pairs the same board with and without a command. At σ 25 the two versions have independent noise draws. The split suggests testing the role of command texture. It cannot tell us which part of the lit image drives drift. [Breakdown by lighting](/home/user/data/research/visual-motor-agent/exp_00439/lighting.json)

### Fully correct clips at pass 1,000 out of 144 per count

| Obstacles | Prior σ 0 | Once σ 0 | Prior σ 25 | Once σ 25 |
|---:|---:|---:|---:|---:|
| 0 | 141 | 131 | 141 | 128 |
| 1 | 129 | 129 | 130 | 124 |
| 2 | 112 | 128 | 113 | 121 |
| 3 | 94 | 124 | 95 | 117 |
| 4 | 80 | 118 | 81 | 110 |
| 5 | 71 | 112 | 72 | 108 |
| 6 | 65 | 107 | 64 | 103 |
| 7 | 49 | 104 | 49 | 102 |
| 8 | 28 | 104 | 27 | 102 |
| 9 | 23 | 102 | 23 | 99 |
| 10 | 12 | 102 | 12 | 99 |

### What happened to the 7,920 original obstacle tiles?

A block counts as kept if its tile reads as a block in every frame at pass 1,000. Crosses and empty tiles likewise require agreement across all four frames. Other includes remaining labels or mixed readings. Extras count previously unblocked positions that read as blocks in at least one frame.

| Model | σ | Kept | Became cross | Became empty | Other | Extras |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 0 | 6784 | 886 | 250 | 0 | 0 |
| Once | 0 | 7668 | 25 | 223 | 4 | 5 |
| Prior | 25 | 6779 | 892 | 249 | 0 | 0 |
| Once | 25 | 7660 | 20 | 234 | 6 | 17 |

The largest gain is on crowded boards. With ten obstacles, 99 of 144 noisy clips kept every object, up from 12. With zero obstacles, performance fell from 141 to 128. One obstacle was a tie on clean starts and a small loss at σ 25. The four and six “other” tiles above all became goals. The earlier block-to-cross problem largely disappeared. A missing block is now the most frequent obstacle error.

## Training, scope and checks

- One seed (45401 for the schedule), 40,000 updates, 48 clips each. The encoder compresses four 64×64 grayscale frames into 64 channels on a 4×4 grid. Both encoder and decoder learned from the clean target, using the same brightness-weighted pixel and spatial difference losses as before. AdamW without weight decay used 0.0003 for 24k updates and 0.0001 for 16k. There was no second reconstruction loss.
- Each clip got a uniformly random integer obstacle count from 0 through 10 and an independent uniformly random integer σ from 0 through 25. Noise was Gaussian per frame and pixel, then rounded and clipped. Of 1,920,000 training clips, 174,313 had zero obstacles and 73,314 were clean. Blocks occupy distinct cells outside cursor and target. Half the clips show a random command independent of board layout. The 48 lit pixels within its square vary across frames.
- The new training set excludes 180 held ordered pairs and all 12 test overlaps. Prior had seen the 12 zero-block overlap layouts, affecting 24 test clips. Prior trained with zero or one obstacle, approximately a quarter clean and otherwise σ 5–50. With several changes to the training recipe and one seed per model, the comparison cannot identify which change mattered most.
- These are static visual probes. Obstacles may block all routes. The test measures neither task success nor the length of a Transformer rollout. The existing predictor and its vision stayed unchanged. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm439-copy` from this directory with a fresh output path, the vm-00222 and vm-00437 archives, and the project's CPU and CUDA environments. The verifier independently checks the schedule, sampled training targets, noise levels, optimizer, saved readouts and histories. For the additional lighting breakdown run `../dev/venv/bin/python ../dev/manyblocks_lights.py --out /tmp/vm439-copy`.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00439/tag-verification.log) passed 70 tests, the visual audits and CPU checks. It regenerated the scores, still image, interactive viewer and video byte for byte. A separate clean replay of the same seed and code reproduced the training schedule, all 40,000 losses, seven checkpoints, final optimizer, 6,336,000 pass records and all saved reconstructions byte for byte.

## Next

Use the frozen 40k model on the same boards and compare an unlit strip, a uniformly lit square at equal average brightness, and the current changing speckle pattern. Hold the noise field fixed across versions. This would test whether variation inside the command square contributes to drift before changing the training loss.
