# vm-00446 · Can a general video autoencoder preserve the cursor game?

**Complete · 2026-12-25.** Source `exp/vm-00446` · [Plan](../tasks/00461-wan-vision.md) · [Reproduce](Makefile)

**Keep the game-trained encoder and decoder for 64 × 64 cursor play.** With the true eight frames in hand, the pretrained Wan 2.1 video VAE kept all eight boards and commands readable on 0/180 sequences. Our frozen Moving model kept 178/180. Wan preserved the command squares far better than the moving cursor. This test evaluates reconstruction alone.

[Inspect the frames](/home/user/data/research/visual-motor-agent/exp_00446/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00446/videos/forecast.mp4) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00446/summary.json) · [Run metadata](/home/user/data/research/visual-motor-agent/exp_00446/run.json)

![The original cursor moves, the game-trained reconstruction and Wan's reconstruction](images/accuracy.png)

## Does the pretrained video model preserve a complete game?

The primary comparison used 180 sequences of 32 observed moves each. The final eight frames were the real continuation. Both encoders received the correct images. No Transformer forecast entered this test.

| Final eight frames | Moving | Wan 2.1 |
|---|---:|---:|
| Correct cursor | 1,440/1,440 | 106/1,440 |
| Correct ring | 1,440/1,440 | 929/1,440 |
| Correct obstacles | 1,438/1,440 | 942/1,440 |
| All board cells correct | 1,438/1,440 | 95/1,440 |
| Correct command above threshold | 1,440/1,440 | 1,440/1,440 |
| All eight boards and commands correct | 178/180 | 0/180 |
| Mean absolute error in gray levels | 1.36 | 4.27 |

**Wan preserved all 1,440 commands, but our reader missed the cursor in most frames.** The tiny cursor is the main failure under the sharp template test. Results concern the game objects recovered by our existing reader. A blurred cross may still be visible to a person. With no clicks in the last eight frames, Wan preserved the ring and obstacle in all 40 frames but the cursor in just seven. There were only five such sequences. The other 175 sequences included at least one new target. Moving kept 173/175 of those continuations exact. Wan kept none.

Across the full 32 frames Moving kept 175/180 complete sequences. All five missed boards had an obstacle error. Wan kept 0/180. Its correct square was brightest on all 5,760 frames. Two of those readings fell below our brightness threshold. Neither model met the 99% complete-clip target on these longer sequences. Moving's 178/180 on the last eight frames is one success short.

Wan gave exactly the same first seven latent time steps when encoding the anchor and 24-frame history alone as it did when also given the eight later frames. The maximum absolute difference over the 180 prefixes was zero.

## What changes with noise and up to ten obstacles?

Each condition has 792 clips and 3,168 frames. The four-frame test requires all four commands and all four boards in a clip. The frame counts for readable commands include the brightness requirement.

| Model | Noise σ | Brightest correct | Readable commands | Correct cursor | Correct board | Complete clips | Mean absolute error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Moving | 0 | 3,168 | 3,168 | 3,168 | 3,168 | 792 | 1.41 |
| Wan | 0 | 3,168 | 3,168 | 258 | 248 | 0 | 4.76 |
| Moving | 25 | 3,168 | 3,168 | 3,168 | 3,168 | 792 | 1.60 |
| Wan | 25 | 3,168 | 2,782 | 7 | 0 | 0 | 12.68 |

| Wan board accuracy | Frames with click in clip | Frames with no click in clip |
| --- | ---: | ---: |
| Clean | 50/1188 | 198/1980 |
| Noisy | 0/1188 | 0/1980 |

Even at σ 25, choosing the brightest command still worked on all 3,168 Wan frames. Of those, 386 were too dim to pass the stricter signal test. The game-trained model was trained with exactly this kind of noise. Wan was used as released.

## What was encoded?

We used only the [Wan 2.1 video autoencoder](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b/vae) from the [Apache-2.0 release](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers). The checkpoint stayed frozen. We repeated each grayscale frame across RGB channels and scaled it to the range −1 to 1. We used the posterior mean, decoded it directly, averaged the three channels and rounded to 8-bit intensities. There was no sampling, text conditioning, denoising diffusion, predictor or fine-tuning.

The [Wan time convention](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py#L472-L495) starts with an extra observed frame. For the longer sequences, Wan received one clean starting board with dim commands, then 24 history frames and eight more real observations from the [vm445 warm probes](../00445-eight-moves/README.md). It compressed these 33 images to nine codes of 16 × 8 × 8 values. We excluded the first decoded image from all scores. [Moving](../00444-moving-board/README.md) only received the same 32 scored frames. It compressed them to eight independent codes of 64 × 4 × 4 values.

Both regular codes contain 1,024 numbers. Wan has four times as many spatial positions and one quarter as many channels. It also uses temporal context from the anchor and earlier codes. A predictor using Wan would need to manage that context and adapt the spatial layout. We never passed Wan codes into the trained game Transformer.

The shorter test used 72 paths at 11 nested obstacle counts, with and without σ 25 Gaussian input noise. Wan also received a **clean** predecessor with its command strip off, even for the noisy clips. The eight-frame and four-frame scores include random scene changes because the true frames were observed. The refresh group counts any click within the scored segment, including its first move. The tests reuse paths and contexts. No closed exam was used.

## Scoring and runtime

Each frame must match all 36 cells under the same nearest sharp sprite templates as vm444. Ties fail. A command passes if its correct square is uniquely brightest and averages at least 114.375 out of 255. A complete clip requires every board and command in the scored segment. These tests measure usability with our current reader, which may miss a blurry but recognizable object.

We timed complete batches of eight on the RTX 3090 in deterministic FP32 with TF32 disabled. Medians cover encode, decode and output conversion after a warm-up, excluding input preparation, storage and the prefix comparison. The 32-frame test used 22 full batches. Moving took 1.67 ms per batch, compared with 4,285 ms for Wan including its anchor. On the four-frame clean test the respective medians were 0.73 ms and 834 ms over 99 batches. These are timings of this implementation on very small images. Mixed precision and optimized video inference were outside this test. Moving has 1,414,148 parameters and Wan has 126,892,531.

## Reproduction

Use the project CPU environment and the CUDA PyTorch environment on the RTX 3090. From this directory run `make setup fetch` with a fresh `EXTRA` directory if the dependencies and cached weights are missing. Then run `make test run OUT=/tmp/vm446-copy` and `make replay OUT=/tmp/vm446-copy`. The [Makefile](Makefile) locates the vm444 and vm445 archives. It installs the pinned Diffusers packages into an isolated folder. The fetch command checks both file hashes against the pinned release. The GPU run uses local weights only.

[Model interface](../dev/wanboard.py) · [Scoring](../dev/wanboard_scores.py) · [Verification](../dev/wanboard_verify.py) · [Replay](../dev/wanboard_replay.py) · [Viewer](../dev/wanboard_media.py) · [Dependency versions](../dev/wanboard_requirements.txt)

The first GPU replay combined seven examples from full batches with one example from the last batch of four. For that last example six decoded Wan pixels differed by one gray level. The replay utility now preserves batch sizes and includes all four final rows. Every replayed pixel matched. The model, source images and measurements were unchanged. The [first check log](/home/user/data/research/visual-motor-agent/exp_00446/src/first-check/tag-replay.log) records the discrepancy.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00446/tag-verification.log) passed 53 tests, the visual audits and CPU checks. It reproduced all scores, the figure, viewer and video byte for byte. Direct GPU replays matched every decoded pixel from both models on twelve long sequences and eight examples per short condition, including the history-only Wan prefix check. The remaining clips were verified from the saved pixels.

## Next

Keep the fast game-specific visual interface and the demonstration checkpoint from [vm445](../00445-eight-moves/README.md). Compare play with learning switched off to the recorded online run. The near-perfect recovery of real moving cursors with Moving leaves the predictor and training signal as priorities. Wan could still be useful on higher-resolution natural video. This experiment gives no evidence either way on those inputs.
