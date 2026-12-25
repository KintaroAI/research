# vm-00437 · Can the encoder and decoder restore a crisp cursor board?

**Complete · 2026-12-25.** Source `exp/vm-00437` · [Plan](../tasks/00452-board-vision.md) · [Reproduce](Makefile)

**Yes. With added noise of 50 gray levels, the denoising model preserved every object's position in all four frames on 1,223 of 1,224 clips.** The clean-trained model managed 273. Average edge error dropped from 25.29 to 5.23 gray levels. Both models passed the clean-image requirements. The Denoise checkpoint at 20k is a candidate for board observations. Its latent representation has changed, so the existing Transformer keeps its original vision.

[Compare frames and crops](/home/user/data/research/visual-motor-agent/exp_00437/comparison.html) · [Step through 14 moves](/home/user/data/research/visual-motor-agent/exp_00437/moves.html) · [Gameplay video](/home/user/data/research/visual-motor-agent/exp_00437/videos/moves.mp4) · [Vision video](/home/user/data/research/visual-motor-agent/exp_00437/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00437/summary.json)

![An Up command with the original, input and three reconstructions. The lower example uses added noise.](images/accuracy.png)

## What did the networks learn?

[vm-00436](../00436-dream-horizon/README.md) found blur even when we supplied the true board. We started two copies of [the shared vision checkpoint](../00222-duration/README.md), originally trained on Breakout, Discs and text. Each encoder still compresses four 64×64 grayscale frames into 64 channels on a 4×4 grid. The decoder produces all four frames individually. The old model and every Transformer remained untouched.

Each copy received 20,000 updates of 48 clips, with identical clean game targets. Half the clips have one of the five command squares lit, chosen independently of the scene. The game varies the 48 lit pixels within that square from frame to frame. Clean sees the original. Denoise saw 239,782 clean clips and 720,218 with independent Gaussian noise per pixel and frame. We sampled one standard deviation per corrupted clip uniformly between 5 and 50, rounded and clipped inputs to 0–255, and kept the original targets including their command patterns.

Both models use squared error on 0–1 pixels weighted by one plus eight times target brightness, plus the average squared error in horizontal and vertical first differences. Fresh AdamW without weight decay used 0.0003 for 12k updates, then 0.0001. The pool of 36,923 layouts excluded all held cursor–goal pairs and both reserved obstacle positions per goal. Neither actions nor coordinates enter the network as labels.

## How sharp are the results?

Each noise level uses the same 180 held empty boards, 360 obstacle boards and 72 held boards with the cursor on its target. Each appears once unlit and once with a command. We read each frame using the five original sharp tile templates. An exact clip requires all cursor, target and obstacle positions or absences to match, without a tie, in **every** frame. Pixel-perfect reconstruction is a stronger condition. We also measure absolute error in signed brightness changes along clean board edges of at least 64 gray levels. Lower is better.

| Input noise σ | Model at 20k where applicable | Exact clips / 1,224 | Board pixel error | Occupied tile error | Edge error |
|---:|---|---:|---:|---:|---:|
| 0 | Shared | 0 | 16.93 | 54.26 | 160.75 |
| 0 | Clean | 1,223 | 0.38 | 3.72 | 5.67 |
| 0 | Denoise | 1,224 | 0.31 | 3.23 | 4.25 |
| 25 | Clean | 1,197 | 1.56 | 7.78 | 13.17 |
| 25 | Denoise | 1,224 | 0.33 | 3.33 | 4.54 |
| 50 | No processing | 1,211 | 32.30 | 34.17 | 46.18 |
| 50 | Shared | 0 | 24.82 | 56.78 | 163.08 |
| 50 | Clean | 273 | 3.60 | 13.78 | 25.29 |
| 50 | Denoise | 1,223 | 0.39 | 3.75 | 5.23 |
| 75 | No processing | 462 | 43.74 | 47.41 | 65.97 |
| 75 | Clean | 0 | 8.32 | 21.23 | 39.74 |
| 75 | Denoise | 1,142 | 0.82 | 5.10 | 7.43 |

The template reader tolerated noise surprisingly well on its own. At σ 50 the larger benefit of Denoise is the visible restoration of shape and edges. Clean reduced pixel error but introduced extra marks. A single false cursor in one frame fails the clip. The one Denoise failure at σ 50 was an unlit overlap board where the obstacle at cell 35 resembled a second cursor. The zero on Shared uses the original sharp templates. The earlier blur-calibrated reader could still locate objects in many shared reconstructions.

All three models retained the brightest command on 612/612 lit clips at every final noise level. Denoise never lit a blank above the threshold of 114.375 averaged over a square and four frames. Clean did so 13 times at σ 75. The precise random light pattern is harder. Denoise's mean absolute error inside the active square at σ 50 was 48.28 gray levels, worse than the noisy input's 32.42. Command identity survived even when individual speckles changed.

| Updates | Clean exact at σ 50 | Denoise exact at σ 50 | Clean edge error | Denoise edge error |
|---:|---:|---:|---:|---:|
| 500 | 1,042 | 1,206 | 44.48 | 28.96 |
| 3,000 | 1,184 | 1,219 | 26.08 | 10.61 |
| 6,000 | 1,146 | 1,222 | 24.05 | 7.73 |
| 12,000 | 621 | 1,224 | 25.87 | 6.04 |
| 20,000 | 273 | 1,223 | 25.29 | 5.23 |

Denoise passed the planned clean and noise criteria at both 12k and 20k. Edge error improved in the final interval but exact clips at the out-of-range σ 75 dropped from 1,180 to 1,142. Neither checkpoint dominates every metric. This is one seed and one game. We measured input noise, leaving robustness to erroneous predicted codes untested.

## Why does one move show four similar outcomes?

The first game in the [vm-00435](../00435-grown-practice/README.md) recording has all five commands and two successful clicks. The move viewer displays all 112 frames separately. Four command frames select one action, the simulator executes it once, and four frames show the same resulting board. The old Transformer saw real feedback between decisions. We fed a noisy rendering of this game to the new vision model for illustration only. All 14 commands survived. Only the simulator's four outcome images were byte-identical on every move. None of the 14 forecast sets or restored sets were identical. The repeated targets explain the similarity and carry no additional motion within that clip.

## Verification

An independent verifier reconstructed the held probes and training schedule, checked final optimizer states, recounted placements, edge and command metrics, and replayed 528 sampled clips across 44 reconstruction files on CPU within one gray level. The GPU trainer matched 24 direct updates with graph capture including Adam moments and the rate change. The closed exam stayed sealed.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00437/tag-verification.log) passed 61 tests, the visual audits and the CPU reconstruction checks. It regenerated all decoded images, scores, graphics, interactive pages and video byte for byte. An independent replay with the same source reproduced all 40,000 training losses, ten checkpoints and both final optimizer states byte for byte.

## Next

Replace the repeated frames with real consecutive moves. Test reconstruction of changing commands and cursor positions before using a new predictor. A rolling four-move forecast can train once per decision as the fourth real outcome arrives.
