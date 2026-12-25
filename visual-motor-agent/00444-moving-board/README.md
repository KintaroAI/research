# vm-00444 · Can one visual code preserve four successive moves?

**Complete · 2026-12-25.** Source `exp/vm-00444` · [Plan](../tasks/00459-moving-board.md) · [Reproduce](Makefile)

**Yes. Training on moving sequences raised first-pass reconstruction from 0/792 to 792/792 complete clips on both clean and noisy inputs.** All four boards and all four commands were correct. The first saved checkpoint to reach that score was 20k. Over 1,000 repeated reconstructions, 656 clean clips and 639 noisy clips stayed correct with commands visible. The main remaining weakness was refreshing the scene after a click.

[Play the four moves](/home/user/data/research/visual-motor-agent/exp_00444/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00444/videos/forecast.mp4) · [Static scores](/home/user/data/research/visual-motor-agent/exp_00444/Static/summary.json) · [Moving scores](/home/user/data/research/visual-motor-agent/exp_00444/Moving/summary.json) · [Paired results](/home/user/data/research/visual-motor-agent/exp_00444/paired.json) · [Moving weights](/home/user/data/research/visual-motor-agent/exp_00444/Moving/vision_40000.pt)

## Which clips survived?

Each column counts clips out of 792. **Boards** requires all objects in all four frames. **Commands** requires the correct bright square on all four frames, or a dark strip for Off. **Both** requires the entire clip to pass both tests. The final column counts only uninterrupted successes through 1,000 passes.

| Model | Strip | Noise σ | Boards at 1 | Commands at 1 | Both at 1 | Both at 10 | Both at 1,000 | Both throughout |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Static | Speckled | 0 | 0 | 22 | 0 | 0 | 0 | 0 |
| Static | Speckled | 25 | 0 | 22 | 0 | 0 | 0 | 0 |
| Static | Off | 0 | 0 | 792 | 0 | 0 | 0 | 0 |
| Static | Off | 25 | 0 | 792 | 0 | 0 | 0 | 0 |
| Moving | Speckled | 0 | 792 | 792 | 792 | 720 | 656 | 656 |
| Moving | Speckled | 25 | 792 | 792 | 792 | 710 | 639 | 639 |
| Moving | Off | 0 | 792 | 792 | 792 | 725 | 693 | 693 |
| Moving | Off | 25 | 792 | 792 | 792 | 713 | 689 | 689 |

## Can the existing static model read moves?

The [static-board comparison](../00443-pass-depth/README.md) chose Noisy. We used its training recipe for the new run, starting again from vm222. The second reconstruction gets independent σ 0–25 Gaussian noise after rounding the first output. The average of the two reconstruction losses trains the shared weights through both passes. At 40k, the numbers of complete static clips retained through 1,000 passes were 782 clean and 778 noisy with Noisy, compared to 414 and 414 with Ten. Each count requires the objects and command to survive. We froze that two-pass checkpoint and tested it unchanged on moving clips.

On moving clips **it reconstructed zero complete four-frame boards out of 792** on the first pass, in both lighting conditions and at both noise levels. On clean Speckled clips, just 75 of 3,168 individual frames had a correct cursor mask. The four commands stayed correct and bright together on 22 of 792 clips. Training on still scenes gave no guarantee of preserving the order and locations of a changing scene.

## What changed during training?

The [learning curve](/home/user/data/research/visual-motor-agent/exp_00444/learning.csv) reports first-pass joint successes with the game's normal command squares. Every saved checkpoint recovered all 792 command sequences in both conditions. The gains came from the board objects.

| Updates | 500 | 3k | 6k | 12k | 20k | 30k | 40k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 484 | 696 | 733 | 787 | 792 | 792 | 792 |
| σ 25 | 380 | 684 | 735 | 787 | 792 | 792 | 792 |

All four test conditions passed the first-pass 99% criterion at 40k, including the dark strip. The score checks object identities and positions and the command signal, so fine pixel errors can remain. From 20k to 40k, board mean absolute error fell from 0.779 to 0.598 gray levels on clean lit clips and from 0.983 to 0.833 at σ 25.

## Where does repeated feedback fail?

The first joint error appeared on pass two with clean lit input and pass three with noise. At pass 1,000, all board objects still matched through the four frames on 678 clean clips and 677 noisy ones. Commands stayed bright and correct in all four frames on 758 and 748 respectively. Defects overlap, so the joint counts in the table are lower.

After scoring, we separated clips where a click changed the target **between visible frames** from those without that transition. A click before frame one changes the hidden starting board into the first visible board, so the transition itself is unseen. To reproduce the split, group clips by whether any of the last three actions in `samples.npz` equals 4 (Click).

| Visible scene refresh | Clips | Clean correct at 1,000 | σ 25 correct at 1,000 |
|---|---:|---:|---:|
| Yes | 231 | 125 (54.1%) | 114 (49.4%) |
| No | 561 | 531 (94.7%) | 525 (93.6%) |

The gap persists when the strip is dark. Of the 99 clean and 103 noisy dark clips that failed, 95 and 99 respectively included a visible scene refresh. This points toward difficulty keeping a changing scene intact. Different trajectories and layouts also differ in difficulty. The experiment cannot identify the sole cause.

## Four different moments in one code

Each 64 × 64 frame shows the result of **one action**. A hidden starting position lets us apply the first move before drawing frame one. The active square records the command that led to the displayed board. In half of training clips all five squares stay dim, while the same motion rules still apply. The frozen tests pair lit and dark versions of every trajectory. When lit, 48 of the 64 pixels in the command square are bright. We score the brightest square in **each frame**.

For example, path 16 goes Right, Down, Click, Right. In row and column coordinates numbered from one, the cursor starts at (2, 4), moves right to (2, 5), then down to the ring at (3, 5). Clicking moves the target to (2, 5) and refreshes the obstacles. The cursor ends at (3, 6). Compare frames two and three to see why a model that copies a single board four times will fail this test.

![A moving sequence from the comparison viewer](images/accuracy.png)

The encoder compresses all four frames to one 64 × 4 × 4 code. The decoder reconstructs all four together. A feedback pass feeds those four outputs back as rounded 8-bit pixels in the same order. The full 1,000 passes include the initial reconstruction and 999 re-encodings. This tests whether a clip survives repeated coding. It does not create 4,000 new moves.

## How the clips were made

[The generator](../dev/movingboard.py) samples legal paths one cell at a time. It favors new directions over immediate reversals and sometimes prefers moves toward the target. It clicks when the cursor is over the ring. A click changes the target and refreshes any obstacles, keeping their count. We place zero to ten blocks around each sampled path so every recorded move is legal. No blocked attempts, missed clicks or collisions are taught. The model learns to reconstruct these images without access to coordinates, action labels or a game engine.

Each of the 40,000 training updates uses 48 clips. All 1,920,000 have visible motion. Of these, 497,667 include a click and 1,771,047 use both movement axes. The 180 reserved cursor–target pairs and 12 reserved overlaps never appear, including the hidden starting states. The input noise scale varies from 0 through 25. AdamW uses 0.0003 through update 24,000, then 0.0001. There is one optimizer update per batch and one training run per setup. Both started from the same vm222 weights. The path, lighting and first noise draws differ. The second noise draws match.

We test 72 paths with 11 nested obstacle counts. The 792 clips share paths, light patterns and noise across counts. Each first visible position is reserved. Later frames may contain familiar positions. On 231 clips a click changes the board between visible frames. Each clip is tested clean and at σ 25 with noise only on the first input.

## Reading the scores

All 36 cells in a frame must match the cursor, ring and obstacle locations under the original sharp tile templates. A correct lit command has the intended unique brightest square and a mean of at least 114.375 gray levels on that square. An unlit frame passes when every square is below threshold. A **joint** success requires all objects and command states to be correct in all four frames. An uninterrupted success must pass on every reconstruction. First-pass joint accuracy on lit clips determines whether movement training helped. The 99% target is 785 of 792 clips. We report long-term feedback separately.

This study tests the vision system on observed sequences. We did not train a Transformer to predict the next move or choose actions. No closed exam was used.

## Reproduction

Run `make test run OUT=/tmp/vm444-copy` from this directory with a fresh output folder and the vm222 and vm443 archives. To check the initial training and sample the long tests again, run `make replay OUT=/tmp/vm444-copy`. The [selection and training code](../dev/movingboard_train.py) records the hashes of the static candidate traces and the chosen checkpoint. The [evaluator](../dev/movingboard_eval.py) saves the decoded frames and object and command masks. The [scores](../dev/movingboard_scores.py) read the pixels again on CPU. The [verification](../dev/movingboard_verify.py) independently checks legal motion, held positions, all 1,920,000 teaching clips, 240 sampled rendered targets, optimizer state, saved images, paired scores and 352 one-step CPU replays. The [viewer and video](../dev/movingboard_media.py) show saved pixels in order within each clip, with separate controls for feedback passes.

The additional [first-pass checkpoint scores](/home/user/data/research/visual-motor-agent/exp_00444/learning.csv) use the same Speckled test clips. To regenerate the table, use `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 ~/venvs/vm-gpu/bin/python ../dev/movingboard_learning.py --out /tmp/vm444-copy` after training and evaluation.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00444/tag-verification.log) passed 184 tests, the visual audits and CPU checks. It regenerated the training schedule, held clips, selection, scores, tables, still image, interactive viewer and video byte for byte. The GPU replay matched every training loss and weight through update 500 and all saved frames and metrics from 1,000 feedback passes for 256 clips per model. Later training updates were checked from the recorded outputs.

## Next

Freeze the moving encoder and decoder. Give a fresh Transformer recent real observations and have it predict one code representing the next four moves and resulting boards. First score the four positions separately with real feedback. Separate the transition to a randomly placed target after a click from the decision to click and the predictable cursor motion. Previous pixels alone do not determine the new ring location.
