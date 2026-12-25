# vm-00443 · Ten reconstructions or a noisy second pass?

**Complete · 2026-12-25.** Source `exp/vm-00443` · [Plan](../tasks/00458-pass-depth.md) · [Reproduce](Makefile)

**Add noise on the second pass.** With the usual speckled command, the two-pass model trained with fresh noise kept 782 of 792 boards correct throughout 1,000 reconstructions, both clean and at σ 25. The original two-pass model kept 756 and 753. Ten passes of training kept only 414 in either condition. Noisy is our best learned setup here. It still falls short of the brightness and 99% board criteria.

[Compare frames](/home/user/data/research/visual-motor-agent/exp_00443/comparison.html) · [Watch the 1,000-pass test](/home/user/data/research/visual-motor-agent/exp_00443/videos/forecast.mp4) · [Every pass](/home/user/data/research/visual-motor-agent/exp_00443/retention.csv) · [Noisy scores](/home/user/data/research/visual-motor-agent/exp_00443/Noisy/summary.json) · [Ten scores](/home/user/data/research/visual-motor-agent/exp_00443/Ten/summary.json)

![Boards and commands surviving without interruption at both noise levels](images/retention.png)

## How many survived?

Each entry is out of 792 clips. First and final refer to the board at passes 1 and 1,000. All remaining counts require success on every pass. Winner checks the unique brightest square. Command adds the brightness requirement, or a dark strip when Off. Both requires an intact board and a correct command.

| Model | Display | σ | First | Final | Board throughout | Winner throughout | Command throughout | Both throughout |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Twice | Speckled | 0 | 792 | 756 | 756 | 786 | 786 | 756 |
| Twice | Speckled | 25 | 792 | 753 | 753 | 790 | 790 | 752 |
| Twice | Uniform | 0 | 792 | 785 | 785 | 791 | 791 | 785 |
| Twice | Uniform | 25 | 792 | 780 | 780 | 787 | 787 | 779 |
| Twice | Off | 0 | 792 | 792 | 792 | — | 792 | 792 |
| Twice | Off | 25 | 792 | 792 | 792 | — | 792 | 792 |
| Noisy | Speckled | 0 | 792 | 782 | 782 | 792 | 792 | 782 |
| Noisy | Speckled | 25 | 792 | 782 | 782 | 792 | 787 | 778 |
| Noisy | Uniform | 0 | 792 | 765 | 765 | 792 | 792 | 765 |
| Noisy | Uniform | 25 | 792 | 755 | 755 | 792 | 792 | 755 |
| Noisy | Off | 0 | 792 | 792 | 792 | — | 792 | 792 |
| Noisy | Off | 25 | 792 | 792 | 792 | — | 792 | 792 |
| Ten | Speckled | 0 | 420 | 414 | 414 | 792 | 792 | 414 |
| Ten | Speckled | 25 | 420 | 414 | 414 | 792 | 792 | 414 |
| Ten | Uniform | 0 | 420 | 414 | 414 | 792 | 792 | 414 |
| Ten | Uniform | 25 | 420 | 414 | 414 | 792 | 792 | 414 |
| Ten | Off | 0 | 420 | 414 | 414 | — | 792 | 414 |
| Ten | Off | 25 | 420 | 414 | 414 | — | 792 | 414 |

## Noisy second pass

**Adding noise to the second training input improved the usual speckled boards at both noise levels.** Noisy kept 782/792 (98.74%) correct through 1,000 passes with either start. That is 26 additional boards at σ 0 and 29 at σ 25 versus Twice. On the same individual boards, Noisy gained 36 and lost 10 relative to Twice on clean starts, and gained 35 and lost 6 on noisy starts. Manual command averaging still led by two boards in each condition. The separate 99% threshold was three boards away.

Commands held throughout on all clean Speckled clips. At σ 25 the intended command was the unique winner on every pass, yet five Left commands from three layouts dropped below the brightness threshold. At the end their means ranged from 110.64 to 113.52 against a threshold of 114.375. With Twice the intended square lost its lead on two noisy clips. Consequently the model passed the planned numerical improvement test and missed full success. Counting both command and objects together, uninterrupted successes rose from 756 to 782 on clean starts and from 752 to 778 on noisy starts.

The first Speckled object error moved from pass 30 to 58 clean and from 41 to 60 noisy. All ten clean failures were lost cursors on variants of layouts 12 and 15. With noise the ten failures spanned four layouts. The model still reconstructed every object correctly after one pass. With Uniform it regressed, keeping 765 clean and 755 noisy boards versus 785 and 780. Off stayed perfect.

On the first pass, Speckled edge error decreased from 0.679 to 0.667 gray levels clean and from 1.114 to 0.955 noisy. The edge score compares the signed brightness change across sharp edges against the target.

## Why ten passes lost

At 40k the Ten model already missed 372 of 792 boards on the **first** reconstruction in each condition. Only six more boards failed by pass 1,000. Compared with Twice at the endpoint, Ten gained 28 boards and lost 370 clean, and gained 21 and lost 360 noisy. All commands remained readable throughout. On clean Speckled inputs, 241 cursor tiles became blocks and all 132 overlaps of cursor and ring lost their cursor by the end. The clean first-pass edge error rose to 12.045 gray levels. Repeatedly producing a similar image can coexist with reconstructing the wrong board.

![Examples of preserving and losing objects during repeated reconstruction](images/accuracy.png)

The [checkpoint comparison](/home/user/data/research/visual-motor-agent/exp_00443/learning.csv) is an additional diagnostic on the same held clips. We re-evaluated the first ten ordinary reconstructions of each saved model. Ten kept both the board and command correct through all ten passes on 751 clean and 752 noisy Speckled clips at update 6k. At 12k, 20k and 30k, that count fell to zero, then partially recovered to 414 at 40k. At an equal number of training reconstructions, 6k ten-pass updates versus 30k two-pass updates, both two-pass methods scored 792/792 on both starts. This comparison matches encoder and decoder calls, with different counts of updates and distinct examples.

Training was unstable in this run. Ten's mean loss over the preceding 500 updates rose from 0.00404 at 6k to 0.0438 at 9k and 0.0696 at 24k, then fell to 0.00549 at 40k. The longer gradient chain and the repeated pressure to stabilize the image both change the training dynamics. These results do not isolate the cause or rule out a different rate or curriculum.

## What the model sees

All three models start from the same [vm222 shared vision checkpoint](../00222-duration/README.md). Training uses 40,000 AdamW updates of 48 four-frame clips each. We use the original vm442 positions, lighting and first noise draws. Each batch includes 24 lit commands and 24 dark strips. Boards have zero to ten obstacles. The noise scale is drawn uniformly from the integers 0 through 25 per clip, in 8-bit gray levels. The learning rate is 0.0003 through update 24,000 and 0.0001 afterwards.

| Model | Training input after each reconstruction | Losses per update |
|---|---|---:|
| [Twice](../00442-two-pass-vision/README.md) | Feed the rounded first reconstruction back once | 2 |
| Noisy | Add a fresh Gaussian draw with its own independently chosen scale to the rounded first reconstruction, then clip and round again | 2 |
| Ten | Feed the rounded reconstruction back nine times, with no additional noise | 10 |

Every pass reuses the same encoder and decoder. Each output has the same clean target. [Training](../dev/passdepth.py) computes a brightness-weighted pixel loss plus errors in horizontal and vertical differences. It backpropagates the average loss through the whole chain once per batch. The backward pass treats rounding as the identity within the allowed range. Ten processes five times as many reconstructions per update. All three models cost the same for a single reconstruction after training.

The four frames here show the same board and command. The 48 illuminated pixels are sampled independently per frame. Gaussian noise varies by pixel, with a single scale per clip for each draw. The [saved audit](/home/user/data/research/visual-motor-agent/exp_00443/Noisy/audit.npz) confirms the board stayed fixed in 240 sampled clips. Each of the 120 lit clips had four distinct patterns. The next experiment tests four actual movements.

![Four frames from one training example, with independent input corruptions and magnified command patches](images/clip.png)

## How we measured drift

Each model was frozen after 40k updates. Only the initial clip of a noisy test gets noise. The next 999 passes always receive the four decoded frames rounded to 8-bit levels, including for Noisy. There is no manual averaging or simulator correction.

We used 60 held cursor–target pairs and 12 overlaps, each with 0 through 10 nested obstacles. This gives 792 clips per condition. Speckled is the game's normal command, with 48 of 64 pixels bright in one square per frame. Uniform fills that square at level 181. Off leaves all five dim. Each was tested with clean inputs and at σ 25.

- A board is correct when the nearest sharp tile templates match every cell in all four frames. Ties fail. Correct objects allow small pixel changes.
- A lit command must have the unique brightest square averaged over all four frames and clear the activation threshold. A second square above threshold is allowed if the intended one wins outright. An unlit strip must stay below threshold.
- Final accuracy looks at pass 1,000 alone. Uninterrupted accuracy counts only clips that never failed, including on unsaved intermediate images.

The [plan](../tasks/00458-pass-depth.md) requires more final boards than Twice for both clean and noisy Speckled inputs. Full success also requires strictly more uninterrupted boards in each case and perfect, bright commands throughout. The separate 99% retention check asks if initially correct boards and readable commands remain correct at the end. If all 792 boards started correct, 785 must survive. It can give a misleading impression when many boards already failed on pass one. We also compare to [manual command averaging](../00441-flat-feedback/README.md), which kept 784 at each noise level.

This is a single matched training seed. The eleven obstacle counts share each base layout and command, so they are correlated. All boards were static. The test measures visual drift without a Transformer. It cannot tell us how well a predictor would move the cursor, click a target or imagine a changing board. The closed exam stayed sealed.

## Reproduction

From this experiment directory use a fresh folder with the vm222, vm441 and vm442 archives available. The exact training audit expects the original RTX 3090, PyTorch 2.14.1+cu130 and CUDA 13.0. The [training](../dev/passdepth.py), [scores](../dev/passdepth_scores.py), [checks](../dev/passdepth_verify.py), [visuals](../dev/passdepth_media.py) and [tests](../dev/tests/test_passdepth.py) are included in the tag.

```sh
export OUT=/tmp/vm443-copy
export BASELINE="$HOME/data/research/visual-motor-agent/exp_00442"
make test run
../dev/venv/bin/python ../dev/passdepth_frames.py --out "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$HOME/venvs/vm-gpu/bin/python" ../dev/passdepth_progress.py --out "$OUT" --baseline "$BASELINE"
"$HOME/venvs/vm-gpu/bin/python" ../dev/passdepth_replay.py --out "$OUT" --baseline "$BASELINE" \
  --vision "$HOME/data/research/visual-motor-agent/exp_00222"
```

The checks compare 24 direct and captured updates per model, including the rate change and optimizer moments. The archived training inputs and targets match vm442 at all five audit points. We verified both noise schedules, the second inputs on 240 sampled clips, all 40,000 loss averages per model, saved checkpoints, final optimizer states and paired counts. CPU checks repeat the first two training losses and 264 sampled one-step reconstructions for each model. The ten-step CPU comparison reports the later loss differences separately because rounding errors can accumulate.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00443/tag-verification.log) passed 166 tests, the visual audits and CPU checks. It regenerated the scores, pass-by-pass table, chart, still image, interactive viewer and video byte for byte. For each model the GPU replay matched every loss and weight through update 500, then every metric and saved image for 384 clips over 1,000 passes with the 40k checkpoint. The remaining training updates were checked from their recorded outputs.

## Next

The moving-board study vm444 will measure four successive moves per clip. Select the setup with the most clips that kept both board and command correct throughout, comparing its weaker Speckled condition first. Train from the same vm222 weights and evaluate both versions on identical moving sequences.
