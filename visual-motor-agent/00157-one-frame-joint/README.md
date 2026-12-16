# vm-00157 — Does temporal compression help when the model learns end to end?

**Complete · 2026-12-15.** Source `exp/vm-00157` · [Task 00171](../tasks/00171-one-frame-joint.md) · [Makefile](Makefile)

We trained the one-frame version jointly for 60,000 ticks on seeds 1 and 2 and compared it with the one-frame BW reference from [vm-00154](../00154-frames-at-once/README.md)
and both four-frame models from [vm-00156](../00156-video-prediction/README.md).
The primary comparison holds the training rule fixed and changes the number of frames
per grid. Outputs go to `~/data/research/visual-motor-agent/exp_00157/`.

## What the control tells us

**Four frames per grid worked well on both seeds. The one-frame joint model matched
it closely on only one.** At eight ticks, compressing time improved the position score by
43.1 percentage points on seed 1 and 1.4 points on seed 2. On the second seed every
exam fell short of the planned three-point margin. The effect of temporal compression
under joint training is **unresolved**.

The mean hides the main result. The one-frame joint model located just 16.3% of food
discs on seed 1 and 55.4% on seed 2. Its four-frame counterpart located 59.4% and 56.7%.
For now I would keep Clip joint as the working video model. The second seed shows that
a separate grid for each frame can also learn a strong forecast.

| Model | Tick 8, seed 1 | Seed 2 | Mean | Tick 16, seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| BW | 47.3% | 48.6% | 47.9% | 11.3% | 11.3% | 11.3% |
| Frame joint | 16.3% | 55.4% | 35.8% | 3.2% | 16.9% | 10.1% |
| Clip | 38.5% | 50.6% | 44.6% | 9.0% | 14.4% | 11.7% |
| Clip joint | 59.4% | 56.7% | 58.1% | 19.6% | 15.9% | 17.8% |

Scores are the share of food discs located within two pixels, averaged over four exams
and six checkpoints per seed. BW and Clip use separate training.

![Paired changes in position accuracy by seed and exam at ticks 8 and 16](images/differences.png)

Each point is one exam for a training seed. A positive change favours the first option
in the row. A comparison clears the margin only if both seeds do so on the same three
or more exams. Only joint versus separate training with four frames per grid cleared
the margin at tick 8, reproducing [vm-00156](../00156-video-prediction/README.md).

## Design

All four models watch two food and two poison discs move across a 64 × 64 world. One
disc comes up for replacement every 500 training ticks. Each update sees the most recent
32 frames and seven replay windows. Each model encodes 24 observed frames, predicts the
next eight in one transformer pass and decodes them. For ticks 9–16 the transformer reads
its own predicted grids alongside the most recent 16 observed frames.

| Frames per grid | Separate training | Joint training | Transformer tokens | Parameters |
|---|---|---|---:|---:|
| One | BW | Frame joint | 512 | 4,114,881 |
| Four | Clip | Clip joint | 128 | 4,113,348 |

Reconstruction trains the encoder and decoder. Predicting the codes of future frames
trains the transformer. Predicting future pixels trains the transformer in all models
and also the decoder and the encoder of the observed past in both joint models.
Frame joint uses the original BW architecture with `--clip 1 --joint 1`. For each
seed its initial weights match BW exactly.

### How to read the comparison

The primary score is the fraction of food discs found within two pixels of their true
position at tick 8. Each exam has 16 worlds and 256 starts. The model receives 64
real frames and uses the latest 24. All scores come from the same 16-frame forecasts.
The working exam and spares 3001–3003 use the original recordings, verified by hash.
The final exam stays closed.

We average the six checkpoints from 35k to 60k separately for each training seed and
exam. A lead requires a gain of at least three percentage points on both seeds on at
least three of the four exams. Reverse the rule for a deficit. All other comparisons
remain unresolved. The first test compares Clip joint with Frame joint. The second
compares Frame joint with BW. We repeat both at tick 16. The four exams reuse the
same trained models. Two training seeds make the results exploratory.

## Which change helped?

The table shows differences in percentage points, with seed 1 first and seed 2 second.
The preselected contrasts compare Clip joint with Frame joint, then Frame joint with BW.

| Comparison | Tick | Work | 3001 | 3002 | 3003 | Decision |
|---|---:|---:|---:|---:|---:|---:|
| Clip joint minus Frame joint | 8 | +43.82 / +2.28 | +40.85 / +0.20 | +45.12 / +0.88 | +42.48 / +2.05 | Unresolved |
| Frame joint minus BW | 8 | -33.37 / +5.11 | -30.21 / +7.16 | -29.65 / +8.56 | -30.53 / +6.09 | Unresolved |
| Clip minus BW | 8 | -10.12 / +1.43 | -9.90 / +2.47 | -7.23 / +2.96 | -7.81 / +1.07 | Unresolved |
| Clip joint minus Clip | 8 | +20.57 / +5.96 | +20.54 / +4.88 | +22.69 / +6.48 | +19.76 / +7.06 | Ahead |
| Clip joint minus Frame joint | 16 | +18.33 / -2.51 | +14.84 / +0.52 | +16.02 / +0.00 | +16.47 / -2.02 | Unresolved |
| Frame joint minus BW | 16 | -9.96 / +5.50 | -6.61 / +6.02 | -7.98 / +5.66 | -7.58 / +5.44 | Unresolved |
| Clip minus BW | 16 | -3.26 / +2.44 | -1.11 / +4.72 | -2.51 / +4.20 | -2.15 / +1.11 | Unresolved |
| Clip joint minus Clip | 16 | +11.62 / +0.55 | +9.34 / +1.82 | +10.55 / +1.46 | +11.04 / +2.31 | Unresolved |

At one frame per grid the change to joint training cost 30.9 points on seed 1 and added
6.7 on seed 2 at tick 8. At four frames per grid it added 20.9 and 6.1 points. Subtracting
the first gain from the second gives **+51.8 and −0.6 points**. The corresponding
differences at tick 16 are +18.7 and −4.1 points. The two seeds give very different
answers to how the training rule and compression interact.

The two new comparisons stay unresolved under the stricter centre rule and after dropping
any one checkpoint, at both horizons. The last checkpoint by itself would favour Clip
joint over Frame joint at tick 16. The six-checkpoint rule gives a more cautious answer.

### Checkpoints

Each entry is the percentage within two pixels across the four exams, seed 1 / seed 2.

| Model | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|---:|
| BW | 8 | 42.1 / 42.2 | 45.4 / 48.0 | 45.8 / 47.7 | 47.8 / 48.9 | 51.7 / 51.5 | 50.9 / 53.5 |
| Frame joint | 8 | 11.9 / 47.2 | 13.1 / 52.6 | 16.5 / 52.5 | 17.0 / 57.4 | 16.5 / 60.4 | 23.0 / 62.2 |
| Clip | 8 | 33.0 / 39.6 | 31.6 / 47.1 | 38.7 / 49.9 | 41.7 / 52.0 | 42.6 / 56.5 | 43.5 / 58.7 |
| Clip joint | 8 | 54.8 / 41.5 | 57.3 / 51.4 | 58.8 / 57.0 | 61.6 / 60.3 | 60.8 / 64.7 | 62.9 / 65.4 |
| BW | 16 | 7.8 / 8.0 | 9.9 / 10.9 | 10.3 / 9.9 | 11.1 / 11.6 | 14.7 / 13.1 | 13.7 / 14.0 |
| Frame joint | 16 | 2.8 / 13.2 | 2.5 / 14.3 | 3.0 / 14.7 | 3.3 / 18.0 | 3.2 / 20.7 | 4.5 / 20.6 |
| Clip | 16 | 7.0 / 9.5 | 6.3 / 12.7 | 9.3 / 13.2 | 11.0 / 15.3 | 9.8 / 17.0 | 10.5 / 18.5 |
| Clip joint | 16 | 15.5 / 2.6 | 16.9 / 11.9 | 18.6 / 15.7 | 21.3 / 18.0 | 22.3 / 22.5 | 23.2 / 24.8 |

At tick 8, Frame joint on seed 1 trailed BW in all 24 exam and checkpoint combinations.
On seed 2 it scored higher in 23 of 24. At the final checkpoint seed 1 was improving,
but still held only 23.0% against seed 2’s 62.2%. The split persisted on either side
of a 9.5-pixel food radius. On smaller discs the one-frame joint scores were 16.7% and
54.8%, on larger discs 16.1% and 56.2%, averaging within each exam first.

![Position accuracy over all sixteen ticks for food and poison](images/forecast.png)

The solid green curve shows Clip joint. The dashed purple curve averages two very different
Frame joint runs. Shading starts at the first tick predicted from the model’s own block.
The dotted line extends the motion visible in the last two frames. It located 60.8% of
food at tick 8 and 25.9% at tick 16, above all four model means.

## What happened on the weaker run?

Frame joint on seed 1 could reconstruct the observed world and tell which way a disc
was moving. Its position estimates deteriorated quickly. It located 97.1% of food at
tick 1, 51.4% at tick 4 and 16.3% at tick 8. On seed 2 the sequence was 99.4%, 87.0%
and 55.4%. Most misses on seed 1 were discs the reader still found, displaced by more
than two pixels.

![The same early turn seen by the four models, seed 1 at 60k](images/turn.png)

At +8 the lower disc wraps across the frame boundary. The one-frame joint forecast is
visibly blurred. Both seeds appear in the **32-second video** under
`exp_00157/videos/clip_forecast.mp4`. The still and movie use the same examples from
exam 3001 as vm-00156, selected from the real trajectories. They show CPU forecasts.
The movie outlines the true positions in green for food and red for poison.

### Straight paths and turns

For a straight path, every step through the forecast tick must match the last observed
step. A turn includes any deflection or push. The centre rule averages nearly tied
position matches. Area is the median painted area relative to true area among detected
food discs, averaged over checkpoints and exams. Missing discs count as misses.

| Model and seed | Tick | Straight | Turn | Food by centre | Area | Food missing | Poison within 2 px | Poison missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frame joint 1 | 8 | 22.8% | 9.2% | 15.8% | 0.969 | 10.3% | 28.8% | 6.3% |
| Frame joint 2 | 8 | 76.0% | 32.7% | 55.3% | 1.000 | 0.7% | 73.8% | 0.8% |
| Clip joint 1 | 8 | 80.9% | 35.7% | 59.2% | 1.007 | 0.7% | 72.4% | 1.0% |
| Clip joint 2 | 8 | 77.7% | 33.8% | 56.6% | 0.985 | 1.6% | 62.6% | 2.2% |
| Frame joint 1 | 16 | 5.8% | 2.3% | 3.2% | 0.950 | 37.0% | 5.4% | 38.4% |
| Frame joint 2 | 16 | 35.0% | 10.4% | 16.8% | 0.973 | 9.5% | 34.3% | 5.3% |
| Clip joint 1 | 16 | 41.0% | 11.9% | 19.6% | 0.985 | 8.7% | 34.9% | 7.2% |
| Clip joint 2 | 16 | 33.5% | 9.6% | 15.6% | 0.922 | 23.4% | 23.1% | 17.9% |

### How far did the discs travel?

After seeing the seed difference, we used the [course reader](../dev/wm_measures.py)
on the same six checkpoints. The working exam contains 294 food observations that
continue straight for eight ticks. The true path length is 12 pixels. Among the discs
found, we measured progress along the true direction, mean lag and mean absolute
sideways error. These are exploratory diagnostics.

| Model and seed | Found | Forward progress | Lag | Sideways error |
|---|---:|---:|---:|---:|
| Frame joint 1 | 91.8% | 80.3% | 2.36 px | 3.03 px |
| Frame joint 2 | 99.8% | 93.8% | 0.74 px | 1.23 px |
| Clip joint 1 | 99.9% | 95.2% | 0.57 px | 1.06 px |
| Clip joint 2 | 99.3% | 94.2% | 0.70 px | 1.11 px |

The weaker run both lagged and moved off course. This happened even on a path
with no collision. The measurements describe the error. They cannot tell us why the
two training runs diverged.

### Reconstruction and direction checks

On the working exam, both Frame joint runs placed every reconstructed food and poison
disc within two pixels by the centre rule at all four observed offsets. On 256 pairs of
opposite food trajectories ending in the same picture, both chose the correct next
image 100% of the time. A prediction based only on the last image scores 50%. The
matched trajectories have clear paths, so this test checks the sign of motion.

The first-frame skill is one minus squared pixel error relative to copying the last
frame, averaged over all four exams. The other columns use the working exam.
The error ratio divides forecast error by the error of holding the last reconstruction
still. Frame joint starts from this control. A ratio below one improves on it.

| Model and seed | First-frame skill | Food direction | Poison direction | Error ratio at 8 | At 16 |
|---|---:|---:|---:|---:|---:|
| Frame joint 1 | 0.517 | 100.0% | 94.5% | 0.462 | 0.558 |
| Frame joint 2 | 0.602 | 100.0% | 99.6% | 0.242 | 0.379 |
| Clip joint 1 | 0.517 | 100.0% | 99.5% | 0.247 | 0.383 |
| Clip joint 2 | 0.481 | 100.0% | 98.7% | 0.261 | 0.400 |

## Cost and checks

Frame joint processed 39.0 ticks/s on the 4090 and 25.9 ticks/s on the 3090. The two
runs took 25.6 and 38.6 minutes respectively, excluding the final save. Peak allocated
tensor memory was 1,006 and 985 MiB, including replay. Clip joint had used 504 and
502 MiB while processing 38.5 and 38.9 ticks/s. The earlier runs shared each GPU with
Clip. Each new run had a GPU to itself apart from checkpoint scoring. Those rates
describe the runs as executed. They cannot establish a controlled speed ratio.

The 101 targeted CPU tests passed. Input checks against the three other configurations
agreed throughout training. Each final set of weights matched the saved 60k checkpoint.
The project reader and the original vm-00154 table code recounted the 192 combinations of
model, seed, checkpoint and exam. These were computational checks. Independent human
review is pending.

On the working exam the first eight predicted grids matched exactly for forecasts of
eight and sixteen ticks on both new models. A repeated 16-tick GPU decode changed six
pixels on seed 1 and fourteen on seed 2 out of 16,777,216 each, by one grey level.
Regenerating the forecasts reproduced all recorded position, detection and area measurements.

## Next

Keep Clip joint as the working configuration. The most informative follow-up would
repeat the two joint configurations on the same seeds with the GPU assignments
exchanged. This would check whether the extreme split recurs, since training seed,
world and GPU were paired here. Further independent seeds would help estimate how
often a run like seed 1 occurs. The [follow-up](../00158-eight-frame-joint/README.md) repeated
the one-frame runs on the other GPUs and trained eight frames per grid on those cards.
The one-frame gap shrank from 39.0 to 11.6 points at tick 8.

## Reproduction

From this folder, use `make test` for CPU tests, `make -j2 train` on two idle GPUs and
`make status` to inspect the logs. Set `OUT` to a fresh absolute directory to repeat
training. The Makefile also accepts `BW` and `CLIPS` as the paths to the vm-00154 and
vm-00156 results. The CUDA environment is `~/venvs/vm-gpu/bin/python`. CPU jobs use
`../dev/venv/bin/python`.

1. `make -j2 score` reads the two new runs. Add `FOLLOW=1` to wait for completed
   checkpoints while training is in progress.
2. `make tables` combines their per-disc readings with those of the three references
   and writes `tables.md` and `summary.npz` under `OUT`.
3. `make check` recounts the comparisons with the project reader.
4. `make media` produces the figures and MP4 under `OUT`.
5. `make -j2 motion` reruns the [straight-path diagnostic](../dev/clip_motion.py) on the saved weights.

[Training](../dev/latent_wm.py) · [Scoring](../dev/clip_eval.py) ·
[Tables](../dev/clip_tables.py) · [Recount](../dev/clip_check.py) ·
[Figures and movie](../dev/clip_media.py)
