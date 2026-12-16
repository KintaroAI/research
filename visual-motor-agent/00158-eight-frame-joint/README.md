# vm-00158 — Eight frames per grid with the GPUs swapped

**Complete · 2026-12-15.** Source `exp/vm-00158` · [Task 00172](../tasks/00172-eight-frame-joint.md) · [Makefile](Makefile)

**The weaker seed stayed weaker after we swapped GPUs, but most of the gap disappeared.**
For one frame per grid, the share of food discs located within two pixels at tick 8
rose from 16.3% to 44.9% on seed 1. Seed 2 moved from 55.4% to 56.6%. The gap
shrank from 39.0 to 11.6 percentage points. The original 16.3% was a poor guide
to how well that architecture could work on the same seed.

**Eight frames fit into a single predicted grid.** The model used 57% less peak
tensor memory than its one-frame counterpart. Accuracy at tick 8 rose by 7.8 points
on seed 1 and fell by 6.8 on seed 2. Neither model has a consistent lead. At tick
16, after the transformer read its own first prediction, the differences again went
in opposite directions.

| Frames per grid and cards | Tick 8, seed 1 | Seed 2 | Mean | Tick 16, seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 original | 16.3% | 55.4% | 35.8% | 3.2% | 16.9% | 10.1% |
| 1 swapped | 44.9% | 56.6% | 50.7% | 10.3% | 17.6% | 13.9% |
| 4 original | 59.4% | 56.7% | 58.1% | 19.6% | 15.9% | 17.8% |
| 8 swapped | 52.8% | 49.7% | 51.2% | 15.3% | 12.9% | 14.1% |

All models were trained jointly for 60,000 ticks per seed. These scores average
four exams and six checkpoints per seed. “Original” puts seed 1 on the 4090 and
seed 2 on the 3090. “Swapped” reverses those assignments.

The [four-frame model](../00156-video-prediction/README.md) still has the highest
mean at both horizons. We reused its earlier runs as a reference. Four and eight frames
were trained on different cards for each seed, so we cannot attribute the difference
to compression alone.

![Food and poison position accuracy for both training seeds over 16 forecast ticks](images/forecast.png)

The shading begins when the model uses its own prediction. The dotted line extends
the motion visible in the last two real frames. It located 60.8% of food at tick 8
and 25.9% at tick 16, above all four model means.

## One eight-frame run stopped distinguishing scenes, then recovered

An early training log prompted an extra check of the frozen eight-frame models.
On seed 2 the model returned **one identical eight-frame forecast for all 256
starts** at 5k, 10k, 15k and 20k, after rounding to grey levels. At 25k it
returned 256 distinct clips, and it continued to do so at every later checkpoint.
Seed 1 had 256 distinct forecasts from 5k onward. Training continued unchanged.

![Three different worlds and their tick-8 predictions from seed 2 at four checkpoints](images/activity.png)

These are the first three working worlds at tick 200. Each row compares the last
observation with forecasts at four stages of training and the true frame eight
ticks later. The 20k column shows a faint pattern shared by all three examples.

The [diagnostic](../dev/clip_activity.py) measures how much a fixed grid value
or output pixel varies across starts. We take the square root of the average
variance across positions. The input clips themselves had a spread of 27.9 grey
levels. The table shows the last observed grid and the first forecast block on
seed 2. We measured the spreads before rounding and counted distinct clips after
rounding. All measurements in this diagnostic used CPU inference.

| Checkpoint | Code values at −1 or +1 | Code spread | Forecast spread in grey levels | Distinct clips |
| --- | ---: | ---: | ---: | ---: |
| 5k | 93.9% | 1.04e-06 | 9.33e-06 | 1 |
| 20k | 94.4% | 7.44e-07 | 2.28e-06 | 1 |
| 25k | 1.0% | 0.41 | 16.3 | 256 |
| 35k | 0.0% | 0.346 | 22.9 | 256 |
| 60k | 0.0% | 0.361 | 24.7 | 256 |

At 20k, 94.4% of the values in the encoder's last grid were exactly at the limits
of its `tanh` output. By 25k this fell to 1.0%. The encoder was already losing
scene information before the transformer received it. The measurements leave open
what caused that state and what allowed learning to resume.

Distinct forecasts take time to become accurate. At 35k this run located 29.3% of
food at tick 8. At 60k it located 61.7%, close to the one-frame repeat's 62.3%.
Its average deficit to that model was 6.8 points across the six planned checkpoints
and 1.8 points across the last three. We kept the six-checkpoint comparison.

## Design

We kept the [training code](../dev/latent_wm.py) from [vm-00157](../00157-one-frame-joint/README.md).
All models watch the same 64 × 64 world with two food discs and two poison discs.
Every 500 training ticks one disc comes up for replacement. Each update uses the
newest window of 32 frames and seven replay windows. Training lasts 60,000 ticks.
Each model uses one transformer and learns jointly from reconstruction and forecast
errors. Predicting future pixels trains the encoder of the past, the transformer and
the decoder. Matching future codes trains the transformer alone.

| Frames per grid | Grids in → out | Tokens per pass | Parameters | Original cards | Swapped cards |
|---|---:|---:|---:|---|---|
| 1 | 24 → 8 | 512 | 4,114,881 | Frame, vm-00157 | Swap, new |
| 4 | 6 → 2 | 128 | 4,113,348 | Joint, vm-00156 | — |
| 8 | 3 → 1 | 64 | 4,116,680 | — | Eight, new |

The encoder stacks successive frames as channels. Each grid has 4 × 4 cells with
64 values each. In Eight the transformer reads three observed grids and 16 blank
tokens. It predicts a change to the last grid. The decoder turns that one new grid
into eight ordered frames. The next pass reads two observed grids and the first
predicted grid, giving ticks 9–16 without seeing new images. We used deterministic
decoding with no injected noise or refinement.

The original assignment put seed 1 on the RTX 4090 and seed 2 on the RTX 3090.
We swapped them for both new models. The one-frame repeats started from the same
weights as their respective originals. Both new models ran together on their seed's
GPU. Each original one-frame run had its GPU to itself apart from scoring. The
original four-frame runs shared their GPUs with a second training process.

### How we read the results

We checked the working exam (1001) and spares 3001–3003 against their recorded
frame hashes. Each has 16 worlds and 256 starts. The model receives 64 real frames,
uses the last 24 and predicts 16 unseen frames. We left the final exam closed.

For each seed and exam, we averaged six checkpoints from 35k through 60k. The
primary score is the fraction of food discs found within two pixels at tick 8.
We repeated both tests at tick 16, using the same forecasts and unrounded scores.

1. For the one-frame model, compare seed 2 minus seed 1 on each GPU assignment.
   A gap of at least three percentage points on at least three exams under each
   assignment counts as recurring if the sign stays the same. An opposite sign
   would indicate a reversal. All other outcomes are unresolved.
2. Compare eight frames minus one on the swapped cards. A lead requires at least
   three points on **both** seeds on the same three or more exams. A deficit uses
   the reverse rule. We also show eight versus four across different assignments.

There are two training seeds. The exams and checkpoints reuse the same weights or
training histories. The one-frame repeats also change GPU sharing. A repeat can
vary even on the same hardware. These results are exploratory.

## What changed when the GPUs were swapped?

The entries below are percentage points, seed 2 minus seed 1 for one frame per
grid. Seed 2 led on every exam under both assignments. The difference **recurs**
at both horizons. This rules out a simple account in which the same GPU always
gets the weak result. The repeat also shows substantial variability on seed 1.
We cannot split that variability into effects of the GPU and the training run.
Each seed controls both the starting weights and the training world.

| One frame | Tick | Work | 3001 | 3002 | 3003 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 original | 8 | +38.90 | +38.18 | +39.42 | +39.65 | +39.04 |
| 1 swapped | 8 | +11.49 | +10.97 | +12.34 | +11.72 | +11.63 |
| 1 original | 16 | +14.75 | +12.34 | +12.83 | +14.84 | +13.69 |
| 1 swapped | 16 | +7.42 | +5.79 | +7.85 | +8.20 | +7.32 |

## How much did grouping eight frames help?

Differences are in percentage points, seed 1 / seed 2. The first comparison at
each horizon holds the card fixed within each seed. The other two describe changes
across assignments.

| Comparison | Tick | Work | 3001 | 3002 | 3003 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 minus 1, swapped | 8 | +7.32 / -6.05 | +8.20 / -6.05 | +7.29 / -8.79 | +8.46 / -6.38 | +7.82 / -6.82 |
| 1 swapped minus original | 8 | +29.69 / +2.28 | +27.31 / +0.10 | +28.68 / +1.60 | +28.74 / +0.81 | +28.61 / +1.20 |
| 8 swapped minus 4 original | 8 | -6.80 / -6.05 | -5.34 / -6.15 | -9.15 / -8.07 | -5.27 / -7.62 | -6.64 / -6.97 |
| 8 minus 1, swapped | 16 | +5.50 / -4.72 | +3.48 / -5.60 | +5.99 / -3.87 | +5.24 / -4.43 | +5.05 / -4.65 |
| 1 swapped minus original | 16 | +8.43 / +1.11 | +7.88 / +1.33 | +5.60 / +0.62 | +6.22 / -0.42 | +7.03 / +0.66 |
| 8 swapped minus 4 original | 16 | -4.39 / -1.11 | -3.48 / -4.79 | -4.43 / -3.26 | -5.01 / -2.83 | -4.33 / -2.99 |

The advantage changed sign between seeds on every exam at both horizons.
The result for eight versus one is **unresolved**. Both decisions, the recurring
one-frame gap and the unresolved comparison, held up when we used the stricter
centre rule or left out any single checkpoint.

### By checkpoint

![Food position accuracy across the six scored checkpoints](images/checkpoints.png)

Entries show percentages within two pixels averaged across the four exams,
seed 1 / seed 2.

| Frames and cards | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 original | 8 | 11.9 / 47.2 | 13.1 / 52.6 | 16.5 / 52.5 | 17.0 / 57.4 | 16.5 / 60.4 | 23.0 / 62.2 |
| 1 swapped | 8 | 35.0 / 49.2 | 40.8 / 54.6 | 44.7 / 55.5 | 47.8 / 56.0 | 49.3 / 61.8 | 52.1 / 62.3 |
| 4 original | 8 | 54.8 / 41.5 | 57.3 / 51.4 | 58.8 / 57.0 | 61.6 / 60.3 | 60.8 / 64.7 | 62.9 / 65.4 |
| 8 swapped | 8 | 44.3 / 29.3 | 49.3 / 41.5 | 53.3 / 53.0 | 55.6 / 53.5 | 56.8 / 59.3 | 57.1 / 61.7 |
| 1 original | 16 | 2.8 / 13.2 | 2.5 / 14.3 | 3.0 / 14.7 | 3.3 / 18.0 | 3.2 / 20.7 | 4.5 / 20.6 |
| 1 swapped | 16 | 6.5 / 12.7 | 9.0 / 17.6 | 10.6 / 16.3 | 11.2 / 16.5 | 11.1 / 21.0 | 13.2 / 21.3 |
| 4 original | 16 | 15.5 / 2.6 | 16.9 / 11.9 | 18.6 / 15.7 | 21.3 / 18.0 | 22.3 / 22.5 | 23.2 / 24.8 |
| 8 swapped | 16 | 11.2 / 1.3 | 12.8 / 7.7 | 14.6 / 14.8 | 17.1 / 13.9 | 18.2 / 19.7 | 18.0 / 20.1 |

## What the models got right

![The same early turn seen by the two new models on both seeds](images/turn.png)

The raw forecasts show the same early turn as in vm-00157. The lower food disc
wraps across the frame boundary. The **32-second video** at
`exp_00158/videos/clip_forecast.mp4` shows both seeds and all four configurations
at 60k. The examples come from the real trajectories on exam 3001. Two examples
have straight food paths through tick 8 and two have an early turn. In the movie
the true positions are outlined in green for food and red for poison. These
examples use CPU inference. The scored forecasts used the training GPUs.

### Straight paths and turns

The next table covers the new models. “Straight” means every step up to the forecast
tick matches the step into the last observed frame. “Turn” includes pushes and
deflections. “Centre” averages nearly tied position matches. “Area” is the median
ratio of painted to true area for detected food discs, averaged over exams and
checkpoints. Missing discs count as misses in every position score.

| Frames | Seed | Tick | Straight | Turn | Centre | Area | Food missing | Poison within 2 px | Poison missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 8 | 65.6% | 22.3% | 44.8% | 0.975 | 1.7% | 63.4% | 1.6% |
| 1 | 2 | 8 | 78.1% | 32.9% | 56.6% | 0.996 | 0.7% | 73.2% | 0.9% |
| 8 | 1 | 8 | 73.9% | 29.4% | 52.6% | 0.986 | 1.7% | 69.4% | 1.2% |
| 8 | 2 | 8 | 67.8% | 29.9% | 49.5% | 0.960 | 2.6% | 62.6% | 2.5% |
| 1 | 1 | 16 | 22.1% | 6.0% | 10.1% | 0.948 | 18.5% | 24.5% | 10.9% |
| 1 | 2 | 16 | 37.0% | 10.5% | 17.3% | 0.975 | 9.6% | 33.1% | 6.1% |
| 8 | 1 | 16 | 33.0% | 8.9% | 14.9% | 0.968 | 14.3% | 32.5% | 6.5% |
| 8 | 2 | 16 | 26.0% | 8.2% | 12.6% | 0.898 | 23.9% | 24.0% | 15.3% |

At tick 8 the two runs with eight frames both located about 30% of food after
turns. On straight paths they located 74% and 68%. The decline at tick 16 includes
a rise in missing discs, especially on seed 2 with eight frames.

For a closer look we measured the 294 straight food paths through tick 8 on the
working exam. The discs travel 12 pixels. Among those found, forward progress is
the fraction of this distance travelled along the true direction. Negative offsets
mean the prediction lagged. Sideways errors are absolute.

| Frames | Seed | Found | Forward progress | Along path | Sideways error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 99.6% | 92.3% | -0.92 px | 1.41 px |
| 1 | 2 | 99.9% | 94.6% | -0.64 px | 1.14 px |
| 8 | 1 | 99.4% | 93.9% | -0.73 px | 1.25 px |
| 8 | 2 | 99.0% | 92.4% | -0.92 px | 1.26 px |

The earlier one-frame run on seed 1 lagged by 2.36 pixels with a sideways error
of 3.03 pixels. On the swapped card these errors fell to 0.92 and 1.41 pixels.

### Disc size

Food accuracy in percent, seed 1 / seed 2. Small discs have radius below 9.5
pixels. Each size group is averaged within an exam first. The opposite effects
of eight versus one on the two seeds appear in both groups.

| Frames and cards | Tick 8, small | Large | Tick 16, small | Large |
| --- | ---: | ---: | ---: | ---: |
| 1 original | 16.7 / 54.8 | 16.1 / 56.2 | 3.2 / 16.5 | 3.3 / 17.4 |
| 1 swapped | 45.1 / 56.5 | 44.7 / 56.7 | 10.4 / 17.6 | 10.1 / 17.5 |
| 4 original | 59.5 / 55.8 | 59.3 / 58.1 | 20.2 / 15.6 | 19.1 / 16.4 |
| 8 swapped | 53.3 / 49.1 | 51.8 / 50.6 | 15.4 / 12.6 | 15.2 / 13.5 |

### First frame, direction and reconstruction

First-frame skill is one minus squared pixel error relative to copying the last
real frame, averaged over the four exams. The other checks use the working exam.
Direction compares two histories ending with the same picture and opposite motion.
A model using only that last picture scores 50%. The reconstruction columns give
the fraction located within two pixels by the centre rule, averaging four observed
offsets for the one-frame model and eight for the eight-frame model.

The error ratios divide forecast squared pixel error by the model's own starting
control. For one frame the control holds the last reconstructed frame still.
For eight frames it replays the last reconstructed clip. Values below one improve
on that control. The controls differ at tick 1 and end on each model's last
reconstructed frame at ticks 8 and 16.

| Frames | Seed | Skill at 1 | Food direction | Poison direction | Ratio at 1 | At 8 | At 16 | Food recon. | Poison recon. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.601 | 100.0% | 99.4% | 0.480 | 0.284 | 0.432 | 100.0% | 100.0% |
| 1 | 2 | 0.602 | 100.0% | 99.3% | 0.469 | 0.239 | 0.379 | 100.0% | 100.0% |
| 8 | 1 | 0.466 | 100.0% | 99.4% | 0.130 | 0.286 | 0.429 | 100.0% | 100.0% |
| 8 | 2 | 0.409 | 99.9% | 95.0% | 0.148 | 0.291 | 0.429 | 99.7% | 99.6% |

The one-frame model had higher first-frame skill on both seeds. All four runs
usually selected the correct direction on the matched trajectories. The direction
check only asks which way the disc moves. It gives little information about where
the disc will be after a turn.

## Cost and verification

| Frames | Seed | Card | Minutes | Ticks/s | Peak tensor memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | RTX 3090 | 46.7 | 21.4 | 985 MiB |
| 1 | 2 | RTX 4090 | 28.0 | 35.7 | 1,006 MiB |
| 8 | 1 | RTX 3090 | 32.1 | 31.2 | 421 MiB |
| 8 | 2 | RTX 4090 | 28.0 | 35.7 | 429 MiB |

Peak allocated tensor memory includes the 60,000-frame replay buffer. Timing ends
before the final save. The two runs on each card shared it until the faster one
finished. On the 3090 the one-frame run continued for about 15 minutes after the
eight-frame run finished. A scoring worker also ran on each card as checkpoints
became available. The rates describe these runs and cannot establish a speedup
for a single model on an idle card.

- The logged copy and mean-frame errors matched the earlier input checks at every
  1,000-tick interval. The saved 60k weights matched the final weights in all four runs.
- The 111 targeted CPU tests passed. Seven deliberate changes to temporary copies
  triggered their intended tests, including future leakage, reversed channel order
  and a second block that ignored the first prediction.
- The project reader and the original vm-00154 table code recounted 192 combinations
  of model, seed, checkpoint and exam. These were computational checks. Independent
  human review is pending.
- At 60k the predicted grids for the first eight ticks matched exactly between eight-
  and sixteen-tick forecasts on the working exam. Decoded pixels differed by at
  most one grey level on 1 to 50 of 8,388,608 pixels per run. Repeating the full
  forecast reproduced all position, detection and area readings.

## Next

I would keep four frames per grid as the working setting. Eight frames are
attractive when memory is the constraint. To test whether the four-frame lead
survives the change of hardware, the most informative next comparison would run
four frames on the swapped assignment under the same sharing conditions.
[vm-00159](../00159-long-clips/README.md) subsequently paired Four and Eight
on the same card per seed for 240k ticks.

## Reproduction

From this directory, use `make test` for the CPU checks. Set `OUT` to a fresh absolute
directory for a new training run. The [Makefile](Makefile) defaults to the existing
archive under `~/data/research/visual-motor-agent/exp_00158/`. The paths `BW`, `CLIPS`
and `FRAMES` point to the archived results of vm-00154, vm-00156 and vm-00157.

1. `make -j4 train` launches two runs per GPU. `make status` reads the logs.
2. `make -j2 score` runs the [scorer](../dev/clip_eval.py). Use `FOLLOW=1` while training.
3. `make tables` collects the [measurements](../dev/clip_tables.py) in `tables.md` and
   `summary.npz`. `make check` [recounts](../dev/clip_check.py) the raw readings.
4. `make -j2 motion` runs the [straight-path check](../dev/clip_motion.py) on the new
   models. `make activity` checks [variation across scenes](../dev/clip_activity.py)
   in the eight-frame models on CPU.
5. `make media` [renders the figures and movie](../dev/clip_media.py) under `OUT`.
   Set `IMAGES` to an absolute directory to redirect the PNGs.
