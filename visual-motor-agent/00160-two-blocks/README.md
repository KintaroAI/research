# vm-00160 — Training on two predicted blocks

**Complete · 2026-12-15.** Source `exp/vm-00160` · [Task 00174](../tasks/00174-two-blocks.md) · [Makefile](Makefile) · [Model](../dev/latent_wm.py)

**Feeding the transformer its own predictions reduced pixel RMSE in frames
9–16 by 6.2% compared with training on the real first block.** The reduction
held for every combination of training seed, exam and checkpoint in the
planned comparison. **Disc positions were a different story.** At frame 16,
the change in food position accuracy was +3.7 percentage points on seed 1
and −3.1 on seed 2. The comparison remains unresolved.

**I would keep the previous one-block Four model.** It had the highest mean
food position accuracy at both horizons and slightly lower second-block pixel
error than the new models at 60k. That comparison uses historical runs.
We have two seeds and one run per seed, so this is a working choice.

## At 60,000 training ticks

All three models compress four frames per grid. **Feed** trains the second
prediction on the first prediction. **Teacher** trains it on the real first
block. The previous **Four** model trains on the first block only. At test
time all three get 24 observations and predict 16 frames unaided.

Each score is the share of food discs located within two pixels at the given
forecast tick. Each seed's score averages four exams. This first table uses
only the final checkpoint.

| At 60k | Tick 8, seed 1 | Seed 2 | Mean | Tick 16, seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Feed | 50.8% | 64.5% | 57.6% | 14.1% | 26.0% | 20.0% |
| Teacher | 49.0% | 69.0% | 59.0% | 10.7% | 29.5% | 20.1% |
| Four | 65.4% | 65.1% | 65.3% | 25.2% | 22.6% | 23.9% |

![Food positions at eight and sixteen ticks, from 5k through 60k training ticks](images/checkpoints.png)

The earlier Four runs led on seed 1. On seed 2, Teacher reached the highest
endpoint at both horizons. Extrapolating the centroids of the known disc
masks from the last two observed frames in a straight line scored 60.8%
at tick 8 and 25.9% at tick 16.

## Did the pictures improve?

The [planned comparison](#what-counts-as-an-improvement) averages the
six checkpoints at 35k, 40k, 45k, 50k, 55k and 60k. Here are the food
position scores.

| 35k–60k | Tick 8, seed 1 | Seed 2 | Mean | Tick 16, seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Feed | 46.6% | 57.5% | 52.1% | 12.0% | 19.1% | 15.5% |
| Teacher | 43.2% | 63.1% | 53.1% | 8.2% | 22.3% | 15.2% |

We also measured root mean squared pixel error (RMSE) in grey levels from
0 to 255. Lower is better. This measures the whole picture, including
poison discs, background and edges. We first measured it on the working
exam. As a follow-up, we repeated the forecasts on all four exams and
pooled the squared errors across pixels, starts, frames and saves before
taking the square root.

| Forecast frames | Feed, seed 1 | Teacher, seed 1 | Feed, seed 2 | Teacher, seed 2 | Feed, pooled | Teacher, pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–8 | 15.04 | 15.51 | 14.10 | 13.81 | 14.58 | 14.69 |
| 9–16 | 23.14 | 25.25 | 20.44 | 21.12 | 21.83 | 23.28 |

For the second block, Feed had lower pixel error in **48 of 48** paired
comparisons (two seeds × four exams × six checkpoints). Those comparisons
share models and scenes. For the first block, Feed had lower error on
seed 1 and higher error on seed 2 throughout. At 60k, pooled second-block
RMSE was 20.89 for Feed, 22.27 for Teacher and 20.54 for Four.

Seed 2 illustrates why the two measures matter. Feed reduced the overall
second-block pixel error there while placing fewer food discs correctly
at tick 16. The pixel metric rewards covering the right parts of an image
even when the disc's centre misses the two-pixel tolerance.

![Position accuracy across both forecast blocks for food and poison](images/forecast.png)

### Which discs stayed in the right place?

“Both / at 8” counts the food positions that were correct at both ticks 8 and
16 among the positions correct at tick 8. It pools the same discs and starts
across the four exams and six checkpoints, regardless of what happens in
between. The first two percentages average position accuracy over all eight
ticks in each block. The last two columns show the original pixel check on
the working exam alone.

| Model | Seed | Mean ticks 1–8 | Mean ticks 9–16 | Both / at 8 | 16 given 8 | RMSE 1–8 | RMSE 9–16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feed | 1 | 74.8% | 24.0% | 1,280 / 5,731 | 22.3% | 15.13 | 22.97 |
| Feed | 2 | 81.7% | 34.1% | 2,160 / 7,071 | 30.5% | 14.20 | 20.30 |
| Teacher | 1 | 74.1% | 19.1% | 881 / 5,305 | 16.6% | 15.48 | 24.63 |
| Teacher | 2 | 84.5% | 37.5% | 2,578 / 7,749 | 33.3% | 13.97 | 21.02 |

At the 60k checkpoint alone, 31.9% of Feed's correct positions at tick 8
were still correct at tick 16, compared with 32.2% for Teacher and 35.0%
for Four. The models differ in which discs they get right at tick 8.

### A turn across the frame edge

![Raw forecasts before and after tick 8, with both seeds at 60k](images/turn.png)

Watch the solid disc that starts at the right edge. The real disc wraps
around to the left. By tick 16, Feed on seed 1 still paints part of a disc
at the right edge. The individual trajectories diverge even when the general
shape of the scene survives.

The 32-second movie at `exp_00160/videos/clip_forecast.mp4` compares all
three models at 60k on both seeds. Green outlines mark the true food
positions and red outlines mark poison. We used the same four scenes as
vm-00159, selected by real trajectories on exam 3001. Two have straight
food paths through tick 8 and two have an early turn. The still above shows
the second example without outlines.

## How stable was the comparison?

Each cell below gives Feed minus Teacher in percentage points for seed 1 /
seed 2. The centre reader averages nearly tied matches when locating discs.
“Stable” counts how often the decision stayed the same after dropping one
paired checkpoint. All decisions use unrounded exam scores.

| Tick | Reader | Work | 3001 | 3002 | 3003 | Mean | Decision | Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Main | +4.3 / -3.5 | +2.7 / -2.9 | +4.5 / -4.0 | +3.4 / -2.1 | +3.7 / -3.1 | Unresolved | 6/6 |
| 16 | Centre | +3.6 / -3.1 | +3.2 / -3.4 | +4.4 / -3.8 | +3.5 / -2.3 | +3.7 / -3.1 | Unresolved | 6/6 |
| 8 | Main | +0.8 / -4.7 | +5.7 / -6.9 | +3.2 / -5.4 | +4.2 / -5.0 | +3.5 / -5.5 | Unresolved | 6/6 |
| 8 | Centre | +1.6 / -4.5 | +6.1 / -5.6 | +3.0 / -4.3 | +4.2 / -4.5 | +3.7 / -4.7 | Unresolved | 6/6 |

At tick 16, all four exams favor Feed on seed 1 and Teacher on seed 2.
Changing readers and leaving out any one checkpoint preserved the
unresolved result. Seed and GPU vary together, so the difference between
seeds has no single identified cause.

Here are the checkpoints shared with Four. Entries are percentages for
seed 1 / seed 2. The final column uses the same three saves for all models.

| Model | Tick | 10k | 20k | 30k | 40k | 50k | 60k | Mean 40–60k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feed | 8 | 15.5 / 0.0 | 27.8 / 7.5 | 37.8 / 41.9 | 43.0 / 53.3 | 48.1 / 60.3 | 50.8 / 64.5 | 47.3 / 59.4 |
| Teacher | 8 | 4.3 / 0.0 | 18.7 / 0.9 | 29.1 / 37.1 | 39.9 / 61.2 | 43.2 / 65.2 | 49.0 / 69.0 | 44.0 / 65.1 |
| Four | 8 | 24.8 / 0.0 | 44.0 / 7.7 | 53.0 / 45.3 | 58.5 / 57.2 | 63.2 / 64.9 | 65.4 / 65.1 | 62.4 / 62.4 |
| Feed | 16 | 1.2 / 0.0 | 3.8 / 0.1 | 7.4 / 4.9 | 10.3 / 16.6 | 12.8 / 20.7 | 14.1 / 26.0 | 12.4 / 21.1 |
| Teacher | 16 | 0.7 / 0.0 | 2.3 / 0.7 | 3.5 / 4.9 | 6.1 / 18.5 | 8.7 / 24.4 | 10.7 / 29.5 | 8.5 / 24.1 |
| Four | 16 | 1.2 / 0.0 | 10.0 / 0.1 | 14.2 / 5.5 | 19.8 / 17.6 | 22.3 / 20.7 | 25.2 / 22.6 | 22.4 / 20.3 |

## Two calls to one transformer

The [previous Four model](../00159-long-clips/README.md) learned to predict
eight frames at once, then used its own predictions to go further at evaluation.
Here we train on both calls. At evaluation all three models get the same 24
observations and predict the next 16 frames without seeing new input.

| Model | First call in training | Second call in training | Second call at evaluation |
| --- | --- | --- | --- |
| Feed | 24 observed frames | Last 16 observations and 8 predicted frames | Last 16 observations and 8 predicted frames |
| Teacher | 24 observed frames | Last 16 observations and the real next 8 frames | Last 16 observations and 8 predicted frames |
| Four | 24 observed frames | No second call | Last 16 observations and 8 predicted frames |

Each entry above describes the frames represented by the grids. The encoder
compresses four successive 64 × 64 images into a 4 × 4 grid of 64-channel
vectors. Each call reads six grids and predicts two. **Feed passes those
predicted grids directly into the same transformer.** Its second prediction
error can change how the first block is predicted. No intermediate image
needs to be decoded or re-encoded. Teacher encodes the real first block
as part of the second input during training. Both predict from blanks.

### Does the transformer keep revising a prediction?

There is one pass for frames 1–8 and a second pass for frames 9–16. Every
pass moves forward in time. Calling the transformer again would forecast
frames 17–24. Revising frames 1–8 would require keeping the same time
positions and giving the transformer a draft to correct.

An earlier [noise-based model](../00154-frames-at-once/README.md) could
refine one block over several passes. Four passes reduced food accuracy at
tick 8 compared with one on both seeds in that experiment. These joint
four-frame models have no noise or iterative refinement. We have yet to
test deterministic corrections to the same future grids here.

### Training and controls

Each pair starts from Four's initial weights and watches the same moving
discs, with one disc up for replacement every 500 ticks. Seed 1 runs on the
RTX 3090, seed 2 on the RTX 4090. We sample 40 consecutive frames per window
starting at tick 40. One of the eight windows is the newest and seven are
sampled from replay. Each transformer call still spans 32 frames including
its targets. All models have 4,113,348 parameters.

The reconstruction error covers all 40 frames. Both new methods average
pixel and code errors over the same 16 future frames, equally weighting
the two blocks. Future pixel gradients train the encoder, transformer and
decoder. Code matching updates only the transformer, with the target codes
held fixed. For Feed, no real future code is ever a forecast input. For
Teacher, only the first eight target frames can affect the second input.

This pairing tests the choice of context for the second training prediction
and the gradient path it creates. The earlier Four runs had one block of
targets, a 32-frame training sample, different replay draws and different
GPU sharing. Their scores give context for the practical question of
switching from the previous model.

### What counts as an improvement?

[Task 00174](../tasks/00174-two-blocks.md) set tick 16 as the main comparison
and tick 8 as the check for a cost to the first block. We use four exams,
the working set (1001) and spares 3001–3003. Each exam covers 256 starts
across 16 worlds with two food discs per start. The evaluator supplies
64 frames and the model uses the most recent 24. A food disc counts as
correct if detected within two pixels of its true position. Missing discs
count as misses. The final exam stays closed.

We average the six checkpoints at 35k–60k separately for each seed and exam.
A lead requires an unrounded advantage of at least three percentage points
on both seeds on the same three or more exams. A deficit uses the opposite
rule. All other comparisons are unresolved. Two seeds make this exploratory.
The checkpoints share a training history.

## Other checks

### Food paths, size and visibility

These tables use 35k–60k. A straight path maintains the last observed
displacement at every step through the indicated forecast tick. We classify
paths again at the later tick. Turns include pushes and deflections. Small
food discs have radius below 9.5 pixels. Area is the median painted-to-true
area ratio among detected food discs, averaged over exams and saves.
“Missing” is the fraction of food discs the reader could not locate.
The penultimate column measures poison position accuracy within two pixels.

| Model | Seed | Tick | Straight | Turn | Small | Large | Missing | Area | Poison | Poison missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feed | 1 | 8 | 67.2% | 24.1% | 46.6% | 46.8% | 2.8% | 0.983 | 62.1% | 1.5% |
| Feed | 2 | 8 | 79.5% | 33.4% | 57.1% | 58.2% | 1.2% | 0.972 | 70.8% | 1.3% |
| Teacher | 1 | 8 | 64.1% | 20.1% | 44.5% | 41.3% | 5.8% | 0.978 | 55.2% | 2.3% |
| Teacher | 2 | 8 | 84.2% | 39.8% | 62.4% | 64.1% | 0.5% | 1.004 | 69.5% | 1.1% |
| Feed | 1 | 16 | 25.5% | 7.1% | 12.6% | 11.1% | 20.8% | 0.932 | 26.1% | 9.3% |
| Feed | 2 | 16 | 41.7% | 11.1% | 18.9% | 19.5% | 12.6% | 0.924 | 34.3% | 8.4% |
| Teacher | 1 | 16 | 18.6% | 4.5% | 8.4% | 7.9% | 31.6% | 0.941 | 18.4% | 12.0% |
| Teacher | 2 | 16 | 46.0% | 13.7% | 21.9% | 22.7% | 7.7% | 0.990 | 31.0% | 8.2% |

At tick 16, Feed reduced missing food discs on seed 1 from 31.6% to 20.8%
but increased them on seed 2 from 7.7% to 12.6%. On both seeds, all models
in this table struggled more with turns than with straight motion.

### Initial direction and reconstruction

Skill is one minus the ratio of the first predicted frame's squared error to
that of copying the last real frame, averaged over the four exams. The other
columns use the working exam. The direction test uses pairs of eight-frame
histories with identical final frames and opposite motion. The error ratios
divide forecast squared pixel error by the error of replaying the last
reconstructed four-frame clip. Reconstruction uses the centre reader on
those four observed frames.

| Model | Seed | Skill | Food direction | Poison direction | Ratio at 1 | At 8 | At 16 | Food recon. | Poison recon. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feed | 1 | 0.463 | 100.0% | 98.9% | 0.226 | 0.297 | 0.438 | 100.0% | 100.0% |
| Feed | 2 | 0.473 | 100.0% | 97.9% | 0.222 | 0.247 | 0.343 | 100.0% | 99.9% |
| Teacher | 1 | 0.518 | 100.0% | 98.5% | 0.198 | 0.331 | 0.500 | 100.0% | 100.0% |
| Teacher | 2 | 0.508 | 100.0% | 98.5% | 0.207 | 0.241 | 0.374 | 100.0% | 100.0% |

Both methods read the initial food direction correctly and reconstructed
nearly all observed discs within two pixels. Teacher had higher first-frame
skill on both seeds.

### Did forecasts vary across scenes?

On seed 1 both methods generated 256 distinct eight-frame clips for the
256 working starts at every save. On seed 2, Feed produced one distinct
rounded clip at 5k, 10k and 15k. Teacher produced three, one and one.
By 20k both produced 256 different clips and continued doing so at every
later checkpoint without intervention.

A CPU check of the same weights at 5k, 10k and 15k found less than 0.000021
grey levels of variation across starts before rounding for both methods on
seed 2, measured as the square root of the mean per-pixel variance. At 20k
it exceeded 18 grey levels for both. Rounding can change the count of
distinct clips when the variation is tiny. This early loss of variation also
occurred in vm-00159. We have not isolated its cause.

### Training cost

| Model | Seed | GPU | Minutes | Ticks/s | Peak tensor memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Feed | 1 | RTX 3090 | 38.5 | 26.0 | 615 MiB |
| Feed | 2 | RTX 4090 | 37.4 | 26.7 | 616 MiB |
| Teacher | 1 | RTX 3090 | 38.4 | 26.0 | 615 MiB |
| Teacher | 2 | RTX 4090 | 37.6 | 26.6 | 617 MiB |

Two runs shared each GPU with periodic evaluation. At roughly 26 ticks/s,
the two-block runs were slower than Four's roughly 39–40 ticks/s in the
previous experiment. The previous runs stored a longer replay buffer and
shared the GPU with a different model.

## Verification

- The four initial models matched all 101 weight arrays from the corresponding
  Four runs. Each pair matched the input logs and an independent SHA-256
  calculation over the starts of all 59,961 training batches.
- The [independent CPU recount](../dev/two_block_check.py) checked 192 new
  checkpoint-exam combinations and 48 from Four using the project reader.
  All four decisions and all 24 checkpoint omissions agreed.
- Repeating the 60k working exam on each model's training GPU reproduced
  all position, detection and area readings. The first predicted grids
  were identical for eight- and sixteen-frame requests. Decoding changed
  0–6 pixels out of 8,388,608 in the first block by at most one grey level.
- All 147 CPU tests passed. They include independent gradient calculations for both training
  methods, checks that real future targets cannot leak into Feed, and
  checkpoint reloads. Separate agents reviewed the code and report and
  recalculated the pixel and position results. The opening sentence was
  clarified after review to name RMSE. There was no human review.

## Next

I would keep the one-block model as the reference for a test of iterative
refinement. Ask the same transformer to correct its own first draft at the
same forecast times, then compare the draft and corrected predictions on
identical starts. Measure pixel error and disc positions separately. This
experiment only tested feedback that advances time.

## Reproduction

A clean checkout of `exp/vm-00160` matched the archived model, configuration,
world and scripts. All four 60k checkpoints loaded and generated 16 frames.
Rebuilding the tables from the saved evaluations reproduced all 79 arrays,
the decisions and the pixel summary. We did not repeat the training.

Run the [Makefile](Makefile) from this directory. The archive is
`~/data/research/visual-motor-agent/exp_00160/`. For a new run, set
`OUT` to a fresh absolute path. The defaults use vm-00154 for exam
checks and vm-00159 for the one-block reference under `DATA`.

1. `make test` runs the CPU tests. `make -j4 train` runs two jobs per
   card. `make status` shows their latest log rows.
2. `make -j2 score` runs [the scorer](../dev/clip_eval.py). With
   `FOLLOW=1` it can start after all four runs have written their configs
   and wait for checkpoints to close.
3. `make tables` writes the [measurements](../dev/two_block_tables.py)
   under `OUT` as `tables.md`, `summary.npz` and `comparisons.json`.
4. `make check` runs the [independent recount](../dev/two_block_check.py).
   `make media` creates the [figures and movie](../dev/two_block_media.py)
   in `OUT/images/` and `OUT/videos/`.
5. `make -j2 pixels` [repeats the pixel measurements](../dev/two_block_pixels.py)
   across all four exams. It saves `pixels_s1.npz` and `pixels_s2.npz` and
   prints the pooled errors and paired counts.
