# vm-00159 — Four and eight frames per grid over 240k ticks

**Complete · 2026-12-15.** Source `exp/vm-00159` · [Task 00173](../tasks/00173-long-clips.md) · [Makefile](Makefile)

**Longer training helped both models.** At 240,000 ticks, Four located 79.8%
of food discs within two pixels eight frames ahead. Eight located 77.4%.
At sixteen frames, accuracy fell to 40.4% and 39.3%. Both models improved
on each seed at each horizon compared with their own 60k checkpoints.

**I would keep Four as the working model.** Four had the higher average and
the smaller gap between seeds over the final six checkpoints. Eight caught up
on seed 2 and remained behind on seed 1. Neither model won consistently under
the [rule set before training](#decision-rule).

## What did the extra training buy?

Four and Eight name the number of frames compressed into one grid. Both
models use 24 real frames to forecast eight, then predict eight more from
the updated grids. The table shows individual checkpoints averaged over
both seeds and all four exams. Changes use unrounded scores in percentage
points (pp).

| Model | Tick | 60k | 120k | 180k | 240k | 60k → 240k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 8 | 65.3% | 73.9% | 76.7% | 79.8% | +14.5 pp |
| Eight | 8 | 59.2% | 69.9% | 73.5% | 77.4% | +18.3 pp |
| Four | 16 | 23.9% | 33.1% | 37.3% | 40.4% | +16.5 pp |
| Eight | 16 | 18.6% | 28.4% | 33.3% | 39.3% | +20.7 pp |

![Accuracy every 10k training ticks by seed and forecast horizon](images/checkpoints.png)

The straight-line baseline takes the centroid of each disc's known pixel
mask in the last two real frames and extends that motion. It scored 60.8%
at tick 8 and 25.9% at tick 16. Both 240k models beat it on average at
both horizons.

Of the food positions correct at tick 8, **only about half were still
correct at tick 16**. Across both seeds and four exams at 240k, that was
1,609 of 3,269 for Four (49.2%) and 1,566 of 3,171 for Eight (49.4%).
This follow-up counts hits at both endpoints, regardless of the frames
in between.

### What happened when a disc changed direction?

A straight path follows the last observed displacement at every step through
the forecast tick. Turns include pushes and deflections. We classify the real
paths separately at each horizon. A disc can travel straight for eight frames
and then turn before frame 16. All entries measure the same two-pixel accuracy.

| Model | Tick | 60k straight | 60k turn | 240k straight | 240k turn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four | 8 | 86.1% | 42.5% | 94.8% | 63.2% |
| Eight | 8 | 79.6% | 36.5% | 93.7% | 59.5% |
| Straight line | 8 | 99.4% | 18.4% | 99.4% | 18.4% |
| Four | 16 | 47.7% | 15.4% | 72.6% | 28.7% |
| Eight | 16 | 38.4% | 11.4% | 68.8% | 28.7% |
| Straight line | 16 | 78.2% | 7.0% | 78.2% | 7.0% |

At tick 8, Four gained 20.7 points on turns and Eight gained 23.0 points.
Both improved on straight paths too, where simple extrapolation still did
best. By tick 16, both models placed just 28.7% of turning discs correctly.
The longer training helped with changes in motion, but carrying the resulting
trajectory into the next block remains difficult.

![The real scene and raw predictions at ticks 4, 8 and 16 for both seeds and training durations](images/turn.png)

Follow the solid disc that starts on the right and crosses the edge of the
frame. Even at 240k, the two forecasts on seed 1 put it in different places
by tick 16. The still shows example 2 from the 32-second movie in
`exp_00159/videos/clip_forecast.mp4`. The movie shows both seeds at 60k and
240k with the true locations outlined in green for food and red for poison.
The four scenes are the same as in [vm-00158](../00158-eight-frame-joint/README.md),
selected by real paths on exam 3001. Two have straight food paths through tick
8 and two have an early turn.

## Did Eight catch up?

The planned comparison averages the last six checkpoints, 190k through 240k.
Each seed's score averages the four exams.

| Frames per grid | Tick 8, seed 1 | Seed 2 | Mean | Tick 16, seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 79.2% | 78.0% | 78.6% | 39.6% | 36.7% | 38.1% |
| Eight | 73.3% | 78.3% | 75.8% | 31.6% | 38.4% | 35.0% |

![Food and poison accuracy for every forecast tick over the final six checkpoints](images/forecast.png)

On seed 1, Eight trailed Four on all four exams at both horizons. On seed 2,
the curves nearly coincide. These are the differences in percentage points
for Eight minus Four, with seed 1 / seed 2 in each cell.

| Tick | Work | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| 8 | -4.6 / +0.5 | -6.5 / +1.3 | -6.4 / +0.2 | -6.1 / -1.0 |
| 16 | -7.6 / +2.2 | -9.2 / +0.9 | -8.1 / +1.2 | -7.0 / +2.3 |

### How much were they still learning?

Each pair below gives food accuracy in percent for seed 1 / seed 2, first
over six checkpoints per quarter, then for each checkpoint in the final
quarter.

| Model | Tick | Q1 · 10–60k | Q2 · 70–120k | Q3 · 130–180k | Q4 · 190–240k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four | 8 | 51.5 / 40.0 | 71.1 / 71.6 | 76.4 / 75.4 | 79.2 / 78.0 |
| Eight | 8 | 37.7 / 33.7 | 61.2 / 71.5 | 67.8 / 76.1 | 73.3 / 78.3 |
| Four | 16 | 15.4 / 11.1 | 30.2 / 29.3 | 36.4 / 34.2 | 39.6 / 36.7 |
| Eight | 16 | 8.5 / 8.4 | 20.7 / 30.2 | 26.9 / 35.2 | 31.6 / 38.4 |

| Model | Tick | 190k | 200k | 210k | 220k | 230k | 240k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 8 | 79.0 / 75.9 | 78.6 / 76.9 | 79.1 / 78.6 | 79.1 / 78.3 | 79.4 / 78.9 | 80.1 / 79.5 |
| Eight | 8 | 71.3 / 77.2 | 72.3 / 77.5 | 72.4 / 76.3 | 73.4 / 78.0 | 76.2 / 79.8 | 74.1 / 80.8 |
| Four | 16 | 39.2 / 31.6 | 39.8 / 34.6 | 38.8 / 37.4 | 39.5 / 37.0 | 39.6 / 39.6 | 40.5 / 40.2 |
| Eight | 16 | 28.6 / 35.2 | 30.3 / 37.1 | 30.2 / 36.0 | 33.1 / 38.1 | 32.2 / 40.3 | 34.9 / 43.7 |

Both models cleared the planned threshold from the first quarter to the last.
Every mean also rose from the third quarter to the last, though none of those
changes cleared the threshold consistently. We cannot tell if either model
has reached a plateau.

### Sensitivity to the checkpoint and reader

“Points by seed” is the mean change across exams in percentage points. The
decision uses the individual exams. “Stable omissions” counts how often it
stayed the same when we dropped one checkpoint. For comparisons between
models we omitted the same checkpoint from both. For comparisons across
time we omitted one of the twelve checkpoints. The centre reader averages
nearly tied position matches.

| Change | Tick | Points by seed | Decision | Stable omissions | Centre |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight minus Four, Q4 | 8 | -5.9 / +0.2 | Unresolved | 6/6 | Unresolved |
| Four Q4 minus Q1 | 8 | +27.7 / +38.0 | Ahead | 12/12 | Ahead |
| Four Q4 minus Q3 | 8 | +2.8 / +2.6 | Unresolved | 12/12 | Unresolved |
| Eight Q4 minus Q1 | 8 | +35.6 / +44.6 | Ahead | 12/12 | Ahead |
| Eight Q4 minus Q3 | 8 | +5.5 / +2.1 | Unresolved | 12/12 | Unresolved |
| Eight minus Four, Q4 | 16 | -8.0 / +1.7 | Unresolved | 6/6 | Unresolved |
| Four Q4 minus Q1 | 16 | +24.1 / +25.6 | Ahead | 12/12 | Ahead |
| Four Q4 minus Q3 | 16 | +3.1 / +2.5 | Unresolved | 12/12 | Unresolved |
| Eight Q4 minus Q1 | 16 | +23.1 / +30.0 | Ahead | 12/12 | Ahead |
| Eight Q4 minus Q3 | 16 | +4.6 / +3.2 | Unresolved | 10/12 | Unresolved |

The comparison between models remained unresolved after every paired
omission. Eight's improvement from Q3 to Q4 at tick 16 came closest to
changing the conclusion. On seed 2 the gains on exams 3001 and 3003 fell
short of three points. Omitting 200k or 210k made the improvement clear
the rule.

## How we trained and scored

Four and Eight share a [training implementation](../dev/latent_wm.py). Both see a
64 × 64 world with two food discs and two slower poison discs. One disc comes up
for replacement every 500 training ticks. Each update uses the latest window of
32 frames and seven replay windows. The first 24 frames are observations. The
last eight provide the prediction targets.

| Model | Frames per grid | Observed grids | Predicted grids | Tokens per pass | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four | 4 | 6 | 2 | 128 | 4,113,348 |
| Eight | 8 | 3 | 1 | 64 | 4,116,680 |

The encoder stacks consecutive frames as channels. It compresses each group into
a 4 × 4 grid with 64 values per cell. One transformer predicts a change from the
last observed grid for each future grid. The decoder turns the predicted grids
into eight frames in order. Reconstruction trains the encoder and decoder.
Matching the target codes trains the transformer. Future pixel errors train
all three components through the observed history. We used deterministic
predictions with no noise or refinement.

For forecast ticks 9–16, the transformer reads its own first prediction and the
last 16 observed frames as grids. It receives no new real frames. Training
supervises only the first block, so the second tests how well the predicted
state supports another prediction.

### Pairing and duration

We started four new runs. The earlier 60k saves contain model weights and
configuration, without the optimizer, world and replay state needed to resume
exactly. Both models trained together on the RTX 3090 for seed 1 and the RTX
4090 for seed 2. Each seed fixes the world and replay sampling. The comparison
with 60k uses each run's own earlier checkpoint. [vm-00156](../00156-video-prediction/README.md)
and [vm-00158](../00158-eight-frame-joint/README.md) used different GPU assignments
for Four and Eight.

### Decision rule

We scored every 10,000 ticks on the working exam (1001) and spares 3001–3003,
leaving the final exam closed. Each exam contains 16 worlds and 256 starts.
The models receive 64 real frames and use the latest 24. Each food score counts
the fraction of 512 food discs within two pixels of their true positions at
the specified tick. Missing discs count as misses.

[Task 00173](../tasks/00173-long-clips.md) set the comparisons before training.
We average the six saves in each quarter, separately for each seed and exam.
For a lead, the unrounded difference must be at least three percentage points
on both seeds on the same three or more exams. A deficit uses the reverse rule.
Every other comparison is unresolved. Our primary comparison is Eight minus
Four at forecast tick 8 in the last quarter. We repeat it at tick 16 and
apply the same rule to changes over time within each model.

The four exams test the same two training seeds. The checkpoints from one run
share a training history. These are exploratory results.

| Frames | Seed | Card | Minutes | Ticks/s | Peak tensor memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four | 1 | RTX 3090 | 101.8 | 39.3 | 1,205 MiB |
| Four | 2 | RTX 4090 | 99.7 | 40.1 | 1,209 MiB |
| Eight | 1 | RTX 3090 | 101.7 | 39.3 | 1,123 MiB |
| Eight | 2 | RTX 4090 | 98.4 | 40.7 | 1,133 MiB |

The replay buffer alone used 937.5 MiB per run. Eight used about 6–7% less
peak tensor memory. Each GPU ran two training processes and also scored
checkpoints. The similar training rates describe this shared workload.
They tell us little about inference speed in isolation.

## The early forecasts on seed 2

On the working exam, both models on seed 1 gave 256 distinct forecasts for 256
starts at 10k. On seed 2 at 10k, **each model gave just one forecast across
all 256 scenes**. Four first produced 256 distinct clips at 20k, Eight at 30k.
They did so at every later checkpoint. The exact recovery times between
checkpoints are unknown. All four runs continued without intervention.

We counted distinct first blocks after rounding GPU outputs to grey levels.
In a separate CPU check on the 10k weights, 88.2% of Four's and 94.8% of Eight's
last observed grid values were exactly at the endpoints of the encoder's
`tanh` on seed 2. The CPU decoded two and five distinct clips respectively,
but variation across scenes before rounding was under 0.000005 grey levels for
both models, measured as the square root of the mean per-pixel variance. Small
rounding differences can change the distinct count when outputs are nearly
constant. The observation shows the early loss of variation also occurred with
four frames per grid. It does not establish its cause.

These early misses count in the first quarter. The comparison between the 60k
and 240k checkpoints shows how much both models improved after that period.

## Other checks on the last six checkpoints

### Positions and size

The first five measures after “Tick” are for food. Area is the median ratio
of painted to true area among detected discs, averaged over exams and
checkpoints. At tick 16 most discs were still visible and typical area was
close to the true area. Most mistakes were misplaced discs.

| Frames | Seed | Tick | Straight | Turn | Centre | Area | Food missing | Poison within 2 px | Poison missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 1 | 8 | 94.5% | 62.3% | 79.4% | 1.016 | 0.1% | 89.0% | 0.1% |
| Four | 2 | 8 | 93.3% | 61.2% | 78.4% | 1.022 | 0.1% | 87.6% | 0.0% |
| Eight | 1 | 8 | 91.2% | 53.6% | 73.1% | 1.005 | 0.2% | 85.1% | 0.2% |
| Eight | 2 | 8 | 92.8% | 62.2% | 78.4% | 1.018 | 0.1% | 88.1% | 0.1% |
| Four | 1 | 16 | 69.4% | 28.8% | 39.6% | 1.016 | 2.5% | 59.0% | 1.6% |
| Four | 2 | 16 | 65.3% | 26.5% | 36.4% | 1.024 | 2.1% | 53.3% | 1.1% |
| Eight | 1 | 16 | 60.3% | 21.2% | 31.5% | 1.003 | 4.2% | 51.8% | 2.7% |
| Eight | 2 | 16 | 65.8% | 28.5% | 38.2% | 1.019 | 2.2% | 58.0% | 1.1% |

Splitting food discs at a radius of 9.5 pixels gives similar scores for
small and large discs. Entries are percentages on seed 1 / seed 2.

| Frames | Tick 8, small | Large | Tick 16, small | Large |
| --- | ---: | ---: | ---: | ---: |
| Four | 79.7 / 78.0 | 78.9 / 78.0 | 40.4 / 36.8 | 38.5 / 36.7 |
| Eight | 73.9 / 78.2 | 72.5 / 78.3 | 32.2 / 38.7 | 30.8 / 38.2 |

### Direction, reconstruction and the last observed clip

First-frame skill is one minus the ratio of squared pixel error to that of
copying the last real frame, averaged over all exams. The remaining checks
use the working exam. The direction check pairs eight-frame histories with
the same last image and opposite motion. A model using the last image alone
scores 50%. Reconstruction measures the proportion of discs located within
two pixels by the centre reader over the last observed clip.

The error ratios compare squared forecast error with replaying the model's
own reconstructed clip. Values below one favor the forecast. At tick 1 the
control starts four or eight frames back, depending on the model. At ticks
8 and 16 it shows the last reconstructed frame for both models.

| Frames | Seed | Skill at 1 | Food direction | Poison direction | Ratio at 1 | At 8 | At 16 | Food recon. | Poison recon. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 1 | 0.554 | 100.0% | 99.5% | 0.177 | 0.184 | 0.276 | 100.0% | 100.0% |
| Four | 2 | 0.579 | 100.0% | 99.8% | 0.169 | 0.181 | 0.278 | 100.0% | 100.0% |
| Eight | 1 | 0.517 | 100.0% | 99.7% | 0.117 | 0.208 | 0.308 | 100.0% | 100.0% |
| Eight | 2 | 0.530 | 100.0% | 99.3% | 0.114 | 0.193 | 0.290 | 100.0% | 100.0% |

Both models usually got the direction right and reconstructed the observed
discs accurately. Correctly reading the initial direction still leaves the
problem of predicting where a disc will be after a turn.

## Verification

- The initial weights and the first 60 input log entries matched the
  corresponding shorter runs. The final weights matched the 240k checkpoints.
  The four exams matched the recordings from vm-00154. We scored 96 checkpoints
  on four exams each.
- A separate [CPU recount](../dev/long_clip_check.py) used the project reader
  to check the saved measurements. All 20 decisions and 216 checkpoint
  omissions agreed. The recount used stored readings. We repeated the final
  forecasts separately on the working exam.
- At 240k, asking for eight or sixteen frames gave identical first-block grids
  on the working exam. The decoded first blocks differed in 0–85 of 8,388,608
  pixels per run by at most one grey level. Repeating all sixteen frames
  reproduced every position, detection and area reading there.
- All 122 CPU tests passed. A separate agent reviewed the code and report
  and checked the two-horizon counts. We verified those counts again in
  `scratch/retention.py` in the archive. The baseline and path definitions
  were clarified after review. There was no human review.

## Next

I would test training Four on both eight-frame blocks. Feed the first
predicted grids back into the transformer as we do at evaluation, then
include the second block in the loss. The question is whether supervising
that step improves tick 16 without giving up accuracy at tick 8.

## Reproduction

The [Makefile](Makefile) uses `~/venvs/vm-gpu/bin/python` on the training cards
and `../dev/venv/bin/python` for CPU analysis. The default `OUT` is
`~/data/research/visual-motor-agent/exp_00159/`. Set it to a fresh absolute
directory to repeat the runs. `DATA` points to the archive of earlier experiments.

1. From this directory, `make test` runs the CPU tests. `make -j4 train` launches
   two processes on each GPU. `make status` shows the latest log rows.
2. `make -j2 score` runs the [scorer](../dev/clip_eval.py) on each seed's card.
   With `FOLLOW=1` it waits for completed checkpoints after training has started.
3. `make tables` generates the [measurements](../dev/long_clip_tables.py) in
   `tables.md`, `summary.npz` and `comparisons.json` under `OUT`.
4. `make check` [recounts](../dev/long_clip_check.py) the raw readings.
   `make media` [renders the figures and video](../dev/long_clip_media.py)
   in `OUT/images/` and `OUT/videos/`.
