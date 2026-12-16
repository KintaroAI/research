# vm-00156 — Predicting video four frames per grid

**Complete · 2026-12-15.** Source `exp/vm-00156` · [Task 00170](../tasks/00170-video-prediction.md) sets the comparisons
and decision rule. [Implementation](../dev/latent_wm.py) · [Tests](../dev/tests/test_clip.py) ·
[Makefile](Makefile)

## What worked

**Letting the forecast train the encoder and decoder improved the eight-frame prediction.**
With four frames per grid, the share of food discs found within two pixels rose from **44.6% to
58.1%**. The improvement was 20.9 percentage points on seed 1 and 6.1 points on seed 2.
Both cleared the planned three-point threshold on all four exams. At tick 16 the mean rose
from 11.7% to 17.8%, but seed 2 improved by only 1.5 points. That comparison is unresolved.

**Compressing time alone gave mixed results.** Against the one-frame model BW, Clip fell
behind on seed 1 and gained a little on seed 2. Clip joint beat BW at tick 8 on both seeds,
but that comparison changes two things. The [one-frame joint control](../00157-one-frame-joint/README.md)
compares the two frame groupings under the same training rule.

![Food and poison discs within two pixels over sixteen forecast ticks](images/forecast.png)

The shaded half starts when the block models use their own first forecast as input.
Dots mark ticks 8 and 16. The straight line extends the motion visible in the last two frames.

| Food within 2 px | Tick 8, seed 1 | Seed 2 | Mean | Tick 16, seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| BW | 47.3% | 48.6% | 47.9% | 11.3% | 11.3% | 11.3% |
| Clip | 38.5% | 50.6% | 44.6% | 9.0% | 14.4% | 11.7% |
| **Clip joint** | **59.4%** | **56.7%** | **58.1%** | **19.6%** | **15.9%** | **17.8%** |
| Step by step (SD) | 55.5% | 54.6% | 55.1% | 17.4% | 16.1% | 16.8% |
| Straight line | — | — | 60.8% | — | — | 25.9% |

All headline means weight exams, training seeds and checkpoints equally. SD, the
[step-by-step reference](../00155-block-at-equal-time/README.md), sees up to 31 real
frames and also trains on its own predictions. Its comparison is descriptive. Clip joint
averaged three points above SD at tick 8, but cleared three points on both seeds on just
two exams. Neither learned approach matched the straight line overall.

## How the model predicts eight frames

At every tick the model sees the newest frame of a moving world. An encoder maps each group
of four consecutive frames into one 4 × 4 grid of 64 numbers per cell. One transformer reads
six observed grids and predicts two more, which a shared decoder turns into eight future frames.
For ticks 9–16 it feeds the two predicted grids back into the transformer with the four most
recent observed grids. The model gets no real observation during the forecast.

| Model | Frames per grid | Transformer tokens | What the future pixel error trains | Parameters |
|---|---:|---:|---|---:|
| BW, [vm-00154](../00154-frames-at-once/README.md) | 1 | 512 | Transformer | 4,114,881 |
| Clip | 4 | 128 | Transformer | 4,113,348 |
| Clip joint | 4 | 128 | Encoder of the past, transformer and decoder | 4,113,348 |

In all three models reconstruction trains the encoder and decoder. Only the transformer learns
from matching the codes of real future frames. All forecasts are deterministic.

## Training and evaluation

For each of seeds 1 and 2, Clip and Clip joint start from identical weights. They watch the same
disc world for 60,000 ticks. One disc comes up for replacement every 500 ticks. Each update
uses the latest 32 frames and seven replayed windows. The model predicts each new frame before learning from it.
Both models for seed 1 share the RTX 4090, and those for seed 2 share the RTX 3090.

The primary score is the fraction of food discs found within two pixels at forecast tick 8.
Average the six checkpoints from 35k through 60k separately for each seed and exam. Compare
Clip with BW, then Clip joint with Clip. A lead requires at least three percentage points
on both seeds on at least three of the four exams. Apply the same rule in reverse for a deficit
and repeat at tick 16. The four exams use seeds 1001, 3001, 3002 and 3003. The final exam
remains closed. Two training seeds make this an exploratory comparison.

## When the path changes

The line through the last two visible positions held 99.4% of food discs that stayed on
track through tick 8. It held only 18.4% of those that changed course. Clip joint held
79.3% and 34.7% respectively. The useful gain from joint training shows up on **both**
kinds of path. There is still a large gap on straight motion.

| Model | Straight at 8 | Turn by 8 | Straight at 16 | Turn by 16 |
|---|---:|---:|---:|---:|
| BW | 71.0% | 22.6% | 26.1% | 5.9% |
| Clip | 63.7% | 23.6% | 25.2% | 6.8% |
| Clip joint | 79.3% | 34.7% | 37.2% | 10.8% |
| SD | 72.4% | 36.1% | 33.1% | 10.9% |
| Straight line | 99.4% | 18.4% | 78.2% | 7.0% |

The reader compares every step through the forecast tick with the last observed step.
A deflection or push also counts as a turn. Each column averages exams separately. The
straight cases account for 243–294 of 512 food observations per exam at tick 8, falling
to 121–154 at tick 16.

![An early change of direction in the world and the three block forecasts](images/turn.png)

Watch the solid disc at the right edge. It crosses the wrapping boundary and appears
on the left. At +16 each model has some part of the lower disc in the wrong place.
The frames show the first regular start on exam 3001 with a food disc changing course by
tick 4 (copy 0, tick 1075). The models had no influence on the selection.

The **32-second video** at `exp_00156/videos/clip_forecast.mp4` compares both seeds at 60k,
including SD. It alternates straight and turning examples from copies 0 and 1 of exam
3001. The outlines show the true food (green) and poison (red) positions. Each forecast
uses 64 real frames for warm-up, of which the last eight are shown. The still and movie
use CPU forecasts for illustration. The measured runs used the GPU.

## Evidence by seed and checkpoint

Each cell below is the change in **percentage points**, averaged over the six checkpoints.
Each pair gives seed 1 then seed 2. The first column uses the working exam, seed 1001.
The rule uses unrounded values.

| Comparison | Tick | Work | 3001 | 3002 | 3003 | Decision |
|---|---:|---|---|---|---|---|
| Clip minus BW | 8 | -10.12 / +1.43 | -9.90 / +2.47 | -7.23 / +2.96 | -7.81 / +1.07 | Unresolved |
| Clip minus BW | 16 | -3.26 / +2.44 | -1.11 / +4.72 | -2.51 / +4.20 | -2.15 / +1.11 | Unresolved |
| Clip joint minus Clip | 8 | +20.57 / +5.96 | +20.54 / +4.88 | +22.69 / +6.48 | +19.76 / +7.06 | Ahead |
| Clip joint minus Clip | 16 | +11.62 / +0.55 | +9.34 / +1.82 | +10.55 / +1.46 | +11.04 / +2.31 | Unresolved |

The next table shows the share of food discs within two pixels at each checkpoint,
averaged across the four exams. Entries are percentages, with seed 1 then seed 2.

| Model | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---|---|---|---|---|---|
| BW | 8 | 42.1 / 42.2 | 45.4 / 48.0 | 45.8 / 47.7 | 47.8 / 48.9 | 51.7 / 51.5 | 50.9 / 53.5 |
| Clip | 8 | 33.0 / 39.6 | 31.6 / 47.1 | 38.7 / 49.9 | 41.7 / 52.0 | 42.6 / 56.5 | 43.5 / 58.7 |
| Clip joint | 8 | 54.8 / 41.5 | 57.3 / 51.4 | 58.8 / 57.0 | 61.6 / 60.3 | 60.8 / 64.7 | 62.9 / 65.4 |
| SD | 8 | 49.4 / 45.7 | 52.1 / 52.3 | 55.1 / 51.7 | 57.4 / 55.9 | 58.6 / 61.7 | 60.5 / 60.6 |
| BW | 16 | 7.8 / 8.0 | 9.9 / 10.9 | 10.3 / 9.9 | 11.1 / 11.6 | 14.7 / 13.1 | 13.7 / 14.0 |
| Clip | 16 | 7.0 / 9.5 | 6.3 / 12.7 | 9.3 / 13.2 | 11.0 / 15.3 | 9.8 / 17.0 | 10.5 / 18.5 |
| Clip joint | 16 | 15.5 / 2.6 | 16.9 / 11.9 | 18.6 / 15.7 | 21.3 / 18.0 | 22.3 / 22.5 | 23.2 / 24.8 |
| SD | 16 | 13.1 / 11.2 | 14.1 / 14.8 | 17.5 / 14.6 | 18.6 / 17.2 | 20.5 / 20.4 | 21.0 / 18.7 |

At tick 8 the gain from joint training survives dropping any one checkpoint and also
appears under the stricter centre rule. At tick 16 the 35k checkpoint matters. Seed 2
started at 2.6% there and reached 24.8% at 60k. Removing 35k changes the decision to
ahead. Removing any other checkpoint leaves it unresolved. Using the last three alone
also gives a lead, a reason to check longer training in a future run. The six-checkpoint
result above stands.

Splitting each exam at a food radius of 9.5 pixels preserves the pattern at tick 8.
For smaller discs Clip scored 39.5% and 50.6%, Clip joint 59.5% and 55.8%. For larger
discs the pairs were 37.3% and 50.7% versus 59.3% and 58.1%. These are averages over
checkpoints and exams within each size group.

## What the score can miss

The project's position reader chooses the closest match in a tie. An oversized disc can
score well under that rule. The centre rule instead averages nearly tied matches. Area
is the median painted area divided by true area among found discs, averaged over runs,
exams and checkpoints. A disc is missing when the reader finds no positive match in
its search region. Missing discs count as misses in both position scores.

| Model | Tick | Food by centre | Food area ratio | Food missing | Poison within 2 px | Poison missing |
|---|---:|---:|---:|---:|---:|---:|
| BW | 8 | 48.0% | 1.006 | 4.8% | 60.3% | 3.1% |
| Clip | 8 | 44.6% | 0.996 | 4.0% | 59.6% | 3.5% |
| Clip joint | 8 | 57.9% | 0.996 | 1.2% | 67.5% | 1.6% |
| SD | 8 | 55.2% | 1.027 | 0.3% | 51.9% | 1.2% |
| BW | 16 | 11.2% | 0.962 | 32.1% | 22.1% | 12.8% |
| Clip | 16 | 11.5% | 0.954 | 26.6% | 22.8% | 12.3% |
| Clip joint | 16 | 17.6% | 0.953 | 16.0% | 29.0% | 12.5% |
| SD | 16 | 16.8% | 1.018 | 6.9% | 14.6% | 3.9% |

At tick 16 Clip joint loses 16.0% of food discs, compared with 6.9% for SD. Joint
training also has a cost in fine detail. First-frame skill, defined as one minus the
pixel squared error divided by that of copying the last frame, averaged .584 for BW,
.485 for Clip, .499 for Clip joint and .580 for SD. Better position forecasts can
coexist with worse pixel predictions.

Clip joint held 88.5%, 81.1%, 58.1% and 50.2% of food at ticks 4, 5, 8 and 9.
The two boundary drops are comparable to the 8.6-point drop from tick 7 to 8. The
figure above and `tables.md` show all 16 ticks. A drop alone cannot isolate a boundary effect.

### Does the code keep the order of the frames?

On the working exam, decode the last real clip without a forecast. Results below average
both seeds and six checkpoints. Pixel error is root mean square in grey levels out of 255.

| Model and measure | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| Clip, pixel error | 8.66 | 8.19 | 8.18 | 8.69 |
| Clip joint, pixel error | 10.94 | 10.11 | 10.30 | 10.91 |
| Clip, food within 2 px by centre | 100% | 100% | 100% | 100% |
| Clip joint, food within 2 px by centre | 99.92% | 99.98% | 99.98% | 100% |
| Clip, food area ratio | 1.016 | 1.012 | 1.012 | 1.017 |
| Clip joint, food area ratio | 1.018 | 1.017 | 1.016 | 1.019 |

The [opposite-motion test](../dev/twins.py) shows eight frames ending in the same image,
then asks which of two possible next images the forecast is closer to. One disc moves in
opposite directions in the two histories. A prediction based only on the last frame scores
50%. Over 256 pairs per kind, Clip and Clip joint scored 100% and 99.98% on food and
98.31% and 99.11% on poison. These selected paths are clear of collisions. This checks
whether the model uses the past. It leaves collision prediction a separate question.

Both clip models beat holding the last reconstructed frame still and repeating the last
four reconstructed frames in order. The latter is exactly the forecast at initialization.
The table shows the forecast's squared pixel error divided by each control's error on
the working exam. Both controls end on the same frame at multiples of four.

| Model | +1 vs still | +1 vs loop | +5 vs still | +5 vs loop | +8 vs either | +16 vs either |
|---|---:|---:|---:|---:|---:|---:|
| Clip | .615 | .201 | .325 | .233 | .339 | .476 |
| Clip joint | .635 | .210 | .264 | .185 | .254 | .392 |

## What it costs

The transformer processes one quarter as many tokens. **The clearest savings were
memory and throughput when four workers shared a GPU.** A single forecast still cost
about 3.4 ms for eight frames. In the actual paired training runs Clip processed 44.4–44.7
ticks/s and Clip joint 38.5–38.9 ticks/s. The four runs finished in about 26 minutes
together. Peak PyTorch allocations were 500–505 MiB per run, including the 60k-frame
replay buffer.

| GPU | Model | Ticks/s alone | Ticks/s total, four workers | Peak MiB alone | 8 frames, ms | 16 frames, ms |
|---|---|---:|---:|---:|---:|---:|
| 3090 | BW | 35.2 | 36.7 | 773.6 | 3.35 | 5.83 |
| 3090 | Clip | 46.4 | 115.8 | 270.9 | 3.40 | 5.87 |
| 3090 | Clip joint | 38.8 | 94.9 | 270.9 | 3.62 | 6.23 |
| 4090 | BW | 49.5 | 76.1 | 775.3 | 3.35 | 5.83 |
| 4090 | Clip | 46.8 | 159.1 | 276.8 | 3.42 | 5.90 |
| 4090 | Clip joint | 39.3 | 137.0 | 276.8 | 3.42 | 5.89 |

The short benchmark times ticks 101–400 of identical seed-1 prefixes, including simulation,
the pre-update prediction and replay. Its smaller buffer explains the lower absolute memory.
The four-worker column sums the individual rates. Latency is the median of five groups of
50 single-example forecasts after warm-up, with the input already on the GPU. Timings are
indicative. They do not support a general claim that decreasing the token count makes a
single online model faster.

## Checks and next experiment

All four final checkpoints matched the saved 60k weights exactly. The initial weights matched
within each seed, as did the logged copy and mean-frame errors with BW throughout training.
The new tests caught five deliberate faults in temporary copies, including target leakage,
reversed channels, incorrect gradient routes and lost history. The project reader recounted
the 192 combinations of model, seed, checkpoint and exam. The original vm-00154 table code
also reproduced the position, centre, missing-disc and area readings and all four decisions.
These were separate computational checks. The model and scoring suites passed 152 tests.
An independent human review is still pending.

**Follow-up.** [vm-00157](../00157-one-frame-joint/README.md) trained BW with joint
gradients (`--clip 1 --joint 1`) on the same two seeds. The four-frame model gained
43.1 percentage points on seed 1 and 1.4 points on seed 2 at tick 8. The benefit of
temporal compression under joint training remains unresolved.

## Reproduction

Checkpoints every 5,000 ticks, logs, exit codes and a snapshot of the training source are in
`~/data/research/visual-motor-agent/exp_00156/`. The reference runs and per-disc scores are in
`exp_00154/`. The Makefile accepts absolute paths in `OUT` and `REFERENCE` for these folders.
Choose a fresh `OUT` to repeat training. Each run refuses to overwrite its directory.

Run these commands from the experiment directory. Training and timing use the CUDA PyTorch
environment at `~/venvs/vm-gpu/bin/python`. Tables, graphics and tests use `dev/venv`.

```sh
make test
make -j4 train            # two runs on each of two idle cards
make status
make -j2 score            # add FOLLOW=1 to start this while training
make tables              # tables.md and summary.npz under OUT
make check               # recount from per-disc distances with wm_measures
make media               # images/ and videos/ under OUT
make -j2 timing          # run separately on idle cards
```

The [scorer](../dev/clip_eval.py) compares frame hashes with vm-00154, then saves scores
for each checkpoint and exam. The [tables](../dev/clip_tables.py) apply the rule to unrounded
differences. The [recount](../dev/clip_check.py) uses the project reader directly. The
[media script](../dev/clip_media.py) renders the two plots and the video. The
[timing script](../dev/clip_cost.py) discards the weights of its short benchmark runs.
