# vm-00217 · A random pair for sixteen ticks

**Complete · 2026-12-20.** Source `exp/vm-00217` · [Task 00232](../tasks/00232-clock.md) · [Training](../dev/clock_bank.py) · [Scoring](../dev/clock_eval.py) · [Tables](../dev/clock_tables.py) · [Audit](../dev/clock_check.py) · [Videos](../dev/clock_media.py) · [Makefile](Makefile)

**A random pair for 16 ticks kept up with the learned router.** The two-seed averages at +16 on unseen combinations were 16.01% for Clock and 15.37% for Learned over 35k–60k. By 455k–480k they were 15.28% and 15.09%. The two seeds favored different methods late. Neither had a two-point advantage over the other in both seeds.

The fixed input gate finished highest at **16.96%**. It led Clock at all 12 late seed-by-save comparisons after averaging the four schedules. Its margins of 1.80 and 1.56 points fell short of the two-point threshold. This is a two-seed pilot. The learned gate gave almost all the weight to one winner by 480k, as [vm-00216](../00216-long-bank/README.md) shows.

## Can two random Transformers keep up?

Clock draws one of the 190 possible pairs of IDs uniformly every 16 ticks. The two predictors contribute equally. The clock runs through cuts and repeated IDs are allowed at a new draw. Learned trains a gate and balances its load. Fixed freezes its random input gate. Both gates respond to the observation and can weight their two votes unequally. Solo updates one whole Transformer. Dense keeps the pretrained starting weights frozen.

Primary score in percent, averaged across two seeds and six saves per period. Each entry measures the fraction of eligible squares found within two pixels with the right shade 16 frames into a forecast on unseen combinations.

| Ticks | Clock | Learned | Fixed | Solo | Dense |
|---|---:|---:|---:|---:|---:|
| 35k–60k | 16.01 | 15.37 | 16.47 | 14.14 | 15.80 |
| 455k–480k | 15.28 | 15.09 | 16.96 | 15.46 | 15.80 |

We asked for a margin of two percentage points in both seeds, in either direction. Each clock result averages four evaluation schedules. We measure the four forecasts separately before averaging the scores. The individual schedules use the same training run. They provide a check on the luck of the draw.

### 35k–60k

| Seed and reference | Clock − reference (pp) | Omit one save (pp) | One draw at a time (pp) |
|---|---:|---:|---:|
| 1 · Learned | 0.49 | 0.35 to 0.58 | 0.17 to 0.85 |
| 1 · Fixed | -0.19 | -0.29 to -0.04 | -0.51 to 0.17 |
| 1 · Solo | 1.84 | 1.39 to 2.21 | 1.52 to 2.20 |
| 1 · Dense | 0.07 | 0.01 to 0.13 | -0.25 to 0.43 |
| 2 · Learned | 0.80 | 0.69 to 0.85 | 0.75 to 0.90 |
| 2 · Fixed | -0.72 | -0.88 to -0.61 | -0.78 to -0.62 |
| 2 · Solo | 1.90 | 1.69 to 2.22 | 1.85 to 2.00 |
| 2 · Dense | 0.35 | 0.24 to 0.45 | 0.30 to 0.45 |

| Unseen +16 (%) | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Clock | 16.33 | 16.34 | 16.68 | 16.53 | 16.16 | 16.71 |
| 1 · Learned | 15.93 | 15.19 | 16.65 | 15.71 | 15.84 | 16.50 |
| 1 · Fixed | 17.20 | 16.09 | 17.62 | 16.30 | 16.24 | 16.42 |
| 2 · Clock | 16.02 | 16.13 | 15.26 | 15.09 | 15.19 | 15.70 |
| 2 · Learned | 15.13 | 15.25 | 14.66 | 14.56 | 13.85 | 15.13 |
| 2 · Fixed | 15.98 | 16.46 | 16.53 | 15.91 | 16.36 | 16.48 |

### 455k–480k

| Seed and reference | Clock − reference (pp) | Omit one save (pp) | One draw at a time (pp) |
|---|---:|---:|---:|
| 1 · Learned | -0.55 | -0.78 to -0.38 | -1.07 to -0.12 |
| 1 · Fixed | -1.80 | -2.05 to -1.66 | -2.32 to -1.38 |
| 1 · Solo | -0.74 | -1.00 to -0.62 | -1.26 to -0.32 |
| 1 · Dense | -0.46 | -0.65 to -0.27 | -0.99 to -0.04 |
| 2 · Learned | 0.93 | 0.38 to 1.17 | 0.63 to 1.20 |
| 2 · Fixed | -1.56 | -1.67 to -1.42 | -1.86 to -1.29 |
| 2 · Solo | 0.38 | -0.12 to 0.71 | 0.08 to 0.66 |
| 2 · Dense | -0.58 | -0.70 to -0.35 | -0.88 to -0.30 |

| Unseen +16 (%) | 455k | 460k | 465k | 470k | 475k | 480k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Clock | 16.56 | 16.85 | 14.98 | 15.73 | 15.52 | 15.92 |
| 1 · Learned | 16.78 | 18.21 | 15.95 | 15.71 | 16.88 | 15.30 |
| 1 · Fixed | 19.04 | 18.59 | 16.88 | 18.06 | 17.32 | 16.48 |
| 2 · Clock | 15.22 | 13.51 | 14.13 | 14.72 | 14.99 | 15.24 |
| 2 · Learned | 15.10 | 13.79 | 12.95 | 11.04 | 14.05 | 15.32 |
| 2 · Fixed | 17.19 | 15.81 | 15.54 | 15.87 | 16.48 | 16.29 |

## Watch the choices

**480k** · [Moving squares](/home/user/data/research/visual-motor-agent/exp_00217/videos/shades_480000.mp4) · [Breakout and Discs](/home/user/data/research/visual-motor-agent/exp_00217/videos/switch_480000.mp4) · [Nine forecasts](/home/user/data/research/visual-motor-agent/exp_00217/videos/forecast_480000.mp4)

**60k** · [Moving squares](/home/user/data/research/visual-motor-agent/exp_00217/videos/shades_60000.mp4) · [Breakout and Discs](/home/user/data/research/visual-motor-agent/exp_00217/videos/switch_60000.mp4) · [Nine forecasts](/home/user/data/research/visual-motor-agent/exp_00217/videos/forecast_60000.mp4)

![Twenty cells per bank show which two Transformers are active](images/switch_480000.png)

Each 500-frame clip shows seed 1 with 24 frames of real history at each step. The lamps show the two IDs used to predict the next eight frames. We count a change if either ID is replaced. Swapping ranks alone does not count. Clock uses the same schedule on both clips and at both budgets by construction. Its 30 changes in 476 comparisons include 25 within visits and five in the first 24 frames after cuts. The Breakout and Discs video illustrates routing on unfamiliar images. The accuracy test uses moving squares.

| Clock budget and seed | IDs trained | Effective training count | Training peak (%) | Effective test count | Test peak (%) |
|---|---:|---:|---:|---:|---:|
| 60k · 1 | 20 | 19.97 | 5.44 | 19.98 | 5.41 |
| 60k · 2 | 20 | 19.96 | 5.55 | 19.98 | 5.36 |
| 480k · 1 | 20 | 20.00 | 5.14 | 19.98 | 5.41 |
| 480k · 2 | 20 | 20.00 | 5.18 | 19.98 | 5.36 |

Effective count is the exponential of selection entropy. Peak is the busiest ID’s share of slots. Exactly two Transformers receive a gradient on each step. Each sees the full encoded input.

## Accuracy and retention

| 35k–60k (%) | First +16 | Current +16 | Unseen +16 | Unseen +8 | Unseen +32 | Unseen joint +16 |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Clock | 15.64 | 16.54 | 16.46 | 53.97 | 3.07 | 0.27 |
| 1 · Learned | 15.04 | 16.36 | 15.97 | 52.91 | 2.87 | 0.24 |
| 1 · Fixed | 15.66 | 17.31 | 16.65 | 54.51 | 3.08 | 0.30 |
| 1 · Solo | 13.51 | 15.04 | 14.62 | 51.26 | 2.67 | 0.25 |
| 1 · Dense | 14.33 | 16.54 | 16.39 | 53.81 | 2.87 | 0.34 |
| 2 · Clock | 14.82 | 15.76 | 15.57 | 56.44 | 2.71 | 0.55 |
| 2 · Learned | 14.28 | 15.07 | 14.76 | 55.26 | 2.37 | 0.50 |
| 2 · Fixed | 15.88 | 16.61 | 16.29 | 57.70 | 2.73 | 0.76 |
| 2 · Solo | 13.21 | 13.93 | 13.66 | 54.51 | 2.10 | 0.35 |
| 2 · Dense | 14.40 | 15.39 | 15.21 | 55.85 | 1.95 | 0.54 |

| 455k–480k (%) | First +16 | Current +16 | Unseen +16 | Unseen +8 | Unseen +32 | Unseen joint +16 |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Clock | 13.73 | 17.06 | 15.93 | 54.49 | 2.69 | 0.45 |
| 1 · Learned | 13.04 | 17.80 | 16.47 | 55.27 | 2.91 | 0.40 |
| 1 · Fixed | 14.41 | 19.32 | 17.73 | 56.77 | 3.16 | 0.67 |
| 1 · Solo | 13.05 | 18.62 | 16.66 | 55.81 | 3.05 | 0.40 |
| 1 · Dense | 14.33 | 16.54 | 16.39 | 53.81 | 2.87 | 0.34 |
| 2 · Clock | 13.41 | 15.19 | 14.63 | 57.23 | 2.09 | 0.48 |
| 2 · Learned | 11.85 | 14.40 | 13.71 | 55.62 | 2.14 | 0.22 |
| 2 · Fixed | 13.80 | 16.73 | 16.20 | 59.14 | 2.37 | 0.49 |
| 2 · Solo | 12.12 | 14.83 | 14.26 | 56.24 | 2.24 | 0.30 |
| 2 · Dense | 14.40 | 15.39 | 15.21 | 55.85 | 1.95 | 0.54 |

![A held-out forecast from each bank with its choices for each eight-frame block](images/forecast_480000.png)

The first assignment of shades to motions ends at 20k. The other two training assignments then alternate every 500 ticks. We test retention only if the first score at 20k beat Dense by two points in both seeds. Loss from 20k should stay within two points in each later period.

| Seed and bank | 20k (%) | 20k − Dense (pp) | 35k–60k − 20k (pp) | 455k–480k − 20k (pp) |
|---|---:|---:|---:|---:|
| 1 · Clock | 14.81 | 0.48 | 0.83 | -1.07 |
| 1 · Learned | 16.17 | 1.84 | -1.13 | -3.14 |
| 1 · Fixed | 16.11 | 1.78 | -0.45 | -1.70 |
| 1 · Solo | 14.26 | -0.07 | -0.75 | -1.21 |
| 2 · Clock | 15.91 | 1.51 | -1.08 | -2.50 |
| 2 · Learned | 13.94 | -0.46 | 0.34 | -2.09 |
| 2 · Fixed | 15.98 | 1.58 | -0.10 | -2.18 |
| 2 · Solo | 14.20 | -0.20 | -0.99 | -2.08 |

Clock gained 0.48 and 1.51 points over Dense at 20k. Neither met the two-point acquisition requirement. A stable mean later on would give little evidence about whether these models can retain a newly learned skill.

## Does the learned router catch up?

Clock led Learned on all 12 early seed-by-save comparisons after averaging the four schedules. In the late period, Learned led by 0.55 points in seed 1 and Clock led by 0.93 in seed 2. Each seed favored the same method on all four evaluation schedules when averaged across saves. A single late checkpoint can give the opposite impression. At 480k Clock led in seed 1 and Learned led in seed 2. These short differences change direction often enough that the router has yet to show a reliable advantage here.

## Method

Each bank starts with 20 copies of the same pretrained 2,699,200-parameter Transformer for its seed. A frozen encoder compresses the past 24 frames. Two selected Transformers each predict eight frames of changes in latent space. Clock adds their equal average to the last state. The input routers use the weighted average of their selected pair. Both paths use the frozen decoder. No Transformer runs on every step. The selected weights and their private AdamW moments advance once per newest complete 32-frame window at learning rate 0.00003. Adjacent windows overlap by 31 frames. There is no sampled replay. The first 60k ticks repeat Dense’s training footage.

The clock uses the last observed tick of a window, eight ticks before the update can be made. Draws are indexed by seed, recording and draw number, with recording zero reserved for training. There are 469 updates in each 500-tick episode, 56,280 by 60k and 450,240 by 480k. Both budgets are checkpoints of the same two lives.

During evaluation we freeze all weights. Four eight-frame blocks feed back their own predicted codes. At each forecast origin the clock advances eight ticks per block. Each schedule is shared across all six recolorings and checkpoints. There are 128 starts in each assignment of recordings 1001 and 3001–3003. Assignments within groups, recordings, draws and saves receive equal weight. The [pixel detector](../dev/composite_score.py) counts a miss if no matching square is found. Eligibility requires at least half visibility. Joint accuracy requires all three squares to be eligible and correct. We kept seed 2001 closed.

Clock changes the source of the IDs, the persistence of a selection and the mixing weights together. An advantage for either method would apply to the whole policy. It would take a matched control to attribute the difference to any one of those choices.

## Reproduction and checks

Use a fresh local directory and the archives from vm-00170, vm-00207, vm-00212 and vm-00214 through vm-00216. The original runs used PCI cards 0 and 1 for seeds 1 and 2 on an RTX 3090 and RTX 4090 respectively. Scoring used the 4090.

```bash
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$(mktemp -d)"
make regression
make -j2 parity
make -j2 run
make score
make tables
make check
make media
make verify
```

For an early reading while training continues, wait for both `Clock_s*/ready_60000` files and use `ENDS=60000` with the scoring, table, check and media targets. Then use `ENDS=480000` for those targets to complete the second reading. The 480k comparison needs vm-00216. The 60k comparison only needs the earlier controls. We used this staged procedure.

On each GPU, the trainer matched 42 direct steps, including the private optimizer states. The CPU audit regenerated the schedules and rescored 128 Clock archives containing 1,179,648 forecast frames. The 56 archives in the early reading are included in that total. The independent reading also covered the comparison tables, and decoded video checks compared the predictor lights and forecast panels with the saved data. Full outputs are in `~/data/research/visual-motor-agent/exp_00217/`.

A clean export of `exp/vm-00217` matched the recorded source and configuration hashes, passed all 274 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, routes, retention readings, continuous choices and movie sources. Both summaries, four figures and six videos matched byte for byte. The two training runs were not repeated.

## Next

The owner proposed two low-error predictors and one high-error predictor. All three predict and learn. A randomly chosen outsider predicts on the same observations with its weights frozen. If it beats the best incumbent, it replaces that incumbent. If its error exceeds the worst incumbent’s, it takes the high-error slot. Otherwise try a different outsider. Direct replacement lets the displaced leader rest, even when its error was second lowest in the enlarged group.

Start from the two 60k Clock checkpoints so that the predictors already differ. Give each contender the same forecast origins, keep predictions made before seeing the targets, and allow a change only after its answers have arrived. Hold the chosen roles fixed on open-loop forecasts with no new observations. Keep each model’s optimizer state with its ID.

Compare with random replacements at matched training and prediction cost. Count how often the high-error slot graduates to a winning role and whether those wins last on fresh frames. An outlier could otherwise keep that slot and prevent others from learning. Track the fraction of time each ID is active and the longest time it goes without an update. This proposal has not been run.
