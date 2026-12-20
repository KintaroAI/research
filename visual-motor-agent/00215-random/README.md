# vm-00215 · Does learning the router help?

**Complete · 2026-12-20.** Source `exp/vm-00215` · [Task 00230](../tasks/00230-random.md) · [Model](../dev/twenty_model.py) · [Evaluation](../dev/twenty_eval.py) · [Tables](../dev/router_tables.py) · [Audit](../dev/router_check.py) · [Videos](../dev/router_media.py) · [Makefile](Makefile)

**The randomly initialized gate did better when we left its weights fixed.** Predicting 16 frames ahead on unseen combinations, the fixed gate scored 16.47%, the learned gate 15.37%, the single trainable Transformer 14.14% and the frozen starting model 15.80%. These are means across two seeds and six checkpoints. The difference between the gates fell short of the two-point threshold in both seeds.

A fixed gate still responds to the image. It chose a different pair on 39% of ordinary steps in the moving-squares clip, compared with 16% for the learned gate. It also divided each prediction more evenly between the two winners. We cannot tell from this comparison which behavior mattered.

## How the gates switch

- [Moving squares](/home/user/data/research/visual-motor-agent/exp_00215/videos/shades.mp4) holds motion and depth order continuous while the mapping of shades to motion changes.
- [Breakout and Discs](/home/user/data/research/visual-motor-agent/exp_00215/videos/switch.mp4) shows how both routers react to two unfamiliar worlds.
- [Forecast comparison](/home/user/data/research/visual-motor-agent/exp_00215/videos/forecast.mp4) follows the same nine examples as [vm-00214](../00214-twenty/README.md) using the real future, Solo and both banks.

![The two active Transformers in each bank and their recent choices](images/switch.png)

Seed 1 at 60k. Both continuous clips show 500 frames from recording 1001, copy 0, at 12 fps. The first 23 frames fill the context. At each subsequent observation the two lit squares identify the two full Transformers predicting the next eight frames. A switch means at least one new ID, regardless of rank. The four visits last 125 frames each. Within a visit both consecutive histories are entirely inside the same visit. The first 24 frames after each cut form the transition group. Neither gate receives a switch signal.

| Stream and gate | Within a visit | During transitions | IDs used |
|---|---:|---:|---:|
| Moving squares · Fixed | 156 of 404 (38.6%) | 35 of 72 (48.6%) | 20 |
| Moving squares · Learned | 64 of 404 (15.8%) | 12 of 72 (16.7%) | 15 |
| Breakout and Discs · Fixed | 136 of 404 (33.7%) | 43 of 72 (59.7%) | 20 |
| Breakout and Discs · Learned | 78 of 404 (19.3%) | 23 of 72 (31.9%) | 19 |

## Prediction quality

Each cell is a percentage. The first shade assignment ends at 20k. Two current assignments alternate thereafter. Three unseen assignments recombine familiar shade and motion pairings. The primary test used the unseen individual score at +16 averaged over six checkpoints at 35k–60k. We asked for a two-point advantage of Learned over Fixed in both seeds. We also checked the reverse, Solo and Dense.

| Seed and arm | First +16 | Current +16 | Unseen +16 | Unseen +8 | Unseen +32 | Unseen joint +16 |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Dense | 14.33 | 16.54 | 16.39 | 53.81 | 2.87 | 0.34 |
| 1 · Solo | 13.51 | 15.04 | 14.62 | 51.26 | 2.67 | 0.25 |
| 1 · Learned | 15.04 | 16.36 | 15.97 | 52.91 | 2.87 | 0.24 |
| 1 · Fixed | 15.66 | 17.31 | 16.65 | 54.51 | 3.08 | 0.30 |
| 2 · Dense | 14.40 | 15.39 | 15.21 | 55.85 | 1.95 | 0.54 |
| 2 · Solo | 13.21 | 13.93 | 13.66 | 54.51 | 2.10 | 0.35 |
| 2 · Learned | 14.28 | 15.07 | 14.76 | 55.26 | 2.37 | 0.50 |
| 2 · Fixed | 15.88 | 16.61 | 16.29 | 57.70 | 2.73 | 0.76 |

Fixed led Learned by 0.68 and 1.52 percentage points. Leaving one matched checkpoint out kept the lead positive in both seeds (0.56 to 0.83 and 1.33 to 1.66 points). Fixed also led Dense by 0.26 and 1.08 points. The only two-point test that passed was Fixed over Solo, by 2.03 and 2.62 points. That threshold was sensitive to the saves in seed 1. Omitting 55k reduced its margin to 1.60 points.

Unseen +16 accuracy at each checkpoint, in percent.

| Seed and arm | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Solo | 14.95 | 14.07 | 16.70 | 14.90 | 12.05 | 15.03 |
| 1 · Learned | 15.93 | 15.19 | 16.65 | 15.71 | 15.84 | 16.50 |
| 1 · Fixed | 17.20 | 16.09 | 17.62 | 16.30 | 16.24 | 16.42 |
| 2 · Solo | 13.04 | 14.99 | 12.85 | 13.04 | 14.86 | 13.20 |
| 2 · Learned | 15.13 | 15.25 | 14.66 | 14.56 | 13.85 | 15.13 |
| 2 · Fixed | 15.98 | 16.46 | 16.53 | 15.91 | 16.36 | 16.48 |

![First of nine held-out forecasts with the chosen IDs for each block](images/forecast.png)

## How much does choosing the right pair matter?

At 60k, take the four-block sequence of ranked pairs that one starting point would normally use and give it to a different start in the same recording and assignment. Four random cycles keep the number of selections of each predictor at each rank. Mixing weights stay at the receiving start. The imposed choices come from the original forecasts, while subsequent inputs come from the new forecast's own predicted history. A two-point advantage over reassignment in both seeds would indicate useful routing.

| Seed and gate | Normal +16 (%) | Reassigned +16 (%) | Normal − reassigned (pp) | Pairs changed (%) |
|---|---:|---:|---:|---:|
| 1 · Learned | 16.50 | 15.57 | 0.93 | 97.66 |
| 1 · Fixed | 16.42 | 17.11 | -0.69 | 98.94 |
| 2 · Learned | 15.13 | 15.00 | 0.13 | 96.77 |
| 2 · Fixed | 16.48 | 16.51 | -0.02 | 99.19 |

Reassigning almost all the fixed gate's pairs did little harm. In seed 1 all four reassignments scored higher on unseen combinations. The learned gate had a modest advantage over its reassigned schedules. These results leave open whether the benefit over Solo came from spreading updates among more predictors, averaging predictions, or choosing particular predictors.

## Who contributes?

![Selection frequencies of the 20 private predictors, across both training seeds](images/usage.png)

The effective count is the exponential of entropy of selection frequencies. Uniform use gives 20. The peak share is the busiest ID's fraction of both selection slots combined. The top weight is the average share of the mixture assigned to the stronger of the two votes. Forecast readings cover all four blocks and all assignments at 60k.

| Seed and gate | Trained IDs | Effective training | Effective forecast | Forecast peak (%) | Top weight (%) |
|---|---:|---:|---:|---:|---:|
| 1 · Learned | 20 | 17.66 | 14.54 | 12.48 | 80.30 |
| 1 · Fixed | 20 | 17.44 | 17.24 | 13.45 | 56.83 |
| 2 · Learned | 20 | 18.89 | 16.03 | 13.37 | 84.93 |
| 2 · Fixed | 20 | 18.46 | 18.64 | 9.65 | 56.42 |

## Did the first assignment survive?

We required an advantage of two points over Dense at 20k and a decline of at most two points from that checkpoint to the late mean in both seeds. The last column counts switch hits still correct at exactly 60k among targets Dense missed.

| Seed and arm | 20k (%) | 20k − Dense (pp) | Change to late mean (pp) | Kept at 60k |
|---|---:|---:|---:|---:|
| 1 · Solo | 14.26 | -0.07 | -0.75 | 34 of 115 |
| 1 · Learned | 16.17 | 1.84 | -1.13 | 35 of 108 |
| 1 · Fixed | 16.11 | 1.78 | -0.45 | 41 of 101 |
| 2 · Solo | 14.20 | -0.20 | -0.99 | 48 of 118 |
| 2 · Learned | 13.94 | -0.46 | 0.34 | 36 of 106 |
| 2 · Fixed | 15.98 | 1.58 | -0.10 | 59 of 115 |

The fixed gate's accuracy stayed within half a point of the switch score in both seeds. Neither seed acquired the required two points initially. The original Dense predictor had already seen this assignment, and many of the corrections disappeared. Stable average accuracy alone gives limited evidence about retention.

## Method

**Fixed** is called Random in the files. It uses the same initial 6,144-input linear gate and the same 20 complete pretrained Transformers as **Learned** (Twenty). The frozen encoder maps the previous 24 frames to six grids of 4 × 4 locations with 64 channels. The gate scores spatially centered and normalized grids, selects its top two IDs and mixes their predicted changes with softmax weights. Both winners see the entire original encoded history. Add the mixture to the last code, then decode eight frames. No shared Transformer runs. The decoder is frozen.

Only the two winners receive updates to their private weights and AdamW state. Fixed has no gate optimizer, balancing penalty or running load feedback. Its random matrix stays fixed for the whole run. Learned trains its gate and uses the original load penalty. Solo has a single trainable predictor. Dense has frozen weights throughout. We reused the three original controls from vm-00214 and vm-00207. All arms start from the same Dense checkpoint for that seed.

Each arm and seed uses 120 episodes of 500 ticks. This repeats Dense's original footage. Training uses a single 32-frame window per eligible tick with no sampled replay. Adjacent windows overlap by 31 frames. In each of 56,280 updates we train on the newest eight targets using latent and decoded pixel mean squared error. AdamW uses a learning rate of 0.00003 and zero weight decay.

Learning is off at evaluation. Each forecast advances four blocks on its own predicted codes. The [pixel detector](../dev/composite_score.py) needs the correct shade within two pixels of a target's center and at least half the target visible. Missed detections count as misses. Joint accuracy needs all three squares eligible and correct. We use 128 starts per assignment and recording, giving equal weight to recordings 1001 and 3001–3003, assignments in each group, and checkpoints in each period. The final exam stayed closed.

## Reproduction and checks

From this directory use an empty local output folder and the original data archives. PCI devices 0 and 1 trained seeds 1 and 2 on the RTX 3090 and RTX 4090, respectively. Scoring used the 4090. The recorded environments use PyTorch 2.14.1+cu130 and CUDA 13.0.

```bash
export DATA="$HOME/data/research/visual-motor-agent"
export PREVIOUS="$DATA/exp_00207" TWENTY="$DATA/exp_00214" MIXED="$DATA/exp_00170"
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

The two training streams and first pair choices matched the earlier learned runs. All 14 saved gates matched their initialization. All first-block choices and mixing weights from the fixed gate agreed across the seven checkpoints. The CPU audit rescored 552,960 frames in 60 archives and checked the choices, training clocks and comparisons. An independent reading matched the summary. A decoded-video check matched all three movies to the recorded inputs, choices and forecast panels. The outputs are in `~/data/research/visual-motor-agent/exp_00215/`.

A clean export of `exp/vm-00215` matched the recorded source and configuration hashes, passed all 256 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, routes, retention readings, continuous choices and movie sources. The summary, all three figures and videos matched byte for byte. The two training runs were not repeated.

## Next

The owner requested both a longer run and a time-based control. Task 00231 continues both banks and Solo to 480k. Task 00232 picks a pair uniformly every 16 ticks with equal weights.
