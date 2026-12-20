# vm-00214 · Can two of twenty Transformers predict a whole scene?

**Complete · 2026-12-20.** Source `exp/vm-00214` · [Task 00229](../tasks/00229-twenty.md) · [Model](../dev/twenty_model.py) · [Forecasts](../dev/twenty_eval.py) · [Tables](../dev/twenty_tables.py) · [Audit](../dev/twenty_check.py) · [Videos](../dev/twenty_media.py) · [Makefile](Makefile)

**Two of twenty full Transformers beat one trainable Transformer in both seeds, but keeping the original model frozen still scored higher.** On unseen combinations 16 frames ahead, the late means were 15.37% for Twenty, 14.14% for Solo and 15.80% for frozen Dense. All 20 predictors participated, although swapping pairs between clips had little effect on accuracy in the second seed.

**The pair switches inside a world.** On familiar moving squares the same pair stayed active on 84% of ordinary steps. On Breakout and Discs the pair changed more often near a scene change. This is a two-seed pilot, with continuous video from seed 1.

## When do the Transformers switch?

- [Breakout and Discs](/home/user/data/research/visual-motor-agent/exp_00214/videos/switch.mp4) alternates between two unfamiliar worlds. The first switch is about 10.4 seconds in.
- [Moving squares](/home/user/data/research/visual-motor-agent/exp_00214/videos/shades.mp4) alternates between familiar shade assignments 0 and 1. All object paths and occlusions continue through the change.
- [Forecast comparison](/home/user/data/research/visual-motor-agent/exp_00214/videos/forecast.mp4) shows the true future, frozen Dense, Solo and Twenty for the same nine crossing examples used previously. Watch the two IDs selected for each eight-frame forecast block.

![The 20 Transformer IDs, weights, change counts and timeline for Breakout and Discs](images/switch.png)

The two continuous clips show seed 1 at 60k on recording 1001, copy 0. Each has four uninterrupted 125-frame visits at 12 fps. The first 23 frames fill the input. At every subsequent tick the two lit squares show the actual predictors selected for the following eight frames. The runner-up can become the leader without a change of pair. A change here requires at least one new ID.

Within a visit, both consecutive 24-frame inputs fit in that visit. The transition period includes the first 24 observations of each new visit, ending when the current input is entirely new and the preceding one still contains an earlier frame. These two clips are illustrations from one seed.

| Input | Within a visit | During transitions | IDs used |
|---|---:|---:|---:|
| Breakout and Discs | 78 of 404 (19.3%) | 23 of 72 (31.9%) | 19 |
| Moving squares | 64 of 404 (15.8%) | 12 of 72 (16.7%) | 15 |

At the first transition in the Breakout and Discs clip, the input switches at frame 126. IDs 16 and 1 keep running until frame 130, when 3 replaces 1. Across the three cuts, the first new pair appeared on the fifth, third and second observations of the new visit. The corresponding counts on moving squares were 11, 14 and 4. No cut immediately changed the unordered pair. The pair also changes elsewhere, so these timings alone cannot establish world recognition.

## Prediction accuracy

Solo continues training one full Transformer. Dense is the frozen starting point. Local uses the small per-tile corrections from vm-00212. The first mapping of shades to motions disappears at 20k. Two current mappings alternate thereafter. Three unseen mappings are reserved for evaluation.

The primary test averages six checkpoints from 35k to 60k. We asked for at least two percentage points over both Solo and frozen Dense on unseen combinations 16 frames ahead, in both seeds. The table reports percentages. The last three columns give shorter, longer and all-three-object comparisons on those unseen combinations.

| Seed and predictor | First +16 | Current +16 | Unseen +16 | Unseen +8 | Unseen +32 | Joint +16 |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Dense | 14.33 | 16.54 | 16.39 | 53.81 | 2.87 | 0.34 |
| 1 · Solo | 13.51 | 15.04 | 14.62 | 51.26 | 2.67 | 0.25 |
| 1 · Twenty | 15.04 | 16.36 | 15.97 | 52.91 | 2.87 | 0.24 |
| 1 · Local | 15.14 | 16.50 | 16.65 | 54.01 | 2.72 | 0.28 |
| 2 · Dense | 14.40 | 15.39 | 15.21 | 55.85 | 1.95 | 0.54 |
| 2 · Solo | 13.21 | 13.93 | 13.66 | 54.51 | 2.10 | 0.35 |
| 2 · Twenty | 14.28 | 15.07 | 14.76 | 55.26 | 2.37 | 0.50 |
| 2 · Local | 14.79 | 16.59 | 16.16 | 57.36 | 2.34 | 0.47 |

Twenty's advantage over Solo was 1.35 and 1.10 percentage points. The deficit to Dense was 0.42 and 0.45 points. Neither comparison cleared the two-point threshold. Leaving out one matched save at a time kept the lead over Solo positive (0.87–1.63 and 0.90–1.52 points) and the difference to Dense negative in both seeds. The earlier local correction model averaged 16.40%. That comparison also changes the learning rate and which parts of the system learn.

Unseen +16 accuracy at each checkpoint, in percent.

| Seed and predictor | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Twenty | 15.93 | 15.19 | 16.65 | 15.71 | 15.84 | 16.50 |
| 1 · Solo | 14.95 | 14.07 | 16.70 | 14.90 | 12.05 | 15.03 |
| 2 · Twenty | 15.13 | 15.25 | 14.66 | 14.56 | 13.85 | 15.13 |
| 2 · Solo | 13.04 | 14.99 | 12.85 | 13.04 | 14.86 | 13.20 |

![One of the held-out crossings with selected Transformer IDs over the four blocks](images/forecast.png)

The example uses seed 1, recording 1001 and assignment 3. The yellow corners show the bouncing square's true position for comparison. The detector receives only forecast pixels.

## Does the choice help?

At the single 60k checkpoint we moved the four-block sequences of ranked pairs between different starts of the same recording and assignment. Four random cycles preserved the number of selections of each ID at each rank. The receiving forecast kept its original mixing weights and rolled forward on its own predicted codes with the imposed schedule. These are unseen +16 scores. We asked for a two-point lead over the mean reassigned score in both seeds.

| Seed | Normal (%) | Reassigned (%) | Gain (pp) | Gain by draw (pp) | Pairs changed (%) |
|---|---:|---:|---:|---:|---:|
| 1 | 16.50 | 15.57 | +0.93 | +0.43 to +1.51 | 97.66 |
| 2 | 15.13 | 15.00 | +0.13 | -0.33 to +0.77 | 96.77 |

Almost every pair changed, yet the lead was less than one percentage point in both seeds. In seed 2 reassignment scored higher in two of the four draws. This gives weak evidence that particular predictors need to match particular histories. It leaves open a simpler explanation for Twenty's advantage over Solo. Each private predictor receives fewer updates, and averaging two forecasts can help even when the exact choices matter little.

## How much of the bank was used?

Each update selects two distinct IDs, so even use means each Transformer participates in 10% of updates. The [heatmap](../dev/twenty_figure.py) shows participation per 1,000 ticks. The orange line marks the end of the first assignment.

![Per-Transformer training participation in each 1,000 ticks](images/usage.png)

The table counts each selection once. The peak share uses both selection slots as its denominator, so equal use would give 5%. The effective count is the exponential of the entropy of the selection shares. It equals 20 for uniform use. The last column measures how much of the mixture the top-ranked predictor receives on average. Forecasts include all four blocks at all starts and assignments.

| Seed and phase | IDs used | Effective count | Peak share (%) | Top weight (%) |
|---|---:|---:|---:|---:|
| 1 · Training | 20 | 17.66 | 11.23 | 74.48 |
| 1 · 60k forecast | 20 | 14.54 | 12.48 | 80.30 |
| 2 · Training | 20 | 18.89 | 8.50 | 80.10 |
| 2 · 60k forecast | 20 | 16.03 | 13.37 | 84.93 |

Every predictor participated in both runs. Selection counts during training ranged from 2,110 to 12,635 in seed 1 and 2,026 to 9,565 in seed 2. At the 60k exam, seed 2 used ID 7 just once in 24,576 selections. Across the 15 pairs of shade assignments for matched trajectories, recoloring alone changed the first chosen pair in 51.97% and 29.65% of comparisons. Sensitivity to appearance does not establish specialization by motion.

## What remained of the first assignment?

The first assignment disappears at 20k. To count as retention we required an initial advantage of at least two percentage points over Dense and a later loss of at most two points in both seeds. The last column counts individual 20k hits still correct at exactly 60k, restricted to targets Dense missed.

| Seed and predictor | 20k (%) | 20k − Dense (pp) | Late mean (%) | Change (pp) | Kept at 60k |
|---|---:|---:|---:|---:|---:|
| 1 · Solo | 14.26 | -0.07 | 13.51 | -0.75 | 34 of 115 |
| 1 · Twenty | 16.17 | +1.84 | 15.04 | -1.13 | 35 of 108 |
| 2 · Solo | 14.20 | -0.20 | 13.21 | -0.99 | 48 of 118 |
| 2 · Twenty | 13.94 | -0.46 | 14.28 | +0.34 | 36 of 106 |

The first-assignment mean for Twenty ended 1.13 points below its switch score in seed 1 and 0.34 above in seed 2. Neither seed acquired a two-point gain at the switch. Only about a third of Twenty's switch hits that Dense missed survived to 60k. The stable aggregate in seed 2 therefore gives little assurance that the same new correct predictions persisted.

## What runs on each forecast?

In [vm-00213](../00213-slow/README.md) a shared Transformer always ran and small networks corrected individual tiles. Here **no Transformer runs before selection**. The only shared neural components in Twenty are the image encoder, the router and the image decoder.

1. The frozen encoder converts 24 frames into six grids of 4 × 4 tiles with 64 numbers each.
2. For the router only, subtract each channel's spatial mean in each grid. Normalize the 6,144 flattened numbers together and use a linear layer to score 20 predictors. Take the top two and normalize their scores with a two-way softmax.
3. Each winner sees the full original encoded history. It has its own six layers of attention and feed-forward networks, projections, positions and normalization parameters. Each proposes two future grids as changes from the last observed grid.
4. Weight the two changes, add their sum to that last grid and decode eight future frames. For a longer forecast, append those two predicted grids, drop the oldest two and select again. No true future frames enter the rollout.

We asked whether this competition helps prediction and protects earlier learning. **Solo** trains a single full Transformer on the same history. **Dense** keeps the initial predictor frozen. **Local** is the archived [vm-00212](../00212-latest/README.md) correction model with the same 60k budget. It used a different architecture and learning rate. Solo is the matched training control.

## Training

Both seeds start from their own [vm-00207 Dense](../00207-composite/README.md) checkpoint at 60k. The 20 private copies start identical to Solo, each with fresh optimizer state. The encoder and decoder stay frozen. The same 60,000 training frames appear again in order, with no sampled replay during this experiment. Dense already saw all three training assignments. This tests continued adaptation.

Each 500-frame episode gives 469 updates. Each tick with a complete window trains on its last 32 frames, using the first 24 as input and the last eight as targets. Adjacent windows overlap by 31 frames. The three squares bounce, orbit and curve. Their shades follow assignment 0 for 20k ticks, then alternate between assignments 1 and 2 every episode. Each training assignment contributes 18,760 updates per arm and seed.

We minimize mean squared error on the predicted codes plus mean squared error on decoded pixels. Both arms use AdamW at 0.00003 with zero weight decay, chosen for continued training. Twenty also trains its gate at that rate. A load penalty adds 0.0001 times 20 times the dot product of the 20 softmax probabilities with the recent shares of selections. The shares start uniform and move 1/256 of the way to the latest allocation after each update. They affect training only. No world labels, switch signal or reward reach the gate.

Only the winners advance their weights, Adam moments and update counts. To reuse a CUDA graph, we copy the selected rows into two fixed workspaces and write them back after each step. For batched forecasts, we group histories by selected ID and run each Transformer only on its assigned histories.

## What counts as a hit?

We score pixels with learning disabled on the same four open recordings (1001 and 3001–3003), all six shade assignments and 128 starting points per recording and assignment. Assignments 3–5 recombine familiar shades and motions in unseen ways. The [detector](../dev/composite_score.py) must find the right shade within two pixels of the true center of an object at least half visible. A missing detection counts as a miss. A joint hit requires all three squares to be eligible and correct. We weight recordings equally, assignments within groups equally and saves within a period equally. The same underlying trajectories recur across assignments and saves. The final exam stayed closed.

## Storage and training speed

Each Transformer owns 2,699,200 parameters. The frozen codec has 1,414,148 and the router has 122,900. Twenty stores 55,521,048 parameters and uses 6,935,448 per eight-frame prediction, including the codec and gate. That activates 10% of the predictor bank. Solo stores and uses 4,113,348 parameters.

| Training GPU | Seed | Solo updates/s | Twenty updates/s |
|---|---:|---:|---:|
| RTX 3090 | 1 | 421.4 | 205.4 |
| RTX 4090 | 2 | 577.8 | 272.9 |

These are measured online training rates through the last update. They include graph setup, synchronization and earlier checkpoint writes. They exclude final serialization. They measure the cost of this implementation, including moving weights and optimizer state for each pair.

## Reproduction and checks

Use the two project Python environments and an empty local output directory. Run these targets from the experiment directory. PCI device 0 trained seed 1 on the RTX 3090 and device 1 trained seed 2 on the RTX 4090. All scored forecasts used device 1. Both devices used PyTorch 2.14.1+cu130 and CUDA 13.0. Exact checks require the same devices and software.

```bash
export DATA="$HOME/data/research/visual-motor-agent"
export PREVIOUS="$DATA/exp_00207" LATEST="$DATA/exp_00212" MIXED="$DATA/exp_00170"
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

`PREVIOUS` supplies the initial weights, reference forecasts and recorded examples. `LATEST` supplies the earlier local corrections for comparison. `MIXED` supplies the continuous world stream. Checkpoints, logs, source hashes, routing traces, scored frames and movies are under `~/data/research/visual-motor-agent/exp_00214/`.

On each GPU both implementations matched the reference with independently instantiated predictors over 16 fixture steps, including weights and both Adam moments. In the lives, all 225,120 training windows and the per-predictor clocks matched the logs. The CPU audit rescored 479,232 frames across 52 archives, including the old references and forced schedules. At 60k, imposing each original schedule reproduced the original pixels. A separate decoded-video audit checked both routing displays and the forecast comparison.

A clean export of `exp/vm-00214` matched the recorded source and configuration hashes, passed all 242 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, routes, retention readings, continuous choices and movie sources. The summary, all three figures and videos matched byte for byte. The four full training runs were not repeated.

## Next

Test the same 20 predictors with the gate frozen at its random initialization. Use the same initial gate as in Twenty and keep two active Transformers and the same training stream. Compare the selection counts as well as the +16 scores. This would ask how much learning the router adds beyond dividing updates among predictors and mixing two forecasts. Reassignment at evaluation alone cannot answer that training question.
