# vm-00201 · Can prediction error decide which half learns?

**Complete · 2026-12-19.** Source `exp/vm-00201` · [Task 00216](../tasks/00216-learning-mask.md) · [Makefile](Makefile) · [Trainer](../dev/learning_mask.py) · [Scorer](../dev/learning_mask_eval.py)

**The rule preserved an existing division of work. It failed to create one from scratch.** In both random starts, the first winner received every example from tick 32 through tick 60,000. The other half received no gradient updates. With already specialized halves, automatic assignment agreed with the intended world on every example drawn entirely from one world.

**Neither start passed the full test.** In the continuation, the largest gap between automatic and known-world learning was 1.26 percentage points across eight +16 phase means. Both versions lost accuracy relative to their shared starting checkpoint. In the random starts, specialization failed and ball prediction remained below the planned minimum.

![Where the newest examples and replay draws went over the course of both starts](images/assignments.png)

The top rows start with specialized weights (Warm). The bottom rows start from random weights (Cold). Blue and gold indicate the two halves. Each bar counts the newest examples from one world in one visit. The columns at right include the final 12,000 ticks, with replay classified by the original example's world.

### Mean accuracy 16 frames ahead

Each entry averages the two seeds, six saved checkpoints and four open recordings. Auto assigns examples and selects the forecast path by recent prediction error. Known uses world labels for both. The decisions below test each phase and seed separately.

| Starting weights | Ball, Auto | Ball, Known | Food, Auto | Food, Known |
|---|---:|---:|---:|---:|
| Trained, 24k more ticks | 76.53% | 76.62% | 24.36% | 24.58% |
| Random, 60k ticks | 1.69% | 6.51% | 11.18% | 6.95% |

## Did the halves specialize from scratch?

**One half took every example in each run.** This started on the first complete window. At tick 32 there was only one window in memory, so the seven replay draws were identical to the newest example. No tie occurred in either automatic run.

| Seed | First world | Initial pixel RMSE, A | Initial pixel RMSE, B | Examples sent to A | Examples sent to B | Optimizer steps, A / B |
|---|---|---:|---:|---:|---:|---:|
| 1 | Breakout | 105.22 | 102.81 | 0 | 479,752 | 0 / 59,969 |
| 2 | Discs | 97.67 | 98.62 | 479,752 | 0 | 59,969 / 0 |

This includes every replay draw and every switch. The losing half finished with its original weights, zero optimizer steps and no moments. Its fixed-input forecast stayed identical at every visit boundary. Both seeds exceeded the 99% monopoly threshold in the final 12k ticks. Allowing the two roles to swap cannot rescue specialization when only one half learns.

For comparison with the fixed labels in Known, the winning half disagreed with the last frame’s label on 434 of 899 newest mixed windows in each seed. On mixed replay draws it disagreed on 2,765 of 5,945 in seed 1 and 2,695 of 5,888 in seed 2. Neither run learned two roles, so these counts describe agreement with the original assignment only. The archive’s `events.json` includes per-visit counts for all eight runs.

The first winner kept getting opportunities to improve. The other path had no opportunity to improve. The outcomes are consistent with that feedback loop. We did not test whether changing the first winner would change the outcome.

### What did the winning half learn?

The same winning path was chosen for all 12,288 regular forecast origins in each automatic run. It did learn to predict food. At +16 the four food phase means were 10.68–11.78%, all above the 10% floor and above their Known controls. Ball accuracy was 0.00–4.13%, below the 20% floor in all four cases. Known also had low ball accuracy in its phase means. The last checkpoint looked better for Known, which is why the distinction between a single endpoint and the three-cycle test matters.

At 60k, averaging the two seeds, Auto put 3.57% of balls and 13.96% of food targets within two pixels. Known scored 20.15% and 11.43%, respectively. The higher food score in Auto does not establish transfer between worlds. The winning path trained on every example and had a different update history.

## Could the trained halves keep learning without labels?

**The assignments survived.** For the two automatic continuations combined, all 378,561 examples lying entirely within one world went to the same path as in vm-00199. That includes the newest window and every replay draw. All four specialization rates in each seed were 100% over the final 12k ticks. Both seeds passed the 95% test.

There were 436 disagreements with the control across 383,504 assignments. All occurred among the 4,943 windows spanning a switch. In these windows the control assigns the entire example by its last frame, even if most of the history shows the previous world. A disagreement here describes a difference in rules. There is no uniquely correct label for all 32 frames.

| Warm Auto | Newest crossing a switch | Disagreements | Replay crossing a switch | Disagreements | Total ties |
|---|---:|---:|---:|---:|---:|
| Seed 1 | 341 | 34 | 2,130 | 184 | 0 |
| Seed 2 | 341 | 43 | 2,131 | 175 | 0 |

**Forecast accuracy fell in both treatments.** The table compares +16 accuracy by most recent world. Each row averages the four open recordings and three sampled cycles for one seed. Original is the vm-00199 checkpoint used to start the run, with equal prior exposure to both worlds.

| Target | Seed | Last visit | Auto | Known | Original | Auto − Known, points | Auto − original, points |
|---|---:|---|---:|---:|---:|---:|---:|
| Ball | 1 | Breakout | 77.39% | 77.42% | 84.06% | −0.03 | −6.67 |
| Ball | 1 | Discs | 77.26% | 76.86% | 84.06% | +0.40 | −6.80 |
| Ball | 2 | Breakout | 71.85% | 73.10% | 84.16% | −1.26 | −12.31 |
| Ball | 2 | Discs | 79.63% | 79.07% | 84.16% | +0.56 | −4.52 |
| Food | 1 | Breakout | 23.86% | 24.19% | 29.64% | −0.33 | −5.78 |
| Food | 1 | Discs | 25.47% | 25.78% | 29.64% | −0.31 | −4.17 |
| Food | 2 | Breakout | 25.23% | 25.11% | 32.76% | +0.11 | −7.54 |
| Food | 2 | Discs | 22.88% | 23.26% | 32.76% | −0.37 | −9.88 |

Differences use unrounded values. Auto was within 1.26 points of Known in every row, passing the three-point comparison. It fell 4.17–12.31 points below its starting accuracy, failing the second requirement in every row. Known fell 3.86–11.06 points. At the 12,288 regular exam origins per Warm run, choosing by past error always agreed with the known world, including when checking the saved errors of the controls.

Both treatments changed replay relative to vm-00199. They started a fresh buffer, sampled across both worlds, included windows spanning switches and often updated both halves on one tick. The decline with labels means that incorrect automatic assignments alone cannot explain the shared drop. These runs cannot tell us how much each change contributed or how much is ordinary checkpoint variation.

## Forecast checks across visits

The planned decision uses each seed and last world separately. The figure shows those means. Warm Auto had to stay within three percentage points of Known and its own starting accuracy or better. Cold Auto had to stay within three points of Known or better and reach at least 20% for balls and 10% for food in each row.

![Sixteen phase means with supplied and automatic routing, original accuracies and the two minimum scores](images/forecasts.png)

### +16 accuracy through training

Each cycle row averages both seeds and both saved checkpoints in that cycle. The final rows use only the last checkpoint of each run, when both worlds had equal exposure. Values are percentages.

| Start | Ticks | Ball, Auto | Ball, Known | Food, Auto | Food, Known |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm | 14k and 16k | 76.06 | 75.49 | 23.78 | 24.32 |
| Warm | 18k and 20k | 78.69 | 78.86 | 24.06 | 24.28 |
| Warm | 22k and 24k | 74.85 | 75.49 | 25.24 | 25.16 |
| Warm | 24k | 68.31 | 70.54 | 27.00 | 26.81 |
| Cold | 38k and 40k | 0.00 | 0.45 | 8.35 | 4.48 |
| Cold | 46k and 48k | 0.67 | 3.34 | 11.06 | 5.93 |
| Cold | 58k and 60k | 4.41 | 15.74 | 14.14 | 10.42 |
| Cold | 60k | 3.57 | 20.15 | 13.96 | 11.43 |

### Other horizons and detection checks

Each row below averages both seeds, the six checkpoints and four recordings. All columns except area are percentages. Misses count absent detections at +16. Centre uses the alternate food centre reader at +16. Area averages the median painted area relative to true area among detected food discs at +16.

| Start | Rule | Ball +8 | Ball +32 | Ball missed | Food +8 | Food +32 | Food missed | Centre | Area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm | Auto | 86.61 | 49.61 | 12.82 | 64.87 | 3.25 | 5.81 | 24.22 | 0.98 |
| Warm | Known | 86.86 | 50.16 | 13.10 | 64.96 | 3.19 | 5.58 | 24.46 | 0.98 |
| Cold | Auto | 2.65 | 0.69 | 93.46 | 47.76 | 1.31 | 21.50 | 11.02 | 0.94 |
| Cold | Known | 9.89 | 3.42 | 87.42 | 45.21 | 0.69 | 37.51 | 6.75 | 0.90 |

### How much of the model learned?

The A columns show the share of training examples assigned to A across the full run or the last 12k ticks, including replay and mixed windows. Steps count new optimizer updates, excluding any steps restored from vm-00199.

| Start | Rule | Seed | A share, all | A share, last 12k | Steps A | Steps B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm | Auto | 1 | 57.97% | 52.14% | 23,922 | 21,842 |
| Warm | Known | 1 | 57.96% | 52.15% | 23,924 | 21,845 |
| Warm | Auto | 2 | 41.79% | 47.39% | 21,820 | 23,921 |
| Warm | Known | 2 | 41.81% | 47.39% | 21,825 | 23,922 |
| Cold | Auto | 1 | 0.00% | 0.00% | 0 | 59,969 |
| Cold | Known | 1 | 53.84% | 50.79% | 59,813 | 57,686 |
| Cold | Auto | 2 | 100.00% | 100.00% | 59,969 | 0 |
| Cold | Known | 2 | 46.17% | 49.38% | 57,661 | 59,786 |

The controls split most batches. In Cold Auto only one optimizer ever stepped. The treatments match the number of training examples and ticks, but the rule changes how many parameters move and how often.

## How an example chooses where to learn

The fixed random partition from [vm-00199](../00199-routed-mask/README.md) gives A and B 2,056,674 parameters each. When one path runs, every weight, bias and normalization parameter belonging to the other path is zero in the working model. Both halves keep their own weights, AdamW moments and clocks.

1. **Observe.** Once 32 frames have arrived, take the newest 32-frame window plus seven uniform draws, with replacement, from all complete windows so far. There is one replay history. It crosses every world switch.
2. **Choose.** Both paths predict each example's final eight frames from its first 24. The targets have already arrived. **Auto** chooses the lower sum of squared grayscale pixel errors for each example, with exact ties going to A. It repeats the comparison on every replay draw, before either optimizer steps. **Known** uses the world of the last frame of each example, A for Breakout and B for Discs.
3. **Update.** Take one step per nonempty group of winners on its mean loss. Each example contributes gradients to one half. A tick with winners on both sides advances both clocks once. A half that wins nothing on that tick takes no step, including momentum. A single winner can therefore trigger a full optimizer step. The fraction of examples won and the number of steps measure different things.

[Eight](../dev/latent_wm.py) encodes four frames per clip and predicts two clips per transformer pass. The [joint training objective](../dev/cadence.py) updates the encoder and decoder on reconstruction and predicted pixels, and the predictor on latent and predicted pixel errors. The discrete choice receives no gradient. AdamW uses learning rate 0.0003 and zero weight decay. The [trainer](../dev/learning_mask.py) uses the same optimizer and network configuration in all runs.

### Streams and controls

Seed 1 starts in Breakout and seed 2 in Discs. Worlds alternate in 2,000-frame visits. While away, each world pauses. The observer and replay buffer keep a continuous history. The first 31 windows ending after a switch contain both worlds. They participate in training. We exclude these mixed windows when testing specialization and include them when testing for a monopoly.

- **Warm** restores the vm-00199 checkpoint at 240k including optimizer states and clocks. Each world resumes at local frame index 120,000 on the [long recordings](../00196-returns/README.md). Run for 24k more ticks. Both treatments start with a fresh replay buffer. The comparison with the old checkpoint includes the changed replay protocol.
- **Cold** starts from the original random weights and frame index zero, with fresh optimizer states. Run for 60k ticks. Either half can specialize in either world. No balancing or forced exploration.

Both treatments of each start and seed see identical images, replay draws and histories. The two starts differ in exposure and training duration. Compare each with its own Known control. These are pilots with two seeds, a single partition and two visually distinct worlds. Starting order and seed vary together.

### Frozen exams

At each saved checkpoint the [scorer](../dev/learning_mask_eval.py) tests both worlds. Auto uses the [vm-00200 selector](../00200-automatic-mask/README.md) on the 32 frames ending at each forecast origin. Known gets the true path. The selected path then uses the most recent 24 frames and stays fixed for the forecast. It feeds latent predictions back to reach +32, with one pass per eight frames and deterministic `mode` decoding on unrounded codes. The comparison measures the complete learning and prediction rules together.

Use the 256 regular starts of each open recording (1001 and 3001–3003). Recording 2001 remains closed. The object score counts visible targets found within two pixels, with missing detections counted as failures. A ball absent from the real frame is excluded. Across four recordings each checkpoint has 1,010 visible balls and 2,048 food targets at +16. Give each recording and sampled cycle equal weight. These exams have uninterrupted histories within a world. Errors during switches are counted separately in training.

## Watch the forecasts

`~/data/research/visual-motor-agent/exp_00201/videos/learning.mp4` compares the actual continuation, Known and Auto. Each scene shows 24 input frames, the two recent prediction errors for Auto, its choice and the next 32 frames. Outlines mark true positions. The 64-second movie uses the final checkpoints of seed 1, the first four regular starts in copy 0 of recording 1001 and both worlds.

## Next

For learning from scratch, give the idle path a chance when the active path encounters a sustained increase in error. A direct test would temporarily send those surprising examples to the idle half, then let the two compete again. Track whether the halves learn distinct skills and whether both still predict well. Equal traffic alone would be insufficient.

For the continuation, isolate the shared drop before changing the selector. First compare with a continuation that preserves vm-00199's two original replay histories and update schedule. That control would still need world labels. It would show how much of the decline persists without the change of training protocol.

## Reproduction

Run from this directory with the project's GPU and CPU Python environments. The [Makefile](Makefile) uses `PREVIOUS` for vm-00199 (partition, restored states, metadata, boundaries and original scores), `TAPES` for vm-00196 (long recordings) and `MIXED` for vm-00170 (open recording fingerprints and target availability). All three default to the data folder. Use local copies for speed.

```sh
export OUT="$(mktemp -d)"
make prepare
make test
make parity CARD=0
make train CARD=0
make -j4 score THREADS=4
make tables
make check
make media THREADS=4
```

The production run used the RTX 3090 and four CPU threads per scoring process. The CPU workers used `learning_mask_eval.py --follow` to read completed checkpoint pairs during training. The sequential commands use the same checkpoints afterward.

The [GPU parity test](../dev/learning_mask_parity.py) compares against two independent masked copies through all nine batch splits and two reloads. The [training audit](../dev/learning_mask_check.py) rebuilds the replay origins and streams, checks the initial state, visit clocks, inactive paths, effective checkpoints and terminal weights and optimizer states. The [independent recount](../dev/learning_mask_recount.py) verifies choices, joins to selected forecasts, object readings, phase means and decisions. The [movie](../dev/learning_mask_media.py) checks its examples against saved forecasts. Raw data, checkpoints, logs, source and digests are archived in `~/data/research/visual-motor-agent/exp_00201/`.
