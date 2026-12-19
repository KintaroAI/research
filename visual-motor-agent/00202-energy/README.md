# vm-00202 · Can a training budget create two specialists?

**Complete · 2026-12-19.** Source `exp/vm-00202` · [Task 00217](../tasks/00217-energy.md) · [Makefile](Makefile) · [Budget rules](../dev/energy.py) · [Trainer](../dev/learning_mask.py)

**Yes. Three rules produced separate specialists that kept their roles after the extra help ended.** Training both halves together for the first 500 batches gave a perfect split from scratch. Combining fatigue with guaranteed training for an idle half worked with or without protection for replay expertise. Fatigue alone, hunger alone and starting guarantees earlier on surprising examples all missed the target.

**None passed the full forecast test.** The joint start assigned every pure example correctly in the final 12k ticks, yet the two runs located only 24.36% and 3.96% of balls 16 ticks ahead at the final checkpoint. Applying the same joint start to trained specialists disrupted one of the two runs. The combined rule kept the trained roles in both runs, with accuracy close to ordinary competition.

We ran each of six rules for 60,000 ticks from scratch in two orders, then continued pretrained models for 24,000 ticks with the two rules that ranked highest on specialization. These 16 runs total 816,000 ticks. We used the same two controls as [vm-00201](../00201-learning-mask/README.md). Known receives world labels. Auto always gives each example to the better predictor. All new rules choose forecasts by raw error alone.

## Which rules created specialists?

Three of the six training rules cleared the 95% bar in both runs from scratch. The joint start produced a perfect split. Fatigue combined with hunger came second and adding replay protection came third. The protection rule cut the number of guarantees, but this pilot gives no clear advantage to the extra protection.

Each percentage is the **weakest assignment rate** in that seed over the final 12k ticks. Each run contributes four rates from the two worlds, each with new and replayed examples. We chose the two best distinct rules by the smaller of their two percentages, breaking ties by the mean and then letter. All six produced distinct training histories.

| Rule | Seed 1 | Seed 2 | Assignment after withdrawal | Pretrained test |
|---|---:|---:|---|---|
| A · Fatigue | 0.00% | 0.00% | One winner in both runs | |
| B · Hunger | 7.58% | 0.00% | Failed | |
| C · Joint start | 100.00% | 100.00% | A for Breakout, B for Discs | Yes |
| D · Combined | 97.28% | 98.57% | B for Breakout, A for Discs | Yes |
| E · Protect replay | 96.76% | 98.78% | B for Breakout, A for Discs | |
| F · Surprise | 1.54% | 0.93% | Failed | |

![Raw winners beside actual training assignments on the two worlds](images/assignments.png)

**Joint start.** Both paths saw the first 500 batches together, ending at tick 531, while the model was still watching the first world. From tick 532 onward, every training row went to its raw winner. During the final 12k ticks all 189,045 pure windows across both seeds went to the half associated with that world. That includes 23,628 newest windows and 165,417 replay draws. The joint start can work without exposing both paths to both worlds during the shared period.

**Fatigue and hunger.** Fatigue alone gave the otherwise losing half only 28 or 30 optimizer updates. Hunger alone gave both halves thousands of updates but still failed to separate the two worlds. Combining them produced a division of work in both orders. With replay protection the number of guaranteed newest rows fell from 1,000 to 200 in seed 1 and from 800 to 100 in seed 2. The weakest rate moved down in the first seed and up in the second.

**Surprise.** The early trigger accounted for 2,042 forced rows in seed 1 and 2,173 in seed 2, on top of the ordinary hunger guarantees. Starting a guarantee on a sudden error spike did not establish two specialists.

## Could the specialists predict what came next?

### From scratch

Accuracy is the percentage of visible targets predicted within two pixels at +16. Means average six checkpoints, four recordings and two seeds. Final uses only 60k, averaged over the same recordings and seeds.

| Training rule | Ball mean | Food mean | Ball final | Food final |
| --- | ---: | ---: | ---: | ---: |
| Known | 6.51 | 6.95 | 20.15 | 11.43 |
| Auto | 1.69 | 11.18 | 3.57 | 13.96 |
| Fatigue | 1.01 | 11.17 | 2.08 | 13.87 |
| Hunger | 0.14 | 6.32 | 0.25 | 11.01 |
| Joint start | 5.02 | 6.60 | 14.16 | 11.43 |
| Combined | 1.37 | 10.14 | 5.54 | 13.06 |
| Protect replay | 2.10 | 9.77 | 7.53 | 13.70 |
| Surprise | 0.03 | 6.47 | 0.05 | 10.96 |

The joint start gave the highest mean ball score among the six new rules. At 60k it reached the same food score as Known and trailed Known by 5.99 points on balls. Compared with Auto at that checkpoint, the joint start improved the ball average by 10.59 points and lost 2.54 points on food. The advantage on balls was uneven. Seed 1 reached 24.36% and seed 2 reached 3.96%.

At 60k, both joint-start runs picked half A at every Breakout origin and half B at every Discs origin on the open tests. The ball deficit cannot be fixed simply by supplying that mapping. Across six checkpoints the joint-start models failed to paint a detectable ball on 89.41% of eligible +16 targets. Known also struggled at this training length. Its 6.51% ball mean and 6.95% food mean across both seeds are below the planned 20% and 10% floors.

![Forecast accuracy by target, most recent world, seed and training rule](images/forecasts.png)

## What happened to existing specialists?

The combined rule kept the original assignment in both pretrained runs. Half A still covered Breakout and half B covered Discs. Across the final 12k ticks, the only exceptions on single-world windows were 21 replayed Discs examples in seed 2. With the joint start, the outcome depended on the run.

- **Seed 1, Breakout first.** The joint start retained the correct assignment on every pure example after withdrawal.
- **Seed 2, Discs first.** Half B took 95,212 of the final 96,000 examples including replay and mixed windows. A won only 104 of the 5,907 pure new Breakout windows and 294 of the 38,842 pure Breakout replay draws. This was a return to one dominant path.

The original vm-00201 continuation kept both roles without any extra rule. A joint start seems useful for establishing competition in a new model. Applying it to existing specialists risks disrupting their roles. The experiment cannot distinguish an effect of which world came first from an effect of the initial weights.

### Pretrained accuracy at +16

Means cover the six checkpoints of the continuation. Final uses the 24k endpoint. The starting models averaged 84.11% on balls and 31.20% on food.

| Training rule | Ball mean | Food mean | Ball final | Food final |
| --- | ---: | ---: | ---: | ---: |
| Known | 76.62 | 24.58 | 70.54 | 26.81 |
| Auto | 76.53 | 24.36 | 68.31 | 27.00 |
| Joint start | 38.70 | 24.37 | 38.26 | 25.15 |
| Combined | 76.06 | 24.35 | 70.20 | 26.51 |

**Joint start damaged the existing Breakout skill in seed 2.** Over six checkpoints the selected path scored 0.46% on balls. As an additional diagnostic, we read each half's saved forecasts on the same origins. The original Breakout half scored 0.00% and missed the ball entirely on 99.41% of eligible targets. The other half scored 0.48%. Forcing the original choice at inference would not have restored the skill. Seed 1 averaged 76.94% on balls.

**Combined preserved the division of work.** The eight +16 phase means differed from Known by −2.51 to +1.06 points. Every phase still fell short of the starting score by more than the allowed three points. The declines ranged from 4.36 to 13.56 points. Both Known and ordinary competition also declined in vm-00201. The experiment does not isolate the cause of that shared drop.

## Watch the forecasts

`~/data/research/visual-motor-agent/exp_00202/videos/energy.mp4` compares the actual future, Known, Auto and the joint start over 64 seconds. It uses the final checkpoints in seed 1, recording 1001, copy 0, first four regular origins in both worlds and both starts. The movie shows the more successful pretrained joint-start run. The failure in seed 2 is in the tables and charts.

## Next

Try the 500-batch joint start once on fresh weights, then let plain competition continue to 240k ticks. Compare it with a labeled control using the same shared replay and update schedule. This would test whether the specialist that learned to recognize Breakout eventually learns to follow the ball. Leave established specialists on plain competition for now. The unassisted pretrained control already kept both roles.

## What each rule changes

Each half owns 2,056,674 parameters of the [vm-00199 model](../00199-routed-mask/README.md). Both see the same observations through separate fixed 50% masks. Each has its own AdamW state. The [trainer](../dev/learning_mask.py) and [budget rules](../dev/energy.py) receive a batch of eight windows. The newest 32 frames occupy one row. The other seven rows come from the complete history up to the current tick, sampled uniformly with replacement. Replay windows compete again every time they appear.

Before either update, both halves forecast the final eight observed frames from the preceding 24. The smaller sum of squared byte errors wins, with ties going to A. These **raw wins** determine inference in every new run. The following rules may change which half learns from a training row.

| Rule | How a training opportunity is assigned |
|---|---|
| A · Fatigue | Multiply each error by one plus the half's fatigue. Fatigue starts at zero and changes by 1/256 per example, rising for each row received and falling for each row sent elsewhere. Clip to [0, 1] after each batch. After 32 batches entirely on one side, its cost doubles. |
| B · Hunger | If a half goes 500 ticks without the newest row, give it the next 100 newest rows at most. End this guarantee as soon as it wins one naturally, including on the first opportunity. Keep replay competitive. |
| C · Joint start | Both halves learn from the entire first 500 batches. Starting with batch 501 each example goes to its raw winner. |
| D · Combined | Use A and B together. The guarantee takes priority on the newest row. Even on the tick when the recipient wins naturally, it gets that row. |
| E · Protect replay | Use D, but defer the start of a guarantee while the idle half has won at least 70 of the previous 700 replay draws on raw error. Check again each tick. |
| F · Surprise | Use B. Also allow a guarantee after 100 idle ticks when the lower raw error on the newest row exceeds twice the preceding 100-tick mean. |

The [Eight predictor](../dev/latent_wm.py) encodes four frames per clip and predicts two clips per pass. It trains the encoder, transformer and decoder jointly. Each nonempty group receives one update on its mean loss with learning rate 0.0003 and zero weight decay. A single example can therefore advance one clock as much as seven advance the other. Joint training gives 4,000 extra example deliveries per run. All other rules deliver each example once. No gradients flow through the choice.

### What counts as success

**Division of work.** Turn off all adjustments for the final 12,000 ticks and continue learning. For each seed, measure the share going to the intended half in each of four groups, Breakout and Discs crossed with new and replayed examples. Require at least 95% in the weakest group. From scratch allow either mapping, using the same mapping in all four groups. Pretrained halves have to retain their original roles. Exclude windows spanning a switch from these four groups. A separate monopoly flag counts all examples and trips at 99% on one side.

**Forecast skill.** Freeze both paths at each checkpoint. The [selector](../00200-automatic-mask/README.md) uses the most recent 32 frames to choose a path. That path uses the last 24 frames and predicts out to +32, feeding back its latent predictions, with deterministic `mode` decoding. Count visible balls and food discs found within two pixels. A missing detection fails. Each test uses 256 regular origins per recording on 1001 and 3001–3003. Recording 2001 stayed closed.

At +16, average the four open recordings and three sampled cycles equally. Check each target separately for each seed and most recent world, eight comparisons per rule and start. Every mean must reach the labeled control minus three percentage points. From scratch, also require at least 20% for balls and 10% for food. After pretraining, also require the original 240k score minus three points. The full test requires both division of work and forecast skill. One strong final checkpoint cannot pass it by itself.

**Controls and timing.** [vm-00201](../00201-learning-mask/README.md) supplies Auto, plain competition throughout, and Known, which uses the last frame's world for learning and the supplied world for inference. Stream, mask, replay draws and starting states match within each seed and start. Seed 1 begins with Breakout and seed 2 with Discs. Worlds take turns every 2,000 ticks, pausing while absent. Each run has one fresh shared replay history. It includes the 31 windows spanning each switch. None of the six new rules receives a world label or switch notification.

Cold runs start at frame zero. Warm runs resume each world at local frame 120,000 and restore the vm-00199 weights, optimizer states and clocks. The change to shared replay and the update schedule also affect comparisons with the starting checkpoint. The two seeds confound initialization with starting order. These are pilot results on one mask and two visually distinct worlds.

## Further checks

### Which halves actually trained?

Run names end with the rule letter and training seed. Updates are optimizer steps during this run. Changed rows count assignments differing from raw wins before withdrawal. A forced row may also count as changed. The 500 joint batches in C count toward both update totals. They are excluded from changed and forced rows. A deferral means E found enough evidence of prior expertise in replay that tick. Early stops include a natural win at the first opportunity. Ties count equal raw errors on any row. Monopoly uses all 96,000 rows after withdrawal, including mixed windows.

| Run | Updates A | Updates B | Changed new | Changed replay | Forced new | Early stops | Deferrals | Ties | Monopoly |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold A1 | 28 | 59,941 | 28 | 196 | 0 | 0 | 0 | 0 | yes |
| Cold A2 | 59,939 | 30 | 30 | 210 | 0 | 0 | 0 | 0 | yes |
| Cold B1 | 58,133 | 40,741 | 3,532 | 0 | 3,532 | 17 | 0 | 0 | no |
| Cold B2 | 59,957 | 14,915 | 6,077 | 0 | 6,077 | 7 | 0 | 0 | yes |
| Cold C1 | 59,814 | 58,239 | 0 | 0 | 0 | 0 | 0 | 0 | no |
| Cold C2 | 59,596 | 59,747 | 0 | 0 | 0 | 0 | 0 | 0 | no |
| Cold D1 | 58,684 | 59,775 | 4,017 | 16,042 | 1,000 | 0 | 0 | 0 | no |
| Cold D2 | 59,765 | 59,261 | 4,417 | 20,079 | 800 | 0 | 0 | 0 | no |
| Cold E1 | 58,701 | 59,765 | 3,116 | 15,465 | 200 | 0 | 4,484 | 0 | no |
| Cold E2 | 59,746 | 59,255 | 4,771 | 29,213 | 100 | 0 | 3,548 | 0 | no |
| Cold F1 | 58,160 | 34,420 | 4,714 | 0 | 4,714 | 32 | 0 | 0 | no |
| Cold F2 | 59,957 | 16,147 | 6,787 | 0 | 6,787 | 29 | 0 | 0 | yes |
| Warm C1 | 23,922 | 22,352 | 0 | 0 | 0 | 0 | 0 | 0 | no |
| Warm C2 | 1,516 | 23,969 | 0 | 0 | 0 | 0 | 0 | 0 | yes |
| Warm D1 | 23,922 | 22,240 | 1,533 | 400 | 1,400 | 0 | 0 | 0 | no |
| Warm D2 | 22,106 | 23,924 | 1,268 | 395 | 1,200 | 0 | 0 | 0 | no |

The following percentages are for **half A**. The first four columns cover the period before withdrawal, including windows spanning a switch. New and replay columns distinguish raw wins from training, including shared rows. Unaided covers all rows after withdrawal. Test columns show the share of frozen forecasts choosing A on the final checkpoint, across four open recordings. A low share can mean correct specialization when B covers that world.

| Run | New won | New trained | Replay won | Replay trained | Unaided | Test ball | Test food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold A1 | 0.00 | 0.06 | 0.00 | 0.06 | 0.00 | 0.00 | 0.00 |
| Cold A2 | 100.00 | 99.94 | 100.00 | 99.94 | 100.00 | 100.00 | 100.00 |
| Cold B1 | 70.91 | 69.00 | 66.40 | 66.40 | 95.52 | 98.44 | 100.00 |
| Cold B2 | 90.08 | 80.01 | 92.49 | 92.49 | 99.72 | 100.00 | 100.00 |
| Cold C1 | 49.42 | 49.96 | 54.70 | 55.25 | 50.77 | 100.00 | 0.00 |
| Cold C2 | 52.40 | 52.64 | 47.28 | 47.57 | 49.37 | 100.00 | 0.00 |
| Cold D1 | 53.75 | 51.10 | 48.97 | 47.17 | 50.54 | 2.05 | 100.00 |
| Cold D2 | 49.82 | 46.65 | 54.86 | 51.09 | 51.31 | 1.86 | 100.00 |
| Cold E1 | 53.62 | 52.00 | 48.35 | 46.90 | 50.71 | 2.73 | 100.00 |
| Cold E2 | 54.42 | 46.44 | 58.32 | 51.05 | 51.22 | 2.05 | 100.00 |
| Cold F1 | 75.38 | 72.39 | 71.83 | 71.83 | 98.47 | 98.05 | 100.00 |
| Cold F2 | 89.99 | 78.46 | 92.47 | 92.47 | 99.23 | 98.44 | 100.00 |
| Warm C1 | 49.93 | 49.93 | 65.78 | 65.78 | 52.14 | 100.00 | 0.00 |
| Warm C2 | 0.24 | 4.41 | 0.27 | 4.45 | 0.82 | 2.05 | 0.00 |
| Warm D1 | 49.78 | 50.46 | 65.71 | 65.28 | 52.13 | 100.00 | 0.00 |
| Warm D2 | 50.12 | 47.26 | 34.42 | 34.79 | 47.42 | 100.00 | 0.00 |

### Other horizons and detector checks

Average over two seeds, six checkpoints and the four recordings. Columns are percentages except area. Missed is the fraction of visible targets with no detection at +16. Centre is the alternate centre-based food measure at +16. Area is the mean of median painted area relative to true area for detected food discs at +16.

| Start and rule | Ball +8 | Ball +32 | Ball missed | Food +8 | Food +32 | Food missed | Centre | Area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold Known | 9.89 | 3.42 | 87.42 | 45.21 | 0.69 | 37.51 | 6.75 | 0.90 |
| Cold Auto | 2.65 | 0.69 | 93.46 | 47.76 | 1.31 | 21.50 | 11.02 | 0.94 |
| Cold Fatigue | 1.08 | 0.44 | 94.69 | 47.58 | 1.35 | 19.72 | 10.94 | 0.95 |
| Cold Hunger | 0.19 | 0.22 | 95.60 | 41.94 | 0.55 | 37.76 | 6.05 | 0.90 |
| Cold Joint start | 7.80 | 2.50 | 89.41 | 43.63 | 0.41 | 42.96 | 6.39 | 0.86 |
| Cold Combined | 3.39 | 0.78 | 94.50 | 47.59 | 1.10 | 25.25 | 10.04 | 0.94 |
| Cold Protect replay | 6.33 | 0.66 | 92.91 | 46.36 | 1.04 | 24.61 | 9.54 | 0.94 |
| Cold Surprise | 0.07 | 0.12 | 96.88 | 40.11 | 0.64 | 45.73 | 6.47 | 0.86 |
| Warm Known | 86.86 | 50.16 | 13.10 | 64.96 | 3.19 | 5.58 | 24.46 | 0.98 |
| Warm Auto | 86.61 | 49.61 | 12.82 | 64.87 | 3.25 | 5.81 | 24.22 | 0.98 |
| Warm Joint start | 43.61 | 26.29 | 54.70 | 64.39 | 3.47 | 5.59 | 24.22 | 0.98 |
| Warm Combined | 85.99 | 50.61 | 13.65 | 64.64 | 3.43 | 5.76 | 24.21 | 0.98 |

### Each checkpoint at +16

Percentages average the two training seeds and four recordings. The seeds saw opposite orders. The phase chart above separates them. The final two checkpoints from scratch and all six after pretraining come after withdrawal.

| Rule and target | 38k | 40k | 46k | 48k | 58k | 60k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Known · ball | 0.35 | 0.54 | 3.07 | 3.61 | 11.33 | 20.15 |
| Known · food | 3.32 | 5.64 | 5.76 | 6.10 | 9.42 | 11.43 |
| Auto · ball | 0.00 | 0.00 | 0.94 | 0.40 | 5.25 | 3.57 |
| Auto · food | 7.86 | 8.84 | 11.23 | 10.89 | 14.31 | 13.96 |
| Fatigue · ball | 0.00 | 0.00 | 0.25 | 0.50 | 3.22 | 2.08 |
| Fatigue · food | 7.52 | 9.94 | 10.16 | 11.35 | 14.18 | 13.87 |
| Hunger · ball | 0.00 | 0.05 | 0.10 | 0.00 | 0.45 | 0.25 |
| Hunger · food | 1.59 | 3.03 | 5.47 | 6.08 | 10.77 | 11.01 |
| Joint start · ball | 0.30 | 0.54 | 2.97 | 3.07 | 9.06 | 14.16 |
| Joint start · food | 2.91 | 4.30 | 5.35 | 5.96 | 9.64 | 11.43 |
| Combined · ball | 0.00 | 0.00 | 0.00 | 0.00 | 2.67 | 5.54 |
| Combined · food | 5.69 | 7.69 | 10.57 | 10.11 | 13.72 | 13.06 |
| Protect replay · ball | 0.05 | 0.00 | 0.00 | 0.00 | 5.05 | 7.53 |
| Protect replay · food | 5.22 | 6.76 | 9.79 | 10.47 | 12.70 | 13.70 |
| Surprise · ball | 0.00 | 0.00 | 0.10 | 0.00 | 0.05 | 0.05 |
| Surprise · food | 2.17 | 3.49 | 5.76 | 5.49 | 10.94 | 10.96 |

| Rule and target | 14k | 16k | 18k | 20k | 22k | 24k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Known · ball | 77.32 | 73.66 | 76.98 | 80.74 | 80.44 | 70.54 |
| Known · food | 23.78 | 24.85 | 23.88 | 24.68 | 23.51 | 26.81 |
| Auto · ball | 77.37 | 74.75 | 76.78 | 80.59 | 81.38 | 68.31 |
| Auto · food | 23.10 | 24.46 | 23.54 | 24.58 | 23.49 | 27.00 |
| Joint start · ball | 38.91 | 36.63 | 36.54 | 41.09 | 40.79 | 38.26 |
| Joint start · food | 23.22 | 25.24 | 23.29 | 25.29 | 24.02 | 25.15 |
| Combined · ball | 77.32 | 73.21 | 76.38 | 79.35 | 79.90 | 70.20 |
| Combined · food | 22.97 | 24.63 | 23.46 | 24.63 | 23.88 | 26.51 |

### Per-seed means and final scores at +16

| Run | Ball mean | Food mean | Ball final | Food final |
| --- | ---: | ---: | ---: | ---: |
| Cold A1 | 2.00 | 11.05 | 4.16 | 12.89 |
| Cold A2 | 0.02 | 11.29 | 0.00 | 14.84 |
| Cold B1 | 0.13 | 5.96 | 0.20 | 9.86 |
| Cold B2 | 0.15 | 6.69 | 0.30 | 12.16 |
| Cold C1 | 8.93 | 7.19 | 24.36 | 12.55 |
| Cold C2 | 1.11 | 6.01 | 3.96 | 10.30 |
| Cold D1 | 2.36 | 10.21 | 9.31 | 12.74 |
| Cold D2 | 0.38 | 10.07 | 1.78 | 13.38 |
| Cold E1 | 2.28 | 9.03 | 8.32 | 14.11 |
| Cold E2 | 1.93 | 10.52 | 6.73 | 13.28 |
| Cold F1 | 0.02 | 9.44 | 0.00 | 12.26 |
| Cold F2 | 0.05 | 3.50 | 0.10 | 9.67 |
| Warm C1 | 76.94 | 24.63 | 75.34 | 26.32 |
| Warm C2 | 0.46 | 24.10 | 1.19 | 23.97 |
| Warm D1 | 77.67 | 24.93 | 78.12 | 26.42 |
| Warm D2 | 74.45 | 23.77 | 62.28 | 26.61 |

## Reproduction

From this directory, use a new local output folder and the project's two Python environments. The [Makefile](Makefile) uses the data directory by default for four inputs.

| Variable | Experiment | Contents |
|---|---|---|
| `MIXED` | [vm-00170](../00170-two-worlds/README.md) | Fingerprints and eligible targets on the open recordings |
| `TAPES` | [vm-00196](../00196-returns/README.md) | Continuous recordings of both worlds |
| `PREVIOUS` | [vm-00199](../00199-routed-mask/README.md) | Fixed partition, stream hashes, starting states and 240k scores |
| `CONTROL` | [vm-00201](../00201-learning-mask/README.md) | Matching Auto and Known runs, checkpoints, training events and forecasts |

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

The training target runs `cold`, `select` and `warm` in order. The original runs used one RTX 3090. A four-thread CPU scorer followed each run with `learning_mask_eval.py --follow`. The commands above read the same checkpoints after training. The [selection program](../dev/energy_select.py) creates `selection.json`. [Training checks](../dev/energy_check.py) write `events.json` with the initial and final periods, raw wins per visit, intervention counts and optimizer clocks. [Forecast checks](../dev/energy_eval.py) write `skills.json` with scores per checkpoint and phase, references and decisions.

The [GPU comparison](../dev/learning_mask_parity.py) tests all nine splits and simultaneous training against two independent masked models through two reloads. The CPU audit reconstructs every decision from the observed errors and checks the streams, replay indices, weights, clocks, idle paths and optimizer state. The [independent recount](../dev/energy_recount.py) rebuilds the skill decisions from saved forecasts for the new runs and controls. The [movie generator](../dev/energy_media.py) checks forecast errors against the archived values at +8, +16 and +32. The data folder `~/data/research/visual-motor-agent/exp_00202/` holds all checkpoints, raw data, logs, source and file digests.

To reproduce the extra check of both paths in the failed continuation, run this after scoring with `OUT` still exported. The directory keys `court` and `discs` always mean half A and half B respectively.

```sh
(cd ../dev && ./venv/bin/python - <<'PY'
import os
from pathlib import Path
import numpy as np
import learning_mask_eval as m

files = sorted((Path(os.environ["OUT"]) / "exams/court").glob("*/WarmC_s2_*.npz"))
assert len(files) == 24
for route in ("court", "discs", "selected"):
    rows = []
    for path in files:
        prefix = route + "_"
        with np.load(path) as data:
            raw = {k[len(prefix):]: data[k] for k in data if k.startswith(prefix)}
        rows.append(m.C.measure(raw, "court"))
    scores = m.means(rows)
    print(route, scores["ball"][1], scores["lost"][1])
PY
)
```
