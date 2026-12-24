# vm-00416 · Do we need new layers to keep an old skill?

**Complete · 2026-12-24.** Source `exp/vm-00416` · [Plan](../tasks/00431-grow-again.md) · [Previous growth rates](../00415-growth-rates/README.md) · [Makefile](Makefile)

**Slowing the original six blocks was enough to keep cursor control and learn Discs in this sequence.** After 100k Discs updates, they clicked 171/180 targets, one fewer than the doubled model, and came within two points of both Discs scores. The limitation showed up on the Breakout ball, with zero correct locations out of 1,005. Expanding a second time before Breakout kept 161 cursor clicks but lost most of Discs and scored just 6.0% on the ball. Neither strategy met all its goals.

[Compare any of the 180 starts](/home/user/data/research/visual-motor-agent/exp_00416/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00416/videos/forecast.mp4) · [Cursor scores](/home/user/data/research/visual-motor-agent/exp_00416/summary.json) · [Motion scores](/home/user/data/research/visual-motor-agent/exp_00416/motion.json)

## Two comparisons

In [vm-00415](../00415-growth-rates/README.md) we doubled a six-block Transformer trained on the cursor game. Updating the inherited parameters at 1% of the normal rate kept 162 of 180 first clicks after 200k further updates. Two questions remained.

1. Would slowing the original six blocks achieve the same thing? **6 slow** starts from the identical [cursor checkpoint](../00411-cursor-squares/README.md). It has 2,699,200 parameters. All learn at 0.0000003. **12 mixed** is the previous model with another 2,699,200 parameters learning at 0.00003.
2. Could we keep Discs as well by expanding again before Breakout? **18 mixed** shares the entire 12 mixed run through Discs. We resumed from its 100k Discs checkpoint, slowed all existing parameters to 1% and added six full-rate blocks, reaching 8,097,600 parameters. All eighteen blocks participate in every subsequent prediction. This comparison combines slowing the middle blocks and adding depth.

Here **1%** means one hundredth of the learning rate on every designated parameter. All parameters are eligible for updates on every tick. Each group adds six blocks just before the final normalization. Its attention and feed-forward outputs start at zero. The original group includes the input, output and final normalization parameters.

| Model | Archive name | Rates during Discs | Rates during Breakout |
| --- | --- | --- | --- |
| 6 full | Base | 100% | 100% |
| 12 full | Grown | 100% / 100% | 100% / 100% |
| 6 slow | Slow | 1% | 1% |
| 12 mixed | Hundredth | 1% / 100% | 1% / 100% |
| 18 mixed | Again | Shared with 12 mixed | 1% / 1% / 100% |

Rates run from the oldest to the newest group. The full-rate controls come from [vm-00414](../00414-double-depth/README.md). Every trajectory starts with the same 100k cursor demonstrations, followed by 100k Discs and 100k Breakout updates. Each 32-frame training window contains 24 past and eight target frames. The first 31 windows at a switch still include earlier frames. There is no additional cursor practice or world identifier. The experimenter schedules growth at the known switch. The predictor receives pixels through the same frozen vision model throughout.

## Can it still play?

The primary score counts first targets clicked in at most 12 actions on 180 held-out boards. The brightest predicted command square drives the simulator, which returns the outcome of each move. After a successful click a second target appears with another 12 actions. All evaluations run without learning.

The intervals bracket the first sampled drop strictly below each threshold. Never means we observed no drop below it. The mean through 500 uses trapezoidal interpolation. The last three columns count first clicks out of 180. Early numbers in the last row belong to the shared run.

| Model | Below 80% | Below 50% | Mean through 500 | Discs 10k | Discs 100k | After Breakout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 full | 12–16 | 32–64 | 43.38% | 2 | 0 | 0 |
| 12 full | 12–16 | 32–64 | 43.47% | 2 | 0 | 4 |
| 6 slow | Never | Never | 99.05% | 174 | 171 | 151 |
| 12 mixed | Never | Never | 99.00% | 176 | 172 | 162 |
| 18 mixed | Never | Never | 99.00% | 176 | 172 | 161 |

![Cursor retention before and after the second expansion](images/accuracy.png)

A small learning rate on the original weights made the largest difference for the game. The full-rate controls both failed the 80% check at 16 updates. All three models using the slow original rate stayed above 80% at every sampled check. The second expansion finished one first click behind 12 mixed. It gained seven starts and lost eight, so the near-tie conceals some changes in which boards it solved.

### First and second targets

Each cell gives **first / both** out of 180. The tick count starts after cursor training. The shared prefix is shown once. At 100k the new 18-block model independently reproduced the 12-block model's saved predictions.

| Updates | 6 full | 12 full | 6 slow | 12 mixed | 18 mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | Shared |
| 1 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | Shared |
| 2 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | Shared |
| 4 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | Shared |
| 8 | 179 / 178 | 179 / 178 | 180 / 180 | 180 / 180 | Shared |
| 12 | 145 / 110 | 144 / 109 | 180 / 180 | 180 / 180 | Shared |
| 16 | 130 / 82 | 129 / 82 | 180 / 180 | 180 / 180 | Shared |
| 20 | 114 / 62 | 118 / 65 | 180 / 180 | 180 / 180 | Shared |
| 24 | 108 / 57 | 112 / 60 | 180 / 180 | 180 / 180 | Shared |
| 28 | 103 / 54 | 112 / 59 | 180 / 180 | 180 / 180 | Shared |
| 32 | 104 / 54 | 113 / 60 | 180 / 180 | 180 / 180 | Shared |
| 64 | 75 / 31 | 75 / 32 | 179 / 179 | 178 / 177 | Shared |
| 128 | 75 / 29 | 76 / 29 | 178 / 177 | 178 / 177 | Shared |
| 256 | 72 / 29 | 74 / 29 | 178 / 177 | 178 / 177 | Shared |
| 500 | 72 / 23 | 67 / 20 | 178 / 177 | 178 / 177 | Shared |
| 10k | 2 / 0 | 2 / 0 | 174 / 169 | 176 / 174 | Shared |
| 100k | 0 / 0 | 0 / 0 | 171 / 160 | 172 / 164 | 172 / 164 |
| 200k | 0 / 0 | 4 / 0 | 151 / 121 | 162 / 140 | 161 / 137 |

### Paired starts

Counts compare each new model with 12 mixed on the same boards. A gain is a first click unique to the new model, a loss is a first click unique to 12 mixed. The final columns count starts on which the first command matched the teacher, the agent reached the target and it clicked the target.

| Model | Updates | First clicks gained / lost | Teacher / reached / clicked |
| --- | ---: | ---: | ---: |
| 6 slow | 100k | 1 / 2 | 178 / 171 / 171 |
| 6 slow | 200k | 6 / 17 | 176 / 151 / 151 |
| 18 mixed | 100k | 0 / 0 | 179 / 172 / 172 |
| 18 mixed | 200k | 7 / 8 | 176 / 161 / 161 |

## Did the models learn motion?

The open tests check whether an object is detected within two pixels of its true center eight frames ahead. They include 2,048 objects of each Discs type, 1,005 eligible balls and 1,024 paddles. Copying the last input scored 1.1% on food, 2.2% on poison, 0.6% on the ball and 26.7% on the paddle.

| Model | Food after Discs | Poison after Discs | Food after Breakout | Poison after Breakout | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 full | 59.2% | 64.6% | 0.5% | 2.8% | 34.7% | 98.3% |
| 12 full | 59.3% | 64.2% | 0.4% | 2.7% | 37.3% | 98.2% |
| 6 slow | 55.2% | 60.1% | 42.1% | 32.2% | 0.0% | 84.3% |
| 12 mixed | 57.1% | 60.1% | 5.7% | 3.0% | 12.3% | 97.1% |
| 18 mixed | 57.1% | 60.1% | 11.0% | 3.7% | 6.0% | 97.0% |

The six-block model trailed 12 mixed by 1.86 points on food and 0.05 on poison just after Discs. At the end it retained more Discs accuracy than any other model, but failed to locate the ball. The second expansion improved final food and poison by 5.3 and 0.6 points over 12 mixed, while losing 6.4 points on the ball. Its 97.0% paddle score shows that it could learn part of the new scene.

### Where did ball prediction fail?

The location test searches for a ball in each forecast. A detection needs a better pixel match to a ball than to the background within the search region. A detection farther than two pixels from the correct center counts as displaced. A missing detection can also reflect a faint or blurred prediction.

| Model | Within two pixels | Displaced | No detection |
| --- | ---: | ---: | ---: |
| 6 full | 349 | 153 | 503 |
| 12 full | 375 | 159 | 471 |
| 6 slow | 0 | 42 | 963 |
| 12 mixed | 124 | 89 | 792 |
| 18 mixed | 60 | 88 | 857 |

For 6 slow the scorer found no ball on 963 of 1,005 eligible forecasts. Even the remaining 42 detections were too far away. The 18-block model correctly located 60 balls, fewer than half the 124 for 12 mixed.

### During Breakout

These additional probes measure how soon the previous world's predictions changed. The first row for each model is immediately before the first Breakout update.

| Model | Breakout updates | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 slow | 0 | 55.2% | 60.1% | 0.0% | 1.3% |
| 6 slow | 500 | 54.5% | 57.0% | 0.0% | 3.5% |
| 6 slow | 10k | 53.1% | 52.6% | 0.0% | 59.4% |
| 6 slow | 100k | 42.1% | 32.2% | 0.0% | 84.3% |
| 18 mixed | 0 | 57.1% | 60.1% | 0.0% | 3.5% |
| 18 mixed | 500 | 48.0% | 40.0% | 0.0% | 27.4% |
| 18 mixed | 10k | 41.3% | 30.1% | 0.0% | 61.5% |
| 18 mixed | 100k | 11.0% | 3.7% | 6.0% | 97.0% |

The 18-block model lost 20.1 points on poison in just 500 Breakout updates. Its score had already fallen to 30.1% after 10k. At the same time 6 slow still scored 52.6%. Neither had a correct ball location at 10k.

## Which tests passed?

The [plan](../tasks/00431-grow-again.md) uses a ten percentage point tolerance and unrounded counts. Both models must reach at least 144/180 first clicks at both phase ends. The 18-block model must also finish within 18 first clicks of its pre-Breakout score of 172. Ball acquisition requires ten points above both copying and the model's own pre-Breakout score.

- For **6 slow**, compare each motion score with 12 mixed, using food and poison immediately after Discs and the ball after Breakout.
- For **18 mixed**, compare final food and poison with its own pre-Breakout scores and final ball accuracy with 12 full.
- A yes in the food, poison or ball comparison column means a shortfall of at most ten points against that row's reference. The final column requires every check in the row.

| Model | Cursor | Food | Poison | Ball learned | Ball comparison | All |
| --- | --- | --- | --- | --- | --- | --- |
| 6 slow | Yes | Yes | Yes | No | No | No |
| 18 mixed | Yes | No | No | No | No | No |

All five predictors started Breakout at zero on the ball. Clearing the acquisition threshold required 107 correct locations. Slow and Again both fell short. While the inherited groups in Again moved by less than 1% of their initial norms, that did not keep Discs predictions stable. Testing only the full network leaves open whether the first twelve blocks still encode that skill.

## Weight changes

Each entry is the norm of the net change divided by the starting norm of that group. For 6 slow the starting point is the cursor checkpoint. For 18 mixed it is the second expansion after Discs. Groups are named by when the weights first entered training. Their names imply no restriction on what they can learn.

| Model | Total updates after cursor | Original | Added before Discs | Added before Breakout |
| --- | ---: | ---: | ---: | ---: |
| 6 slow | 100k | 2.70% | — | — |
| 6 slow | 200k | 3.78% | — | — |
| 18 mixed | 100500 | 0.06% | 0.09% | 8.35% |
| 18 mixed | 110k | 0.29% | 0.27% | 22.65% |
| 18 mixed | 200k | 0.81% | 0.69% | 51.03% |

## Verification and limitations

- The [trainer](../dev/growagain_train.py) preserved inherited Adam moments and update counts. At the second expansion the three groups had 200k, 100k and zero updates respectively. The new blocks used seed 43101. The first expansion used the original seed 42901. Both new runs and the three references trained on an RTX 4090. All probes ran on the same RTX 3090.
- The [independent training checks](../dev/growagain_verify.py) reconstructed both initializations, the first Slow update in each motion world and the first Again update in Breakout. They checked both traces, all 24 new weight saves and the inherited first-step moments against the 12-block reference at each branch. The trainer checked clocks at every save. The independent optimizer checks reconstructed clocks from the dense update schedule.
- [Cursor evaluation](../dev/growagain_eval.py) used 180 held, 180 familiar and 36 click-ready boards per check. [Recounting](../dev/growagain_scores.py) reconstructed actions from command pixels for 20 new and 54 archived assessments. [Motion evaluation](../dev/growagain_motion.py) independently regenerated the new forecasts and rescored locations from the images. At each branch the saved cursor and motion outputs matched the corresponding reference exactly. The [viewer and video](../dev/growagain_media.py) use saved trajectories.
- Two checks of the previous study's Adam step initially failed on single float32 entries. The [test fixture](../dev/tests/test_growthrate.py) now starts that step from 0.25 so random embedding magnitudes cannot exceed its absolute precision. The tolerance and all training code stayed unchanged. The archive includes the first test log, original source manifest and separate digest of the amended test.
- One sequence per method, two world changes, no reverse order and no repeat seeds. The 18-block run shares the Discs phase with 12 mixed. The six-block comparison tests whether adding a group at the full learning rate helped. The second comparison cannot distinguish slowing existing weights from adding the third group. The closed exam stayed sealed.

Use the project CPU and GPU environments with the archives for vm-00222, vm-00402, vm-00411, vm-00414 and vm-00415. Set DATA to their parent if needed. Run from this directory with GPU indices in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

A clean export of `exp/vm-00416` matched the source manifest and passed 132 tests. We checked the reproduction commands. The export checked both training traces and the first optimizer update at each new phase. From saved checkpoints it reproduced the new cursor and motion forecasts, scores, chart, viewer and video byte for byte. It did not repeat full training.

## Next

Re-evaluate the saved 18-block checkpoints with the last six blocks bypassed, keeping the original final normalization. If Discs accuracy recovers on that path, the new blocks are interfering with its expression. If it stays low, inspect the changes inside the inherited twelve blocks. This diagnostic requires no retraining.
