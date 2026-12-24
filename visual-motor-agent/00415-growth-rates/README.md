# vm-00415 · Does protecting inherited weights help after doubling a Transformer?

**Complete · 2026-12-24.** Source `exp/vm-00415` · [Plan](../tasks/00430-growth-rates.md) · [Growth controls](../00414-double-depth/README.md) · [Cursor teaching](../00411-cursor-squares/README.md) · [Makefile](Makefile)

**The 1% rate preserved cursor play and learned Discs well, but struggled with the Breakout ball.** With the inherited weights learning at one hundredth of their usual rate, the doubled model clicked the first target on 172/180 starts after Discs and 162/180 after Breakout. Full-rate Grown scored 0 and 4. The cost appeared most clearly on ball prediction, at 12.3% for the 1% model versus 37.3% for Grown. None of the three rates met the full joint criterion.

[Compare all 180 starts](/home/user/data/research/visual-motor-agent/exp_00415/comparison.html) · [Watch five models side by side](/home/user/data/research/visual-motor-agent/exp_00415/videos/forecast.mp4) · [Cursor results](/home/user/data/research/visual-motor-agent/exp_00415/summary.json) · [Motion and weight changes](/home/user/data/research/visual-motor-agent/exp_00415/motion.json)

## What changed?

Each model started with the same 100k demonstrations of the six-by-six game. The original predictor, **Base**, had six Transformer blocks. To grow it, we inserted six more blocks with both residual outputs initialized to zero. All four larger models had the same 5,398,400 parameters and made exactly the same initial predictions. The new blocks always learned at 0.00003. We changed only the rate on the 2,699,200 inherited parameters, including input and output layers and final normalization.

| Method | Blocks | Inherited learning rate | Added learning rate |
| --- | ---: | ---: | ---: |
| Base | 6 | 0.00003 | Absent |
| Grown | 12 | 0.00003 | 0.00003 |
| Frozen | 12 | 0 | 0.00003 |
| 10% | 12 | 0.000003 | 0.00003 |
| 1% | 12 | 0.0000003 | 0.00003 |

Base and Grown use the archived controls from vm-00414. The three new models trained through the original 100k Discs frames and 100k Breakout frames, one update per incoming frame. The first 31 training windows at each switch still contain frames from the preceding world. The predictors received no world identifier and no additional cursor demonstrations. All twelve blocks participated in every forecast of the grown models, including Frozen. No bypass or supervised command reader was used.

## When did play fail?

The main test counts first targets clicked within 12 actions on 180 held-out starts. Each model issues one command by predicting the brightest of five squares. When it clicks the first ring it receives a second target with another 12 actions. All evaluations are frozen. The simulator feeds back the actual effect of each command.

The first two columns of results bracket the first observed drop strictly below each threshold. A range runs from the preceding check to the first failing check. Never means no such failure was sampled. We used linear interpolation to estimate the time-weighted mean over the first 500 updates. The last three columns count first clicks out of 180.

| Method | Below 80% | Below 50% | Mean through 500 | Discs 10k | Discs 100k | After Breakout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 12–16 | 32–64 | 43.38% | 2 | 0 | 0 |
| Grown | 12–16 | 32–64 | 43.47% | 2 | 0 | 4 |
| Frozen | Never | Never | 99.62% | 176 | 180 | 176 |
| 10% | 10k–100k | 100k–200k | 98.05% | 173 | 121 | 0 |
| 1% | Never | Never | 99.00% | 176 | 172 | 162 |

![Comparison of the original growth rate and the three protected rates across Discs and Breakout](images/accuracy.png)

All three rates improved early retention. At 16 Discs updates all three new models still completed both targets on all 180 starts. Full-rate Grown managed 129 first and 82 second clicks. After 10k updates the three new models still completed both targets on 167–174 starts. Both controls completed zero second targets.

Freezing did best at the end, with 176 first targets and 174 pairs. It even recovered four first clicks between 10k and 100k. The 1% rate retained 90% first-target success, though success on both targets fell to 140/180. The 10% rate looked strong through 10k, fell to 121/180 after Discs and lost every first click during Breakout. Even then it matched the teacher’s first move on 115 starts and reached the target on 36. A good opening move can hide a failure to finish the task. Grown went from zero to four first clicks during Breakout, with no second clicks.

### All sampled checks

Each cell shows **first / both targets clicked** out of 180. Ticks count updates since cursor teaching ended. The last row follows the full 100k Breakout phase.

| Updates | Base | Grown | Frozen | 10% | 1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 |
| 1 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 |
| 2 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 |
| 4 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 | 180 / 180 |
| 8 | 179 / 178 | 179 / 178 | 180 / 180 | 180 / 180 | 180 / 180 |
| 12 | 145 / 110 | 144 / 109 | 180 / 180 | 180 / 180 | 180 / 180 |
| 16 | 130 / 82 | 129 / 82 | 180 / 180 | 180 / 180 | 180 / 180 |
| 20 | 114 / 62 | 118 / 65 | 180 / 180 | 180 / 180 | 180 / 180 |
| 24 | 108 / 57 | 112 / 60 | 180 / 180 | 180 / 180 | 180 / 180 |
| 28 | 103 / 54 | 112 / 59 | 180 / 180 | 178 / 177 | 180 / 180 |
| 32 | 104 / 54 | 113 / 60 | 180 / 180 | 178 / 177 | 180 / 180 |
| 64 | 75 / 31 | 75 / 32 | 178 / 177 | 178 / 177 | 178 / 177 |
| 128 | 75 / 29 | 76 / 29 | 180 / 180 | 176 / 174 | 178 / 177 |
| 256 | 72 / 29 | 74 / 29 | 180 / 180 | 176 / 174 | 178 / 177 |
| 500 | 72 / 23 | 67 / 20 | 178 / 177 | 176 / 174 | 178 / 177 |
| 10k | 2 / 0 | 2 / 0 | 176 / 174 | 173 / 167 | 176 / 174 |
| 100k | 0 / 0 | 0 / 0 | 180 / 180 | 121 / 83 | 172 / 164 |
| 200k | 0 / 0 | 4 / 0 | 176 / 174 | 0 / 0 | 162 / 140 |

### Where was the difference?

These are paired outcomes on the same starts. Each cell gives **first hits gained / lost** against Grown. A gain means only the lower-rate model succeeded. A loss means only Grown succeeded.

| Updates | Frozen | 10% | 1% |
| --- | ---: | ---: | ---: |
| 16 | 51 / 0 | 51 / 0 | 51 / 0 |
| 32 | 67 / 0 | 67 / 2 | 67 / 0 |
| 500 | 113 / 2 | 113 / 4 | 113 / 2 |
| 10k | 174 / 0 | 171 / 0 | 174 / 0 |
| 100k | 180 / 0 | 121 / 0 | 172 / 0 |
| 200k | 173 / 1 | 0 / 4 | 159 / 1 |

Each cell below counts **correct first moves / targets reached / targets clicked**. The teacher moves horizontally first. A move may bring the cursor closer without matching the teacher.

| Updates | Base | Grown | Frozen | 10% | 1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 | 154 / 72 / 72 | 154 / 67 / 67 | 179 / 178 / 178 | 179 / 176 / 176 | 179 / 178 / 178 |
| 10k | 28 / 16 / 2 | 31 / 16 / 2 | 179 / 176 / 176 | 178 / 173 / 173 | 179 / 176 / 176 |
| 100k | 15 / 17 / 0 | 15 / 17 / 0 | 179 / 180 / 180 | 149 / 130 / 121 | 179 / 172 / 172 |
| 200k | 9 / 0 / 0 | 36 / 8 / 4 | 179 / 176 / 176 | 115 / 36 / 0 | 178 / 162 / 162 |

## Did the new worlds get learned?

We checked predictions eight frames ahead on the open tests. An object counted as correct when detected within two pixels of its true center. We scored 2,048 objects of each Discs type, 1,005 eligible balls and 1,024 paddles. The first pair of columns measures each model immediately after Discs. The remaining columns measure performance after Breakout, including how much of Discs was still usable. Copying the last frame scored 1.1% for food, 2.2% for poison, 0.6% for the ball and 26.7% for the paddle.

| Method | Food after Discs | Poison after Discs | Food after Breakout | Poison after Breakout | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 59.2% | 64.6% | 0.5% | 2.8% | 34.7% | 98.3% |
| Grown | 59.3% | 64.2% | 0.4% | 2.7% | 37.3% | 98.2% |
| Frozen | 43.6% | 49.9% | 6.3% | 4.7% | 9.1% | 96.9% |
| 10% | 63.2% | 66.6% | 13.1% | 10.2% | 16.6% | 96.8% |
| 1% | 57.1% | 60.1% | 5.7% | 3.0% | 12.3% | 97.1% |

The 1% model finished Discs within 2.2 points of Grown on food and 4.1 points on poison. The 10% model had the highest scores on both. Freezing cost 15.7 and 14.3 points respectively. After Breakout, every model had lost most of its Discs accuracy. For the 1% model, food fell from 57.1% to 5.7% and poison from 60.1% to 3.0%. Protecting the initial game did little to preserve the next skill in the sequence.

All five predictors scored 0% on the ball immediately before Breakout. Both reduced rates cleared the minimum of 107/1,005 correct ball positions (10.65%) for acquisition. Frozen fell short at 9.1%. Matching Grown to within ten points required at least 275/1,005 (27.36%), well above the strongest protected model at 16.6%. The paddle was much easier, with all three above 96%.

We set four criteria before training.

- **Delay** requires a later first sampled drop below 80% than Grown (or no drop) and a higher mean through 500.
- **Ball learned** requires at least ten points over both copying and the same model before Breakout.
- **Within ten** allows at most a ten-point shortfall relative to Grown on each of food and poison after Discs and ball after Breakout.
- **Sustained** requires at least 144/180 first clicks after Discs and again after Breakout.

Joint improvement requires the first three criteria. Sustained retention is reported separately. Thresholds use unrounded scores.

| Inherited rate | Delay | Ball learned | Within ten | Joint improvement | Sustained |
| --- | --- | --- | --- | --- | --- |
| Frozen | Yes | No | No | No | Yes |
| 10% | Yes | Yes | No | No | No |
| 1% | Yes | Yes | No | No | Yes |

## Did the inherited weights move?

Each entry is **inherited / added**, the Euclidean displacement from that group's initial weights divided by its initial norm. These net changes cannot tell us how important each group was for behavior.

| Updates | Grown | Frozen | 10% | 1% |
| --- | ---: | ---: | ---: | ---: |
| 16 | 1.30% / 0.42% | 0.00% / 0.52% | 0.14% / 0.51% | 0.01% / 0.52% |
| 500 | 4.19% / 4.37% | 0.00% / 10.43% | 1.02% / 8.65% | 0.14% / 10.07% |
| 10k | 7.81% / 14.26% | 0.00% / 30.83% | 2.14% / 21.33% | 0.62% / 28.38% |
| 100k | 18.33% / 32.67% | 0.00% / 54.30% | 5.08% / 44.28% | 1.45% / 53.96% |
| 200k | 28.49% / 49.02% | 0.00% / 69.53% | 6.84% / 64.58% | 1.66% / 69.72% |

The inherited weights in Frozen matched the starting weights exactly. Its added blocks still changed the model’s answers, costing four first clicks at the end. The 1% model moved its inherited weights by 1.66% and its added weights by 69.72%. The large changes in the added blocks were compatible with strong cursor retention. These runs do not establish where the models stored each skill.

## Verification and limits

- [Training](../dev/growthrate_train.py) loaded the exact [growth initialization](../dev/deepgrowth.py) and vm-00411 Ordinary Adam moments and clocks. The old clocks began at 100k and the new ones at zero. Frozen kept the old weights, moments and clocks fixed. Both reduced rates apply to the Adam update of every inherited parameter, with gradients passing through all twelve blocks. Shared vision stayed frozen. The closed exam remained sealed.
- [Training checks](../dev/growthrate_verify.py) independently reconstructed the initialization, tape and the two switch updates of each model. They checked the full update traces and all 18 checkpoints per method. The trainer checked clocks directly at each save. Independent replay used the known dense update schedule for the two parameter groups.
- [Gameplay](../dev/growthrate_eval.py) reused the original starts, 24-frame histories, eight-frame prediction horizon and command lighting patterns. [Independent scoring](../dev/growthrate_scores.py) reconstructed trajectories from the saved command pixels on all 54 new tests. Each included 180 held starts, 180 familiar starts and 36 click-ready boards. Control comparisons used the verified vm-00414 scores and paired forecast archives. [Motion](../dev/growthrate_motion.py) verified frozen forecasts independently and recounted the object centers. [Viewer and video](../dev/growthrate_media.py) use the saved trajectories.
- One sequence per method and a single depth expansion. The 10% condition trained on the RTX 3090, Frozen and 1% on the RTX 4090. Grown and Base trained on the 4090. All evaluations used the 3090. The models saw the same data, but the training hardware can affect numerical trajectories. The long gaps between late checks leave the exact timing of any failures uncertain.

From this directory use the project CPU and GPU environments with the vm-00222, vm-00402, vm-00411 and vm-00414 archives. Override DATA if needed. The GPU indices below use PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

A clean export of `exp/vm-00415` matched the source manifest and passed 113 tests. We checked the reproduction commands. The export checked all three training traces and both switch updates for each model. From saved checkpoints it reproduced the new cursor and motion forecasts, scores, chart, viewer and video byte for byte. It did not repeat full training.

## Next

Repeat the 1% condition with the original six blocks alone. Keep the same checkpoint, optimizer, GPU, worlds and tests. This would show how much of the retention and motion learning depends on adding trainable depth. The current controls only test six blocks at the full rate.
