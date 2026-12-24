# vm-00414 · Does doubling a trained Transformer delay forgetting?

**Complete · 2026-12-24.** Source `exp/vm-00414` · [Plan](../tasks/00429-double-depth.md) · [Original training](../00411-cursor-squares/README.md) · [Makefile](Makefile)

**Doubling the parameter count did not delay the first measured drop in cursor skill.** Both models first fell below 80% success between Discs updates 12 and 16, and below 50% between 32 and 64. The larger model briefly completed nine more starts, then five fewer. By 10k updates both clicked the target on the same two boards out of 180.

[Compare both models on any start](/home/user/data/research/visual-motor-agent/exp_00414/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00414/videos/forecast.mp4) · [Cursor scores](/home/user/data/research/visual-motor-agent/exp_00414/summary.json) · [Motion and weight changes](/home/user/data/research/visual-motor-agent/exp_00414/motion.json)

## What changed at growth?

We kept the same six-by-six board, five command squares and frozen vision. The starting Transformer had learned the cursor game for 100k demonstrations after the P1 checkpoint. Its original weights continued in both models. All weights were eligible for updates throughout. Neither model practiced the cursor game again. Both received the same 100k Discs frames followed by 100k Breakout frames.

| | Base | Grown |
| --- | ---: | ---: |
| Transformer blocks | 6 | 12 |
| Trainable Transformer parameters | 2,699,200 | 5,398,400 |
| First targets clicked at the switch | 180/180 | 180/180 |
| Both targets clicked at the switch | 180/180 | 180/180 |
| First sample below 80% | 16 | 16 |
| First sample below 50% | 64 | 64 |
| Estimated average success over updates 0–500 | 43.38% | 43.47% |

We inserted six new blocks just before the final normalization. Their attention and feedforward outputs initially contributed zero, so a signal passed straight through each new block. At the switch, every archived forecast field, command and trajectory matched exactly. Even after the first update all original weights and Adam moments still matched. The output projections of all six new blocks started changing on that update.

## How fast did the game disappear?

The policy acts by lighting one of five squares in its predicted video. A successful trial requires moving to the ring and clicking it within 12 actions. A second target then gets another 12 actions. Tests are frozen, with the true simulator response fed back after each move. There are 180 held-out starts. The first move column counts exact agreement with the horizontal-first teacher. It can stay high even as multistep play fails.

![First-target success around the switch and during longer training](images/accuracy.png)

Gained counts starts where only Grown clicked the first ring. Lost counts the reverse. Paired columns are **Base / Grown**. Updates are measured from the end of cursor training.

| Updates | Base hits | Grown hits | Gained | Lost | First move | Both hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 180 | 180 | 0 | 0 | 180 / 180 | 180 / 180 |
| 1 | 180 | 180 | 0 | 0 | 180 / 180 | 180 / 180 |
| 2 | 180 | 180 | 0 | 0 | 180 / 180 | 180 / 180 |
| 4 | 180 | 180 | 0 | 0 | 180 / 180 | 180 / 180 |
| 8 | 179 | 179 | 0 | 0 | 179 / 179 | 178 / 178 |
| 12 | 145 | 144 | 0 | 1 | 173 / 173 | 110 / 109 |
| 16 | 130 | 129 | 0 | 1 | 170 / 170 | 82 / 82 |
| 20 | 114 | 118 | 4 | 0 | 164 / 165 | 62 / 65 |
| 24 | 108 | 112 | 4 | 0 | 163 / 165 | 57 / 60 |
| 28 | 103 | 112 | 9 | 0 | 163 / 163 | 54 / 59 |
| 32 | 104 | 113 | 9 | 0 | 163 / 165 | 54 / 60 |
| 64 | 75 | 75 | 3 | 3 | 157 / 155 | 31 / 32 |
| 128 | 75 | 76 | 2 | 1 | 158 / 159 | 29 / 29 |
| 256 | 72 | 74 | 2 | 0 | 159 / 159 | 29 / 29 |
| 500 | 72 | 67 | 0 | 5 | 154 / 154 | 23 / 20 |
| 10k | 2 | 2 | 0 | 0 | 28 / 31 | 0 / 0 |
| 100k | 0 | 0 | 0 | 0 | 15 / 15 | 0 / 0 |
| 200k | 0 | 4 | 4 | 0 | 9 / 36 | 0 / 0 |

At update 12 Grown was exactly at the 80% boundary with 144 clicks. The first test strictly below that boundary was update 16 in both models. These are sampled crossings. We cannot identify the exact crossing tick or exclude fluctuations between checks. The averages above use trapezoidal interpolation over the first 500 updates, weighting by elapsed updates. The 0.09 percentage point difference is small. The planned criterion required both a later drop below 80% and a higher early average. Growth missed the first condition.

Two examples show why the temporary lead needs context.

- At **32 updates, start 69**, Base moved right and then oscillated horizontally. Grown turned down and clicked the target on action eight.
- At **500 updates, start 28**, Base moved left twice, down twice and clicked. Grown kept issuing Left. This was one of five starts that only Base solved at this check.

The original training stream carried 31 frames across each switch. The first updates mix the previous world and the new one. At 32 updates the input and target are entirely from Discs. This comparison holds that transition fixed. It does not test resetting history at the switch.

## Were the new layers used?

Both the inherited and the added parameters moved. This descriptive check measures the Euclidean distance from each group's value at the switch, divided by that group's starting norm. It does not measure cumulative travel or the importance of a weight.

| Updates | Base, original weights | Grown, inherited weights | Grown, new weights |
| --- | ---: | ---: | ---: |
| 1 | 0.035% | 0.035% | 0.044% |
| 16 | 1.310% | 1.297% | 0.421% |
| 32 | 2.110% | 2.094% | 0.526% |
| 500 | 4.237% | 4.187% | 4.374% |
| 10k | 7.906% | 7.807% | 14.259% |
| 100k | 18.304% | 18.331% | 32.669% |
| 200k | 28.672% | 28.488% | 49.023% |

By 10k updates the inherited weights in Grown had moved nearly as far as their counterparts in Base. The extra blocks changed substantially, yet the existing layers were still free to adapt. Simply adding capacity provided no mechanism for deciding which old computations to protect.

## Did the models learn the new worlds?

The open motion probes check object centers eight frames ahead on separate inputs. Higher is better. The Discs columns count food and poison centers. The Breakout columns count ball and paddle centers. A ball score at least ten percentage points above both copying and the model's own pre-Breakout result counts as acquisition.

| Predictor | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: |
| Copy last frame | 1.1% | 2.2% | 0.6% | 26.7% |
| Both at growth | 1.1% | 3.6% | 0.0% | 28.8% |
| Base after Discs | 59.2% | 64.6% | 0.0% | 0.7% |
| Grown after Discs | 59.3% | 64.2% | 0.0% | 1.0% |
| Base after Breakout | 0.5% | 2.8% | 34.7% | 98.3% |
| Grown after Breakout | 0.4% | 2.7% | 37.3% | 98.2% |

Both models learned the two types of moving objects in Discs. After Breakout, Discs scores fell close to the copy control or lower for both. Both passed the Breakout acquisition criterion. Grown correctly located the ball on 375 of 1,005 forecasts, compared with 349 for Base. That 2.6-point edge is descriptive given the single sequence.

By the end of Discs neither model could click a first target, even though each reached it on the same 17 starts. After Breakout the larger model clicked four first targets and the original clicked none. Neither completed both targets on any held start. Four isolated successes after a zero score do not show sustained retention.

## Method and checks

- [Model growth](../dev/deepgrowth.py) kept residual width 192, four attention heads and the old input and output layers. The first two added blocks use 800 feedforward units and linear biases. The other four use 776 and omit linear biases. This gives exactly 2× the original count with no unused parameters. All six have affine layer normalization. Initialization used seed 42901 and zeroed the attention output projection and the final feedforward linear layer, including any biases.
- [Training](../dev/deepgrowth_train.py) restored the vm-00411 Ordinary checkpoint at 100k by parameter name. The original Adam moments and 100k clocks were preserved. Added parameters began with zero moments and clocks. Both continued with dense Adam at 0.00003, predicting eight frames from 24 with the original latent and pixel losses. The original 4090 training and 3090 evaluation cards were used. No training replay, world labels or closed exam.
- We reused the original unscaled observations and checkpoints, reproducing the first 500 updates to fill seven gaps in the curve. The complete 500-row training trace and the shared weights matched exactly. [Training audit](../dev/deepgrowth_verify.py) independently reconstructed the growth initialization, input stream and both switch updates, including per-coordinate Adam. The remaining steps were checked through the trace and stored checkpoints.
- [Frozen control](../dev/deepgrowth_eval.py) used identical starts and noisy square patterns across models. [Independent scoring](../dev/deepgrowth_scores.py) reconstructed simulator feedback and recounted the stored square pixels on 180 held starts, 180 familiar starts and 36 click-ready boards at every check. [Motion checks](../dev/deepgrowth_motion.py) regenerated the open predictions and recounted the object centers. [Viewer](../dev/deepgrowth_media.py) shows the paired paths.
- One training sequence, one insertion and one learning rate. The comparison matches observations and update counts. The larger model takes more compute and can change its output by a different amount per update. These results apply to this depth expansion. They leave widening, selective learning and other optimizer treatments open.

From this directory with the project CPU and GPU environments, use the original vm-00222, vm-00402 and vm-00411 archives. Override DATA if needed. The output directory must be fresh.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

A clean export of `exp/vm-00414` matched the source manifest and passed 85 tests. We checked the reproduction commands. The export checked the training trace and both switch updates. From saved checkpoints it reproduced the new cursor and motion forecasts, scores, chart, viewer and video byte for byte. It did not repeat full training.

## Next

Keep the same expansion and train only the added blocks during the motion worlds. Test whether the old skill stays accessible by comparing the full predictor with the original path through the first six blocks. Measure learning on Discs and Breakout at the same time. This would distinguish protecting stored weights from preserving the behavior of the whole model.
