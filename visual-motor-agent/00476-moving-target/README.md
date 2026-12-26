# 00476 · Does a slowly moving target help the learned representation?

**Complete · 2026-12-26.** Source `exp/vm-00476` · [Plan](../tasks/00491-moving-target.md) · [Reproduce](Makefile)

**Updating the last visual layer with a moving target gained ten solves in one run.** Four-step planning solved 93 of 288 mazes, up from 83 with frozen vision. It gained 46 solves and lost 36 on matched starts. Both pipelines kept 860 of 864 scripted dreams intact through 32 movements. This clears the pilot screen. The large turnover on individual mazes and 195 remaining timeouts call for caution.

[Explore the planner](/home/user/data/research/visual-motor-agent/exp_00476/plan/comparison.html) · [Watch decisions](/home/user/data/research/visual-motor-agent/exp_00476/plan/videos/forecast.mp4) · [Inspect dreams](/home/user/data/research/visual-motor-agent/exp_00476/comparison.html) · [Watch predictions](/home/user/data/research/visual-motor-agent/exp_00476/videos/forecast.mp4)

![One-step and four-step planning on the new codes](/home/user/data/research/visual-motor-agent/exp_00476/plan/images/accuracy.png)

## What changed?

We kept the input boards, observed transitions, seeds, network sizes and training schedules from [vm473](../00473-latent-dreams/README.md) and [vm474](../00474-route-value/README.md). The vm451 encoder ends in a 1 × 1 convolution from 256 features to 64. We allowed those 16,448 parameters to change while training the dynamics model. Earlier visual layers and the decoder stayed fixed. The live projection encoded the start. A separate target projection supplied future code targets for four successive moves without receiving gradients. After each update, it moved 0.5% of the way toward the live weights.

We then froze the live projection and trained a fresh cost head with the same shortest-path training labels. [The planner](../00475-dream-planner/README.md) was unchanged. The control is the earlier frozen pipeline. This is a small action-conditioned experiment inspired by [JEPA](https://arxiv.org/abs/2506.09985), with a pretrained visual backbone and a supervised route estimator. It does not isolate the contribution of EMA from the effect of allowing representation updates.

## What the student could predict

![Intact scripts after learning the visual projection](images/accuracy.png)

Both pipelines read every one of 7,962 true codes correctly and predicted all 31,848 single movements, including 6,496 internal wall stops. Both were intact on all three scripts across 288 starts through eight steps. At 16 steps both kept 287 walks, 288 wall scripts and 288 random paths. At 32 steps these counts were 286, 287 and 287. The comparison is of decoded board identities at fixed horizons. Forecast pixels can differ.

Root mean square variation across states, centered per feature, changed from 0.10177 to 0.10122. The root mean square shift from the original codes was 0.00368. We see no global collapse. On true legal neighbors the learned cost improved from 89.0% to 89.7% optimal choices, including 75.4% to 76.6% on mandatory detours. Absolute error on all states worsened slightly, from 1.11 to 1.12 movements.

## Acting on predictions

| Vision | Depth | Solved | Shortest | Blocked moves | Optimal far choices / 4,465 | False claims / claims | Claims beyond horizon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 1 | 66 | 65 | 6,080 | 3,524 | 58 / 307 | 50 |
| Adapted | 1 | 84 | 83 | 5,519 | 3,588 | 63 / 318 | 53 |
| Frozen | 4 | 83 | 81 | 4,308 | 3,726 | 240 / 1,355 | 183 |
| Adapted | 4 | 93 | 91 | 3,795 | 3,782 | 208 / 1,428 | 163 |

Far choices are over four moves away. Claims count the chosen plan at each off-goal position, checked by replay. The final column counts predicted arrivals where even a true shortest route exceeds the entire search horizon. Games use real feedback, a provided click rule and a 32-decision budget. Of 195 timeouts with the adapted four-step planner, 139 included a blocked movement. No history is available to stop a loop. Only the 288 open layouts were evaluated. One seed and the same benchmark are insufficient to establish a general gain.

## Reproduction

Run `make test run OUT=/tmp/vm476-copy` with vm451, vm465 and vm469. The [CPU verification](../dev/navjoint_verify.py) checks the training split, sampled codes, first training loss, every target update, saved trajectories, cost scores and planner counts. [Training](../dev/navjoint.py) · [Configuration](/home/user/data/research/visual-motor-agent/exp_00476/config.json) · [Forecast and value scores](/home/user/data/research/visual-motor-agent/exp_00476/summary.json) · [Planner scores](/home/user/data/research/visual-motor-agent/exp_00476/plan/summary.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00476/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00476/tag-verification.log) passed 100 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Use the same trained models to test retention. Change horizontal controls with a visible cue and compare updating the movement predictor alone with adapting the visual projection and the cost head. Keep the original probes fixed.
