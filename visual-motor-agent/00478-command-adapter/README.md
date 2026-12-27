# 00478 · Can a small command adapter preserve both control rules?

**Complete · 2026-12-26.** Source `exp/vm-00478` · [Plan](../tasks/00493-command-adapter.md) · [Reproduce](Makefile)

**An 80-weight command adapter preserved all original moves and learned reversed controls without replay.** It predicted the right board in both modes on 14,015 of 14,032 conflicts. Training the full movement predictor in vm477 left zero correct in both. The adapter also preserved every original maze solution, but solved fewer reversed mazes than the retrained model. The lamp brightness difference made this switch particularly easy to separate.

[Compare both learners](/home/user/data/research/visual-motor-agent/exp_00478/comparison.html) · [Watch the switch](/home/user/data/research/visual-motor-agent/exp_00478/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00478/summary.json)

![Board prediction on the same buttons before and after the change](images/accuracy.png)

## What learned?

[vm477](../00477-control-switch/README.md) trained the shared 397,216-parameter movement model when Left and Right reversed. This time we froze that model, the [vm476](../00476-moving-target/README.md) vision weights and the original route estimator. Only 80 new weights received updates. They determine how a visible command strip changes the four direction inputs to the movement model.

We read the mean brightness of each of five known 8 × 8 lamp patches, divided by 255. Each lamp contributes a learned 4 × 4 matrix scaled by that brightness. Add those five contributions to an identity matrix. Each row corresponds to a button the player presses and each column to a direction the frozen model understands. The learned weights start at zero, so every button initially passes through unchanged.

In A, all five patches have brightness 48. In B the horizontal pair lights up to 225. The adapter sees the raw intensities with no subtraction of the dim level. The simulator reverses horizontal effects only in B. The adapter gets no mode label or correct direction label. During training it supplies the whole continuous row to the frozen network. At deployment the largest score selects one direction. The planner holds the observed cue fixed for its four simulated moves. It sends the original attempted command to the real simulator.

We matched vm477's B-only training stream. One seed (49201), 2,000 AdamW updates, cosine decay from 0.001, 192 roots per update, four consecutive latent predictions per root. The loss uses the next four simulated B codes. No replay of A, demonstrations, route labels or cost-head updates during adaptation. The 1,024 training layouts are disjoint from the 288 open layouts and the earlier movement training layouts. The closed exam stayed sealed.

## When did the mapping change?

We counted exact cursor, goal and wall layouts on 14,032 state-command pairs for which A and B disagree. The last column requires the same pair to be correct under both rules.

| Learner | B updates | Correct in A | Correct in B | Correct in both |
| --- | ---: | ---: | ---: | ---: |
| Shared start | 0 | 14,032 | 0 | 0 |
| Full predictor | 100 | 29 | 13,917 | 6 |
| Adapter | 100 | 14,032 | 0 | 0 |
| Full predictor | 500 | 1 | 14,030 | 1 |
| Adapter | 500 | 14,032 | 14,015 | 14,015 |
| Full predictor | 2,000 | 0 | 14,031 | 0 |
| Adapter | 2,000 | 14,032 | 14,015 | 14,015 |

The adapter learned more slowly. On B, Right first sent Left at update 329. For six updates both horizontal buttons sent Left. Left first sent Right at 335. Both then kept their new meanings through update 2,000. On A no button ever changed its discrete meaning. We checked every saved score matrix. We scored decoded boards at the four scheduled snapshots.

Final paired accuracy reached 99.88%, passing the 95% joint and 99% per-mode screens. With the correct command mapping supplied manually, the same frozen model also got 14,015 pairs right. The 17 remaining conflicts therefore reflect errors in the frozen model's decoded forecasts. It also missed two vertical outcomes in B. Over all four commands on 7,962 states, A scored 31,848/31,848 and B scored 31,829/31,848. Real boards reconstructed correctly in both modes. The decoder reads the fourth frame.

## Which information did the adapter use?

**The horizontal decisions can be explained by total lamp brightness.** Both modes presented constant cues. We inspected the score for sending the opposite direction minus the score for passing the command straight through. Each lamp's learned coefficient in that difference rounded to 0.85450 for the Left button and 0.83805 for Right. The original identity contributes −1. Summed normalized brightness is 0.941 in A and 2.329 in B. That difference alone is enough to put the two modes on opposite sides of the decision boundary.

| Button pressed | A score for Left | A score for Right | B score for Left | B score for Right |
| --- | ---: | ---: | ---: | ---: |
| Left | 0.629 | 0.434 | 0.082 | 1.073 |
| Right | 0.437 | 0.648 | 1.081 | 0.128 |

These are scores before choosing the largest entry. The old mapping's smallest winning margin fell from 1 to 0.196. The discrete behavior survived while the scores moved considerably. A single training cue cannot establish whether the model can distinguish two equally bright patterns or handle rules beyond remapping commands.

## Can it still navigate?

We checked the same four-step planner on 288 starts. Each decision compares 256 imagined paths, executes the first command and gets the real board. A supplied rule clicks on visible overlap. The budget is 32 decisions. A stall is a blocked move. All rows use the same original frozen route estimator.

| Condition | Mode | Solved | Shortest | Timeouts | Stalls | Decisions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Start | A | 93 | 91 | 195 | 3,795 | 7,499 |
| Start | B | 0 | 0 | 288 | 8,184 | 9,216 |
| Full predictor | A | 0 | 0 | 288 | 8,175 | 9,216 |
| Full predictor | B | 54 | 54 | 234 | 4,574 | 8,183 |
| Adapter | A | 93 | 91 | 195 | 3,795 | 7,499 |
| Adapter | B | 34 | 33 | 254 | 5,108 | 8,602 |

The adapter preserved all original A plans and played trajectories exactly. It missed the B planning target of 54 solves. Relative to full predictor training it gained nine B solves and lost 29. All 254 B timeouts revisited a position, including 176 with a blocked move. The frozen route estimator's mean absolute error on real boards was 1.122 moves in A and 1.803 in B for all three conditions. The same cost head can see different imagined states, and accurate decoded one-step movements alone do not guarantee good four-step plans. This run does not isolate the cause of the navigation gap.

## Reproduction

Run `make test run OUT=/tmp/vm478-copy` here with vm451, vm465, vm469, vm476 and vm477 available. [Code](../dev/navadapter.py) · [CPU verification](../dev/navadapter_verify.py) · [Configuration](/home/user/data/research/visual-motor-agent/exp_00478/config.json) · [Weights and command scores at every update](/home/user/data/research/visual-motor-agent/exp_00478/training.npz) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00478/SHA256RESULT)

An initial implementation cached all projected boards together. It failed the first-loss check against vm477. Recomputing both ways reproduced the discrepancy, 1.058899 for the whole table and 1.058931 for minibatches. Continuous and discrete identity inputs agreed exactly in both calculations. We restored vm477's minibatch projection and repeated the same seed without changing the checks.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00478/tag-verification.log) passed 114 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Use two lamp patterns with identical total brightness, for example lighting two different pairs. Check the original movement and planning ceilings under each pattern first. This would test whether the adapter can distinguish which lamps are lit after the brightness shortcut is removed.
