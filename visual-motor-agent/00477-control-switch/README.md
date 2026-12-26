# 00477 · Does isolating the movement predictor preserve the old controls?

**Complete · 2026-12-26.** Source `exp/vm-00477` · [Plan](../tasks/00492-control-switch.md) · [Reproduce](Makefile)

**Both models lost the original horizontal rule.** On commands where the two control schemes require different results, accuracy on the original controls fell from 100% to about 0.2% within 100 updates. The reversed controls already exceeded 99% by then. Freezing all vision made no practical difference. By 2,000 updates both versions applied the reversed rule to 14,016 of 14,032 conflicting commands even with the original controls visible.

[Compare the same command in both modes](/home/user/data/research/visual-motor-agent/exp_00477/comparison.html) · [Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00477/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00477/summary.json)

![Original, reversed and paired movement accuracy across training](images/accuracy.png)

## What changed?

In A all five lamps are dim. In B both horizontal lamps are bright and the Left and Right buttons exchange effects. The board, target and obstacles stay the same. A separate four-way input gives the attempted move. The movement model can see the two lamps through its visual encoder. It receives no other mode indicator. A shortest route still takes the same number of moves under either mapping.

Both branches start from [vm476](../00476-moving-target/README.md). Fixed trains the movement predictor alone. Live also updates the last 16,448 visual parameters and moves its target projection 0.5% toward the online projection per update. Both projections start at the same online weights. The rest of vision, including the decoder, stays frozen. The movement predictor is a residual convolutional network, trained to predict four successive codes. It sees B examples only.

We took the next 1,024 training layouts from [vm465](../00465-long-mentor/README.md), disjoint from both the earlier 1,024 movement training layouts and the 288 open layouts. Both branches saw the same batches and directions for 2,000 fresh AdamW updates, 192 roots per update, seed 49201. We evaluated saved snapshots after training. The closed exam stayed sealed.

## Did the old rule survive?

We tested all 31,848 directions from 7,962 reachable states. Of 15,924 horizontal commands, 1,892 leave the cursor in place under either rule. We excluded these from the primary comparison. The remaining 14,032 commands separate the two rules. Each entry below counts exact cursor, target and wall layouts. The last column requires a correct prediction under both rules for the very same state and command.

| Vision | B updates | Correct in A | Correct in B | Correct in both |
| --- | ---: | ---: | ---: | ---: |
| Shared start | 0 | 14,032 | 0 | 0 |
| Fixed | 100 | 29 | 13,917 | 6 |
| Live | 100 | 28 | 13,929 | 4 |
| Fixed | 500 | 1 | 14,030 | 1 |
| Live | 500 | 2 | 14,028 | 2 |
| Fixed | 2,000 | 0 | 14,031 | 0 |
| Live | 2,000 | 0 | 14,031 | 0 |

At the end we checked the wrong answers in A against the simulator with Left and Right exchanged. In each branch 14,016 matched B and only 16 matched neither rule. Every snapshot correctly reconstructed all 7,962 input boards in both modes using decoder frame four. This checks the board contents. It does not tell us how much attention the predictor paid to the lamps.

| Model | Mode | Up or Down / 15,924 | Left or Right / 15,924 | Total / 31,848 |
| --- | --- | ---: | ---: | ---: |
| Start | A | 15,924 | 15,924 | 31,848 |
| Start | B | 15,922 | 1,892 | 17,814 |
| Fixed at 2,000 | A | 15,922 | 1,892 | 17,814 |
| Fixed at 2,000 | B | 15,924 | 15,923 | 31,847 |
| Live at 2,000 | A | 15,921 | 1,892 | 17,813 |
| Live at 2,000 | B | 15,924 | 15,923 | 31,847 |

Overall A accuracy near 56% hides complete loss of the conflicting rule. Both branches exceeded the planned severe-forgetting threshold. Neither met the one-point retention advantage for preferring fixed vision. Updating the shared movement predictor alone was sufficient to cause the loss. The visible cue would allow a conditional solution, but a single switch gives no further training examples requiring the old rule.

## Can the planner still reach the target?

We kept the [four-step search](../00475-dream-planner/README.md) unchanged. It chooses the first command of a plan, sees the actual result, and plans again. It receives a Click on visible overlap and has 32 decisions per maze. Each row below uses the same 288 starts in both modes. The original route estimator stays frozen. In the refit rows a separate copy learns shortest-distance labels on 28,188 B training states for 1,000 updates, seed 49202. No route-estimation gradient reaches the movement predictor or vision. A stall is one blocked move. Error is the mean absolute difference in moves remaining on real states.

| Vision | Cost head | Mode | Solved | Shortest | Timeouts | Stalls | Decisions | Error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | Original | A | 93 | 91 | 195 | 3,795 | 7,499 | 1.122 |
| Start | Original | B | 0 | 0 | 288 | 8,184 | 9,216 | 1.803 |
| Fixed | Original | A | 0 | 0 | 288 | 8,175 | 9,216 | 1.122 |
| Fixed | Original | B | 54 | 54 | 234 | 4,574 | 8,183 | 1.803 |
| Live | Original | A | 0 | 0 | 288 | 8,317 | 9,216 | 1.120 |
| Live | Original | B | 54 | 54 | 234 | 4,559 | 8,171 | 1.815 |
| Fixed | Refit | A | 0 | 0 | 288 | 8,319 | 9,216 | 1.031 |
| Fixed | Refit | B | 142 | 141 | 146 | 2,575 | 6,628 | 0.675 |
| Live | Refit | A | 0 | 0 | 288 | 8,470 | 9,216 | 1.029 |
| Live | Refit | B | 144 | 140 | 144 | 2,828 | 6,605 | 0.679 |

The planner lost all 93 original solves in every adapted condition. Updating the movement predictor alone left the original A error on real route lengths unchanged in the fixed branch, yet the planner still failed all 288 A mazes. In B, updating the estimator raised solves from 54 to 142 with fixed vision and from 54 to 144 with live vision. On matched B starts the refit gained 98 and lost 10 in the fixed branch, gained 107 and lost 17 in the live branch. The estimator got extra training and solver labels, so this test cannot separate the benefit of extra examples from adjusting to the lamps.

Even the highest solve count left 144 timeouts. All 144 revisited a position, including 103 that tried to push through a wall or edge. The model reliably predicts individual movements under the new rule, yet a planner without history can keep repeating the same mistake.

The starting A plans, search costs, actions and played routes exactly match vm476. The separately measured route estimates differ on 21 positions by at most 0.00289 moves. Recomputing that readout with the original GPU defaults reproduced vm476 exactly. Using the planner's IEEE float32 setting reproduced this run exactly.

## How this fits the six experiments

[Visual distance](../00472-code-distance/README.md) gave little guidance on detours. [Predicting the next code](../00473-latent-dreams/README.md) maintained correct board contents throughout 860 of 864 scripted 32-move sequences. A [learned route cost](../00474-route-value/README.md) scored real neighbors much better than visual distance. With dreamed neighbors, [four-step planning](../00475-dream-planner/README.md) improved on one step but solved only 83 of 288. Allowing [the final visual layer to adapt](../00476-moving-target/README.md) raised that to 93 in one run. The [earlier imitation student](../00471-dream-lessons/README.md) solved all 288 with different training and access to history. The two tasks ask different questions. Predicting what will happen after a specified action can be reliable even when choosing a good action remains difficult.

## Reproduction

Run `make test run OUT=/tmp/vm477-copy` here with vm451, vm465, vm469 and vm476 available. [Training and evaluation](../dev/navswitch.py) · [Configuration](/home/user/data/research/visual-motor-agent/exp_00477/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00477/SHA256RESULT)

The [CPU verifier](../dev/navswitch_verify.py) checks the splits, mode cues and switch, first training objective, saved weights, sampled codes and movement forecasts, all movement counts, sampled four-step searches and all played routes. Each reported gain or loss applies to this single training stream on the open probes.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00477/tag-verification.log) passed 106 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Freeze the original movement network and let a small module learn how the visible lamps change the command sent to it. Start that module at the identity. Test whether the old mapping survives without replay, and count paired successes on the same 14,032 conflicts. That test would target a control change specifically. A new obstacle type or altered movement physics would need a different test.
