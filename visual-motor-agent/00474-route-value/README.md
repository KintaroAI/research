# 00474 · Learn the remaining route cost from a frozen code

**Complete · 2026-12-26.** Source `exp/vm-00474` · [Plan](../tasks/00489-route-value.md) · [Reproduce](Makefile)

**A small network learned to estimate how far the cursor had to travel.** With the same frozen codes as [vm472](../00472-code-distance/README.md), scoring true legal neighbors by estimated moves remaining gave 89.0% optimal choices. Euclidean distance in those codes gave 55.7%. At required detours the learned score reached 75.4%, versus 42.6% for random legal choice. It passed the planned screen.

[Inspect neighbors](/home/user/data/research/visual-motor-agent/exp_00474/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00474/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00474/summary.json)

![Choices from predicted route cost](images/accuracy.png)

| Score | All 6,540 choices | 4,465 over four moves away | 925 required detours | Mean rank correlation |
| --- | ---: | ---: | ---: | ---: |
| Uniform legal | 47.7% | 48.5% | 42.6% | — |
| Euclidean code distance | 55.7% | 49.9% | 39.7% | 0.099 |
| Manhattan | 67.3% | 54.8% | 0% | 0.528 |
| Expected moves | 89.0% | 84.2% | 75.4% | 0.871 |
| True route length | 100% | 100% | 100% | 1.000 |

A choice has a shortest step and at least one other legal direction that is worse. Ties split credit evenly. The learned estimate gave more credit than Manhattan on 2,740 choices, less on 494 and equal on 3,306. On required detours the shortest directions all increase Manhattan distance even though a legal direction decreases it. The sets overlap.

The mean absolute error across all 7,962 reachable states, including the goal, was **1.11 moves**. Manhattan gave 3.17 and always predicting the training mean gave 4.04. Spearman correlations exclude goals and average the within-maze scores across all 288 layouts. Relative ranking is useful even when a cost is imperfect.

## Supervision and limits

The [network](../dev/navvalue.py) receives only the 64 × 4 × 4 frozen code of an unlit board. A solver supplied the shortest route lengths for every reachable training position on the same 1,024 layouts as [vm473](../00473-latent-dreams/README.md). No open wall layout occurs in this training set. The head predicts a distribution over 0–35 moves. We take the expected length after 4,000 updates of 192 positions with one seed. No predictor or encoder weights change.

This uses privileged training labels and true legal successors during evaluation. It tests what we can read from vision. It gives no autonomous completion rate, no evidence yet of learning cost from clicks alone, and no guarantee the head will score an imagined state correctly. The closed exam stayed sealed.

[Independent checks](../dev/navvalue_verify.py) reconstruct labels, score the saved data, verify sample codes and run the saved head on CPU. Run `make test run OUT=/tmp/vm474-copy` with vm451, vm465 and vm469 available. [Settings](/home/user/data/research/visual-motor-agent/exp_00474/config.json) · [Weights](/home/user/data/research/visual-motor-agent/exp_00474/model.pt) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00474/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00474/tag-verification.log) passed 89 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Give this network the action predictor's own forecasts. Compare a single imagined move and a four-move search, including states too far away for any candidate to reach the target. Measure the actual decisions and clicks with all four directions available, including collisions.
