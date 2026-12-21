# Task 00233 · Follow-up reading of the saved teams

The owner asked during training whether having 20 pretrained predictors could hide forgetting. This analysis was added after launch. It uses existing checkpoints with learning off. It does not change the training plan, selection, exposure or primary tests in [the original plan](00233-challenge.md).

At 0, 60k and 420k new ticks, score all 20 individual predictors separately at +16 on assignment 0 and on the two currently trained assignments. Use the same four open recordings, starts, frozen image interface and pixel detector. Show the change for matched IDs, including losses and new hits, utilization and the number of drops at least two points. Compare to the cold initial prediction, which repeats the last encoded state. It is a weak baseline for the warm models.

Follow the initial active trio as a group by evaluating its original IDs using the weights at each later save. The difference from its starting score shows how much the team's predictions changed with learning. The remaining difference to the actually selected trio measures the effect of which IDs are used at that checkpoint. This decomposition depends on which group we hold fixed.

Only the warm predictors received training on assignment 0 before this experiment. All cold Transformers begin after withdrawal, so their scores on 0 measure generalization. The frozen codec has seen assignment 0 in both settings. There is no clean cold acquisition and withdrawal sequence here. Even a loss on 0 alongside improvement on 1 and 2 could reflect competing shade rules. Do not infer catastrophic forgetting from a drop in aggregate accuracy alone.

The owner also suggested that early switching might help Cold learn. Count both changes of the winning incumbent ID and replacements by outsiders, plus IDs receiving any update. Show the first 1k, 1k–5k, 5k–10k, 10k–20k, 35k–60k and final 25k beside the learning curve. Count changes only between consecutive contests within each interval. The random controls match how often swaps happen. They test which choices help, not the causal effect of varying switch frequency.
