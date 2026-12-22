# Task 00300 · Separate the decision to predict from the decision to learn

The first two visits of [task 00296](00296-third-copy.md) exposed a problem. The third copy had already begun to learn Discs by the second saved reading in that visit. By the end of Discs both previously idle copies had received updates. Extra capacity offered no guarantee that an unused copy would remain available. In [vm-00282](../00282-crossing/README.md) fast prediction switching made sense. A change in the model receiving gradients is a different decision.

## One mechanism

Give the last writer a preference when assigning the next episode. Start from identical copies at the same vm-00241 checkpoint as task 00296. For each 500-frame episode use the same error on the observed suffix of the initial 24 frames. Assign a new writer only if the lowest error is strictly below the previous writer's error times one minus a margin. First episode uses the usual lower-error choice. Maintain no other route state. No persistence is used in the independent open evaluations.

Use the same three full predictors, no replay, same update count, inherited optimizer and frozen vision. Compare margins of 10%, 25% and 50% (Ten, Quarter and Half) against Three from task 00296 on the same RTX 4090 with no margin. The 25% condition is primary. The others check sensitivity. At the opening of the Discs visit the better untrained copy reduced observed error by about 52% in an exploratory CPU check. These are development choices on a known stream. Keep the closed exam unopened.

## Decision

Retain the previous 816k stream, seven early readings per visit and four endpoints, tests, controls, and integrity stops. Confirm exact agreement with the parent up to the first different assignment. Check every writer choice, the number of changes prevented among offers to switch and the allocation per visit, especially who learns Discs. The preferred mechanism must reach 60% joint, 80% D and 45% food simultaneously at all four endpoints, with at least ten points higher mean endpoint joint accuracy than Three. Check the worst readings after the first successful one and report any temporary failures. If only a sensitivity arm passes, treat it as exploratory. Report the number of complete learned copies and the cost of each inactive one. A win here requires a fresh order or duration check before generalizing.
