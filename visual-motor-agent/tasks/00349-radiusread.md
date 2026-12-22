# Task 00349 · Should an uncertain specialist yield to the familiar predictor?

[vm-00332](../00332-fresh/README.md) let an empty router learn two new letter rules but visual lookup often sent A to a new specialist. Three private histories predict better when compared by their errors on an already observed suffix. That extra work might be avoidable. A preliminary analysis on the same open data found a simple fallback. Test it on the other schedules without changing any training decisions.

## Freeze before transfer

Use the archived private vectors, visual sums and predictions from Loaded and Empty in vm-00332 for development and the three order and timing conditions of [vm-00333](../00333-interleave/README.md) for transfer. All schedules use the same open histories. The new stream seed is a training transfer test only. This is a readout ablation. No new training, future frames, open targets, world identity or extra learned state may enter selection. Keep the closed exam sealed.

For every open history start with the nearest occupied visual key. When that key has a majority of high-error examples, require cosine at least 0.50. For at least 32 examples raise this cutoff to the greater of 0.50 and the norm of its accumulated sum divided by its count minus 0.05, exactly the existing write threshold. Below that threshold, use the shared low-error slot if one exists. Keep the original choice otherwise, even with no fallback. The empty case still uses slot zero. A rejected read changes neither memories nor training.

## Decisions

At each original checkpoint contrast nearest, fallback and the diagnostic minimum error on the observed suffix across all three slots. Count changed predictions, helpful and harmful changes, correct retained pairs and motion accuracy. Verify every selected score directly from the existing predictions. For each of the three transfer schedules require 60% paired A+D, 80% D and E and 45% food at every late reading from 24k through 48k. Require at least two points of mean paired improvement over nearest on each schedule without reducing any of D, E, food or poison by more than one point on average. Include short-term performance, failure cases and cost. Stop after this single predeclared rule.
