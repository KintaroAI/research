# Task 00450 · Double Ramp after 500k demonstrations, then continue to one million

Use only the Ramp student and its moving teacher from [vm-00432](../00432-long-teachers/README.md) immediately after 500,000 demonstrations. There is one continuation on one seed. No autonomous training, temperature, dreams, new teachers, replay or closed exam. Keep the original six-by-six game, square commands and frozen shared vision.

## Intervention

Insert six identity residual blocks with [the vm-00414 method](../00414-double-depth/README.md), including the identical new parameters in the separate moving teacher. The student grows from 2,699,200 to 5,398,400 parameters. Preserve all existing parameters and Adam moments with 500,000 updates. Start only the new parameters at zero moments and zero updates. Require equality of the starting student's forecasts and actions with all archived open checks. Verify the teacher before and after growth. Check inherited and new optimizer clocks, measured updates of all six added blocks, and exact steps against a separate implementation.

Continue the original seeded demonstration sequence with 500,000 further decisions. Require a byte-identical initial half, including the lights. Continue the episode across the boundary and train only on the second half. Keep the full-rate dense demonstration updates at 0.00003 and the mature Ramp disagreement weight 0.571546 with a 0.0001 teacher update. The original horizontal-first demonstrator only sees blocks away from its path. Audit actual exposure of both halves and of the earlier autonomous run. Distinguish per-target starts, intermediate decision states and held-out combinations.

## Readings

At 0, 500, 3k, 6k, 12k, 25k, 50k, 75k, 100k and every additional 50k through 500k new decisions, freeze and evaluate the student with no teacher, assistance or sampling. Compare with the original 500k student on the 180 two-target games, 360 obstacle games, 72 horizontal and 72 vertical forced detours, and 36 paired layouts. Measure paths and gains and losses on the same boards. Report the worst dip and recovery. Inspect the moving teacher at growth and after training.

Retention means at least 171 of 180 two-target wins at both 950k and 1M total demonstrations. Look for at least 18 more obstacle wins than the starting checkpoint at both checks, separately requiring 12 or more of 144 forced detours at both checks for evidence of transfer to blocked routes. Report any smaller changes and direction bias. No improvement on blocked routes is a plausible outcome because practice never requires them. Without a six-block control at one million identical demonstrations, growth and extra practice cannot be separated. The earlier 500k autonomous continuation has different data and a different learning rate. Do not use it as a causal control.

Verify the raw recordings, optimizer, frozen evaluation and coverage. Save a video, layout explorer, comparisons, scores, checkpoints and source hashes. Reproduce tests, audits, evaluation, summary and media from a clean tag before publication.
