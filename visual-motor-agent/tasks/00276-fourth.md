# Task 00276 · Can one replay update per four new updates meet the joint target?

Iteration 2 of at most 40. At 24k, vm-00260 improved joint accuracy by 28.63 points over Gentle to 37.00%, yet remained 3,071 joint hits short. D and food had margins of 8.87 and 6.86 points. Change only the interval, from eight D updates to four per old A window. Use the same ordered sequence of A episodes as Gentle. This doubles the replay cost to 5,628 extra updates per 22,512 D updates. Compare to vm-00260 and vm-00253 at equal D exposure.

Use seed 1 from vm-00241 at 960k with the original AdamW moments and step 900,480. Keep the RTX 3090, the same Transformer and frozen vm-00222 vision, 24 frames predicting eight, AdamW at 0.0000075 with zero weight decay, and the same sequence of D episodes. No world labels or Discs reminders. Each 500-tick episode has 469 ordered updates. Each consecutive group of four D episodes consumes one stored A episode, beginning with an A update.

Read the fork and 500, 3k, 6k, 12k and 24k new D ticks. Require correct predictions for both +7 histories on at least 60% of the 13,349 disagreements, D accuracy at least 80% and food centers within two pixels at +8 at least 45%, simultaneously. Use unrounded scores on open recordings 1001 and 3001–3003. Keep the final exam closed.

Stop on an invalid input, checkpoint, nonfinite state or wrong optimizer clock. The first trial rose from 1.87% joint accuracy at 12k to 37.00% at 24k, so low early scores alone cannot rule out late improvement. Stop at 24k unless a scheduled reading has met all three thresholds. Confirm on the same trajectory at 48k if eligible. Require a pass at both 24k and 48k for success. Report early deficits and regressions.
