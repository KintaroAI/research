# Task 00322 · Require sustained evidence before opening a slot

In [task 00321](00321-unbroken.md), the last unused slot opened during the first transition to Discs. That example still carried the high error mark of an unusual transition. When the input became pure motion, the mark changed and the new slot was left representing a short-lived transition. Test one change to recruitment.

## Keep an integer count of consecutive requests

Keep Last and the input records of task 00321. Use the latest 24-to-8 error as the mark. Open the first slot immediately. On every subsequent example follow exactly the earlier choice unless it requests a free slot. Count consecutive requests for that free slot, resetting the count whenever an existing slot wins or a new slot opens. Require **16** consecutive requests before opening the slot. This spans half the duration of a training window. Include **8** and **32** as sensitivity checks and **1** as the exact earlier rule. Keep the count through changes in the mark as long as a new slot is requested. Matching the candidate's initial mark would risk locking in the very transition we want to ignore.

While a request is pending, use the best existing compatible slot. If none are compatible, use the best existing visual match. Keep the usual 0.05 preference within the eligible set. Keep adding each example to its chosen slot. Give a new slot only the current example on opening. No abstention, extra slot, changes to the previous assignments or exclusion of mixed examples.

## Compare on the two paired orders

Keep the full 48,000 observations per order, the 47,963 possible updates starting at tick 38, the same open lookup and all scores and criteria of task 00321. No weight updates. Verify that a count of one exactly matches Last, check all inputs against the earlier archive, reconstruct the rejection and fallback sequences and score every decision independently. Report how often the rule made a writer wait, first use of every slot and the resulting class of each slot. Highlight any trade between faster admission and recovery at real switches. Count slot changes and streaks of mistakes even if all skills reach the aggregate floor.

Advance 16 only if it passes all criteria in both orders and Last did not. Also report the other counts. If an alternative alone passes, require fresh evidence before spending training time on it. This is a diagnosis using a known sequence. Confirm any success on new orbits and schedules before a general claim. Keep the closed exam sealed.
