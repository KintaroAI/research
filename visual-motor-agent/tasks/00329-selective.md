# Task 00329 · Is it the mixed examples or simply too many updates?

The provisional writer in [task 00325](00325-ongoing.md) usually sent pure examples to the intended slot but missed the 80% D target on the uninterrupted stream. [Task 00312](00312-transitions.md) previously dropped mixed examples with mature D weights and frozen mature centers. That experiment still sent 777 pure examples to D in error. Isolate the cost of mixed examples while D is being acquired, with the better assignments of task 00325.

## Block gradients only

Use the same A-first 48k movie, every original assignment, every commitment, all routing sums and identical visual readout as Provisional. Keep the whole history including the mixed windows for decisions. Initialize as before from vm-00241 at 960k with frozen vision and 15,808 private values per slot, inherited moments, AdamW at 0.00030 and no replay. Neither the original frozen familiarity probe nor any routing statistic depends on the weights being updated.

- **All** is the archived Provisional arm.
- **Pure** blocks the neural update when any of the last 32 frames crosses a hidden rule or world change. Do not correct a wrong assignment on a pure example.
- **Matched** skips exactly the same number of updates per slot between successive checkpoints as Pure, including the audit checkpoint at 1k. Choose the skipped indices uniformly without replacement using one generator seeded 329. Process segments chronologically, then slots in index order. This diagnostic uses future counts. Both new arms need hidden information and neither can be the deployed rule.

No parameter, moment or clock update on skipped examples. Always advance the observed history and routing statistics. All arms use the same decisions and open lookup. This holds the number of learning steps fixed in the Pure versus Matched comparison, though their timing can change.

## Decision

Measure the same open joint, A, D, food and poison scores at 0, 500, 3k, 6k, 12k, 24k, 36k and 48k. Include forced and suffix controls. Report the number of pure and mixed examples that reached each slot. Require 60% joint, 80% D and 45% food at each of the last three checks. Support filtering as a direction if Pure passes and gains at least two points in mean D across those checks over both All and Matched. Report the corresponding joint changes and every failure even if the average rises. If it works, test a deployable rule without hidden changes next.

Reconstruct the exact masks, starting weights, route decisions and readouts, all clocks and untouched values. Check the common training prefix, skipped losses and update counts. Replay through tick 1,000 with a separate optimizer and independently recount the predictions. Abort for invalid scores, data or verification. One stream, no closed exam.
