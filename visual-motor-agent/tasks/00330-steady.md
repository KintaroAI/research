# Task 00330 · Can the writer decide when to pause updates on its own?

Suppressing updates on windows containing a hidden change in [task 00329](00329-selective.md) brought D over 80% at 24k. Test a directly observable substitute. Keep the same model, images, assignments, recorded keys, initial conditions, scoring and operating point. Test one rule on that same development stream. Never inspect the closed exam.

## One causal signal

For each completed training example, keep the current write if all the most recent 32 proposed writers including this one agree. Until 32 proposals are available, compare all proposals so far. Equivalently, block updates for the first 31 ticks after every writer change. **Steady** uses only proposals made by this point. The 32 corresponds to the length of one example. Do not inspect worlds, future proposals, boundaries, live gradients or evaluation scores to decide. The router remains active while learning is paused. One update on each retained example, no replay or deferred updates.

The control **Matched** skips the same number of examples chosen uniformly without replacement per slot between checkpoints, using the same seed 329 and chronological procedure as task 00329. This control uses future totals. Use the same archived **All** as before. Compare also to the previously measured change-aware Pure result at the end. Do not adjust the duration on these data.

## Test

Start from vm-00241 at 960k with frozen vm-00222 vision. One working Transformer, 15,808 private parameters per view and inherited AdamW states at 0.00030. Keep all the Provisional writer choices and open routes from the A-first 48k stream of task 00325. Measure at 0, 500, 3k, 6k, 12k, 24k, 36k and 48k. Keep the extra 1k optimizer check. The readout uses the nearest committed center from 24 visible frames. Retain the same suffix and forced diagnostics. Report which mixed examples remain in training and how many pure ones are lost, using the hidden labels for assessment only.

Require at least 60% joint, 80% D and 45% food together at 24k, 36k and 48k. Require mean D on these readings to improve by at least two points over both All and Matched. Report joint gains and every failure. Stop on any verification failure. Check causality, masks, matching step counts, idle state and the first divergence, independently replay the opening through tick 1,000 and recount all readings. This is a pilot on known images. Test another order or fresh content before drawing conclusions about transfer.
