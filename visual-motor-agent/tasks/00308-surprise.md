# Task 00308 · Should a familiar-looking input surprise its assigned predictor?

The visual keys in [task 00305](00305-spread.md) let a broad cluster of A examples absorb D. In vm-00280's training log, after learning A the first Error copy still won when D returned. Its error rose to 0.2458, about 14.7 times the mean of its previous 32 episodes. The absolute change in a copy's own predictive error could justify recruiting another copy even if all the competitors are initially poor.

## One intervention

Use three identical vm-00241 predictors at 960k with their original optimizer states, shared frozen vm-00222 vision, no replay and 469 new updates per 500-tick episode. Give the controller only the first 24 images, no world labels or visit boundaries. Use a unit Lag key and slot sums as in task 00305. Begin with empty sums. When no slot is occupied or the best cosine is below 0.50, take the first unused slot if one remains. Otherwise prefer the previous writer if its similarity is within 0.05 of the best occupied slot. Call this Near. The lower fixed threshold aims to avoid splitting motion or A too early. These are development choices.

**Surprise** changes only the handling of an occupied choice. If the selected slot has at least 32 previous writes, compare its observed suffix error (latent plus pixel MSE for observations 17–24 predicted from 1–16) to three times its own running mean. If it exceeds this threshold, inspect the other occupied slots. Prefer the lowest-error other slot that has at least 32 writes, a strictly lower error and an error no greater than three times its own mean. If none qualifies, take the first unused slot if available. If none is available, keep the original selection. Do this check once per episode. Update the selected slot's error mean after the decision using its pre-update error and gain one over the smaller of 32 and its new count. Only that slot receives the key and weight updates. Both arms record all observed error components for audit. No past images are stored in selector state. The threefold threshold is a hypothesis chosen on prior data.

## Fresh order and content

A for 240k, D for 96k, Discs for 240k, A for 120k, D for 120k. Use consecutive new letter episodes from A index 5000 and D index 8000. Verify orbit separation from earlier training and the standard open boards. Use seed 2 passive motion episodes 120–599, disjoint in time from the seed 2 calibration histories in task 00304. The order deliberately starts with the wider group, where the earlier approach failed. One new training stream, same initial weights. Preserve the closed exam.

Use all three predictors' independent suffix errors for the primary open test in both arms, including unused copies. This tests the writer policy with a common readout. Score individual forced predictors and a purely visual lookup separately. For the latter use Near with no prior writer on each held-out history and do not update the sums. Report both costs. Use the original +7 joint, individual A and D, +8 food and poison tests. Measure before training, at 500, 3k, 6k, 12k, 24k, 48k and 96k ticks into each visit, as well as 120k, 192k, 216k and 240k where available. Include each visit end before the next task trains. No learning from the open readings.

## Decision

Check all routes, clocks, input hashes and idle state. Verify equality of the two arms through their common prefix and replay the opening of each visit independently, including the first D episode. Stop on invalid state, divergent common-prefix results, broken audit or nonfinite values. No early stopping for low scores since losses followed by recovery matter.

Advance Surprise only if it recruits a distinct writer for the first D episode, passes 60% joint, 80% D and 45% food at each reading from 24k into D onward, and gains ten points of mean joint at the four post-introduction visit ends over Near. Report the worst readings after D is introduced, all surprise events and actual reassignments, and the visual selector's results even when it fails. A successful order still has known episode boundaries, three full copies and three already familiar kinds of images.
