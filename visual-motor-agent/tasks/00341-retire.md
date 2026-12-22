# Task 00341 · Recycle one of three occupied slots

The fourth private vector in [vm-00325](../00325-tolerance/README.md) can learn E in a short screen. Can we do so within the original three-slot limit? A read-only look at the vm-00317 open results suggested one familiar slot could cover both familiar worlds. Frozen training snapshots suggested a way to choose the direction. This is exploratory. Run a reversed-choice control to check the decision.

## How to decide

Reproduce the last 24k ticks of vm-00317 Steady exactly from its 216k checkpoint. The actual learner sees the same current examples once in the same order. At 216001 and every 61st tick thereafter, when an update is permitted and another slot has the same low-error role, use both current predictors on the same example before updating either. Accumulate the sum of each slot's own code-plus-pixel loss and the sum obtained by substituting its peer. Store no examples for the algorithm. Verify that the original losses and handoff checkpoint reproduce. This is an instrumented reconstruction of a previous life and requires monitoring before the new stream starts.

Rank the two candidates by the ratio of total substitute loss to total self loss on each writer's accepted probes. Lower retires the cheaper one to replace. Higher retires its peer. Do not use exam accuracy, ground-truth world labels or switch indices to make this choice.

## At capacity

Resume vm-00317 at 240k with three slots. Apply the same adaptive refusal, 0.05 tolerance, held requests and 31-tick wait as vm-00325 to vm-00318's seed-333 E recording. Keep predicting with the existing slots during the hold. At the 32nd consecutive request merge the retired center's sum and counts into the survivor's, without changing survivor weights. Reset the retired position to the same vm-00241 private values and AdamW state used for vm-00325's spare. Commit the current key and allow its first update immediately. Never keep a fourth routable private vector, prototype or optimizer. Account separately for the fixed reference and reset source. Use pre-update predictions, no replay during E and no shared-matrix or vision changes.

## Evidence

Check the six-thousand-tick result at 0, 500, 3k and 6k. Score both choices through 12k, 24k then every 4k through 48k if either passes all four floors at 3k or 6k, or at 6k all old floors and at least 60% E. Otherwise stop. Require at all seven late readings at least 60% paired A+D, 80% D, 80% E and 45% food for visual predictions. Compare each old readout including A and poison separately, inspect substitutions and retention of the displaced skill. Verify exact calibration, admission, resets, clocks and scores. Keep the closed exam sealed. A successful test still needs a return to old worlds with learning enabled.
