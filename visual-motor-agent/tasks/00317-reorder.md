# Task 00317 · Transfer the learning margin to an A-first life

In [task 00300](00300-margin.md) a 25% reduction in error was required for a new predictor to take over writing. Three copies preserved every threshold after the first 500 ticks. Yet the first motion transition was barely large enough for the 50% version. A more serious risk comes when every copy initially struggles with a new rule. If none can beat the last writer, the previous skill may be overwritten.

## Compare with the same readout

Take the five visits of [task 00308](00308-surprise.md) with its disjoint board orbits and seed 2 motion tape. The first 240k ticks are A, then 96k D, 240k Discs, 120k A and 120k D. The controller has no world labels or visit information. Each 500-tick episode begins with a choice from the initial 24 images. Choose the best forecast of 17–24 from 1–16 under combined latent and pixel error. **Quarter** uses the 25% margin as primary. **Half** uses 50%. **Three** uses no margin. Reuse the exact writer code of task 00300. Require strict improvement beyond the margin to dislodge the previous writer. With no margin simply use the lowest error, breaking ties by copy order.

All three arms start from three exact vm-00241 copies at 960k with optimizer state, frozen vision, one pass and no replay. Apply 469 updates to the chosen copy in each episode. Use the reading schedule of task 00308 and a common independent suffix readout at all open tests. Report both absolute scores and the difference from the Near and Surprise arms on the same schedule. Compare the first A to D choice and each subsequent change of visit with the best offer available then.

## Decision

As in task 00308, require 60% joint, 80% D and 45% food at every reading from 24k into the first D visit onward. To transfer, Quarter must pass that test and improve mean joint over Three by ten points across the last four visit ends. Rate Half by the same criteria as a sensitivity test. Report changes, offers, the worst scores and any later recovery. Retain all five visits so a return can distinguish forgetting from rapid relearning.

Check the same raw inputs against task 00308. Reproduce every writer decision, compare shared training prefixes right up to the first different choice, check inactive states, clocks, losses and the opening update sequence of each visit. Abort on broken integrity or nonfinite values. No tuning on these runs and no use of the closed exam.
