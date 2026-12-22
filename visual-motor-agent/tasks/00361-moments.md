# Task 00361 · Does the child need learned optimizer statistics?

The Full arm of [vm-00342](../00342-inherit/README.md) gained 34.90 points of committed paired D+F at tick 250 relative to copying D weights with a fresh optimizer. AdamW uses a step counter to correct bias in its running gradient estimates. Carrying over a large counter while starting with zero moments changes the size of early updates. Separate that effect from transfer of the actual learned statistics.

## Two intermediate states

Use exactly the vm-00342 recording, training assignments and evaluations through 6k. All four conditions copy the same committed D weights at tick 44. Reuse the two audited endpoints in vm-00342, and train two new intermediate policies.

1. Values starts both moments at zero and step zero, as measured earlier.
2. Clock starts both moments at zero but copies the parent's step count.
3. Scale copies the parent's second moment and step count, with a zero first moment.
4. Full also copies the first moment, as measured earlier.

The contrasts in that order add one piece at a time. They are conditional on earlier pieces. No change to key selection, replay policy, frozen vision or shared matrix weights. Keep the same storage bound and no switch labels. The comparison isolates acquisition speed and does not give new capacity to other specialists.

## Test

Use 0, 44, 64, 100, 150, 250, 500, 1k, 3k and 6k, including both committed and live readers. Primary is the same 250-tick paired D+F accuracy on 2,688 conflicts. Call a change of at least five points material in either direction. Report first observed 60% crossing, relative changes on common F cells, untouched old skills and all end floors as in vm-00342. Report clock effects separately from scales and first moments. Inspect acquisition speed without assuming a larger early update is always safe. Stop at 6k or on nonfinite training. Verify identical routes, copied state, training, outputs and scores. The closed exam stays sealed.
