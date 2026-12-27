# 00022 · Can a learner save the old skill without a switch signal?

**2026-12-27** · [F00035](../00035-memory-alarm/README.md)

The initial model in F00034 was saved exactly at the known change of training source.
After eight story-to-Shakespeare updates, the old story probe already cost 0.44 extra
bits per byte. Try to recognize a threatening shift from online prediction errors alone.

## Predictions precede updates

Recreate the exact dense F00033 and F00034 training prefixes, starting from random weights.
Record, before each update, two scalars from the same forecasts on the current 2,048 targets.
First use mean surprise in bits per byte (BPB). Then subtract mean forecast entropy, measuring
how much more surprising the observed bytes were than the model itself expected. Use no
source ID, probe, or switch boundary in the detection logic. The second statistic tests whether
naturally harder material can be distinguished from unexpected material.

Run one seed on S→G, G→S, G→H, H→G, plus uninterrupted S, G and H controls. Reuse the
identical first 2,048 updates per source across continuations. Controls keep drawing from
their own continuing permutations for another 2,048 updates. Do not use earlier training
blocks during the other-source phase. Compare exact checkpoint hashes to earlier runs. No
training changes due to alarms. Abort on any mismatch, nonfinite values or future leakage.

## A fixed, causal threshold

At the end of each update from 132 onward, compare the latest four scalar values to the
128 immediately preceding them. Trigger when their mean exceeds the reference mean by
more than the larger of 0.10 BPB and three reference standard deviations. Population
standard deviation, same threshold for both signals. Keep the **first** alarm, including
false alarms during the first source. No restarts, cooldown or tuning. These two readouts
are a comparison of the input evidence, using an identical decision rule.

Maintain a rolling checkpoint every 16 updates and keep the previous checkpoint as well.
On an alarm after update t, save the newest checkpoint strictly before the first update
of the four that triggered (at most 19 updates old). No past examples are saved. Evaluate
this saved model and the final model via the existing causal mixture. Store no candidate
for a stream with no alarm. Replaying numerical checkpoints for verification does not
change training. The recovery target is the F00034 mixture using a known switch.

## Decisions

Keep a detector for further study if all three controls remain silent, both S/G directions
trigger on the first through eighth update after the true change, and the resulting mixture
is within 0.03 BPB on **each** source in both 512-byte tests of its known-boundary counterpart.
Report answers on the two within-story transitions separately. Their original standalone
score did not worsen at the final checkpoint, so a detector there may allocate needlessly.
If both pass, prefer the one with fewer within-story alarms, then the simpler raw measure.
A single supplied batch scale and one training change per stream make this a pilot.
