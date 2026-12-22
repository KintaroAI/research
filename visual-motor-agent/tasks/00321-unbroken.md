# Task 00321 · Discover writers on an uninterrupted stream

Can a learner decide where an update belongs without a single supplied boundary after the first observation? Return to the hidden changes of pace in [task 00292](00292-persistence.md). Use real rule transformations and motion clips. Test the decision before spending gradients on it. The earlier [continuous trials](00312-transitions.md) assumed the contexts already existed.

## One sequence, two starting points

Build a 48,000-frame sequence from 16 new board orbits. Each contributes 2,500 frames of letter motion. Keep the board continuous across rule switches. Hold each board seven ticks and cut in at a random age. Alternate A and D. Alternate stable runs of 48–80 actions with rapid runs of 8–16. Draw lengths uniformly including the endpoints and truncate the last run. Balance both initial rules and both starting speeds.

After each board sequence show 500 frames of a new passive Discs recording, then move directly to the next board. Also rotate the sequence by 3,000 frames to begin on the opposite rule. These are paired orders of the same observations. The first begins with A and the second with D. Both begin with a stable run. The learner receives only frames. Keep every example crossing a rule change, a board cut or an entry to or exit from motion. No resets until the end.

## Compare decisions about a completed example

At tick 38 and every tick thereafter, decide where to send the latest complete 32-frame example. The visual key uses its first 24 frames. Each familiarity vote uses a frozen vm-00241 forecast of the last eight from those 24 and the same maximum as in task 00315. Seven uses the most recent seven complete forecasts including the current one. No prediction may use outcomes from its future. Compute the arrays once with circular indexing for efficiency. In each order expose only histories from its own past, with all memory empty at its own start for cold methods.

- **Radius** uses only the visual key and the frozen centers from task 00313. This is a reference for reuse with prior experience.
- **Visual** starts with three empty slots and uses the selection rule of task 00316 with a constant familiar mark.
- **Last** starts empty with the same rule and uses the latest error mark.
- **Seven** starts empty and uses the strict majority of the last seven error marks.

For each cold method immediately add the chosen key and mark to that slot. Maintain its counts and sums across the entire stream. Its familiarity class is the majority so far, with ties familiar. Prefer the last writer within 0.05 of the best eligible cosine, and recruit an empty slot on incompatibility or a best match below 0.5. All overlapping histories count. This gives long visits many votes and can amplify early mistakes. No model training, fixed vision. Compute open lookup separately at the end from the observed 24-frame keys alone, using nearest occupied cosine for everyone.

## Decision

Use the best one-to-one match of slots to worlds on pure windows for scoring only, fixed throughout each run. Keep the original mapping for Radius. Report all pure and mixed destinations, longest consecutive pure mistake, slot recruitment times, final open identification and switches. A mixed example has at least one change among the 32 frames. Label it by the world at the **update tick**. Measure time to eight consecutive correct choices starting at the first changed frame, with the timestamp at the end of the 32-frame example for all methods. Include short endings in the denominator. Break down the delays by pace, with motion separate.

Advance a cold method only if in both orders each world's pure accuracy reaches 99%, the longest pure mistake streak is at most eight, 95% of switches start an eight-correct run within 31 ticks and final open identification reaches 95% per world. Report the 100-tick count too. If several pass prefer the one requiring fewer probes. Investigate a failed recruitment separately from failure after the centers have formed. Reconstruct every frame, prediction error, assignment and score independently. No closed exam.
