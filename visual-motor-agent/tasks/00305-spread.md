# Task 00305 · Can visual patterns reserve a place for an unseen skill?

In [task 00304](00304-keys.md) the selector learned from the winners among three specialists that already existed. Here give the selector just the frozen encoder and three empty slots. Each new 500-tick episode may update only one sum and count. We want to see how reliably this could assign gradients, especially on a long motion visit where prediction-error competition used both spare copies. Run this screening comparison before spending a full training budget.

## Stream

Use the same 1,632 episodes as [task 00295](00295-assignment.md) in the original D, Discs, A, D order. For the order control try all six permutations of the first three blocks, each followed by the same second D block. Repeat with the initial slice offset uniformly from zero through six within each episode (draw 305, one independent offset per original episode reused across orders). This changes the phase at which the letters are sampled. Every policy gets the same 24 frames in a condition. These are permutations and overlapping slices of one stream. Do not use the closed exam.

The only representation available is Lag from task 00304. Use the given episode boundary, no teacher, skill label, past example or visit marker. At the first episode allocate the first slot. For each later episode choose the highest cosine to a nonempty sum, breaking ties toward the lower index. If that similarity is strictly below the recruitment threshold and a slot remains, use the first empty slot instead. Add the unit vector to the winning sum and increment its count.

- **Half** has a threshold of 0.50. This is a permissive match.
- **High** uses 0.75. It should separate some confusable contexts sooner but can split a diverse stream.
- **Spread** adapts to the winning slot's concentration, the norm of its sum divided by count. For fewer than eight examples use 0.50. Otherwise recruit if similarity is below concentration minus 0.20. Only the threshold differs. This is the primary arm.

Values are development choices motivated by the within-group spread of task 00304's calibration examples. No tuning on the new results.

## Readings and decision

Measure how often the writer matches the best **single** one-to-one slot assignment to the three skills over the whole stream. The scoring code alone sees the true episode type. Show counts by visit, number of changes inside visits, first use of each slot, and the longest run of errors, which can destroy a skill even when mean assignment accuracy looks high. At visit ends test the same sums on open A, D and Discs histories. Use the same mapping to score the final selectors. Check that keys match a separate calculation, decisions replay from past observations alone and all rows are accounted for.

A route warrants a learning trial on the original stream if it assigns at least 99% correctly, never has more than two wrong episodes in a row and classifies at least 95% of the open histories in **each** world at the end. For order robustness require those conditions on all 12 schedules. Report each arm, including negative results. This experiment assigns no actual weight updates, so it cannot show retention, acquisition or forecast quality. If the original stream works but new orders fail, examine first recruitment and prior slot occupancy before trying to fix the downstream predictor.
