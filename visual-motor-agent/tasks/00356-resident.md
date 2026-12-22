# Task 00356 · Can four specialists take turns with two optimizer histories?

[vm-00340](../00340-repack/README.md) traded idle optimizer histories for a new key and private predictor. Retention by leaving an older specialist read-only is useful, but can it learn again without buying more memory? Keep four sets of values and two sets of AdamW moments. Compare fixed ownership to replacement on demand.

## Same six worlds in both arms

Continue vm-00340 at 48k in both arms with its live, pending and committed states and its recorded history. Preserve the 31 incoming frames and proposal history. Use the five keys and predictions learned so far. Present 60 visits of 800 frames, starting after the final F board. Construct a randomized Euler circuit through A, Discs, D, E, Breakout and F using seed 356. Every directed change occurs exactly twice, including the first change. Use fresh boards with independent phases and continuous simulations for both motion streams. Audit overlap and report any duplicate open histories with a second recount excluding duplicates. Keep the closed exam sealed.

Both arms use identical visual proposals, scores and readouts for a given set of weights. To isolate access to updates, preserve the vm-00340 key policy in both arms. D and F keys continue adapting on accepted inputs, the other keys stay fixed. No switch or identity labels enter learning. Neither arm trains the fixed base, which serves A and Discs. One completed example per applied tick. Keep 32 successive proposals before writing and 32 further updates before promotion. Use no rehearsal or stored examples.

## One difference

Parked can update only the two specialists whose optimizer states were kept in vm-00340. Replace can additionally train any other adjustable specialist. When its proposed writer has no saved optimizer, start with its existing values, zero moments and step zero. Use the same learning rate. On the first permanent commit of that run, replace the least recently committed optimizer history and keep both specialists' values. Failed or interrupted attempts must not evict an optimizer unless they actually made a permanent change. Initialize recency with the parent's history older than the new specialist's. Preserve the same two resident histories, working copy and single pending buffer limit.

## Evidence

At 0, 500, 3k, 6k score all six open sets using both visible and committed values. Continue if either arm has 50% paired A+D and 50% paired D+F conflict accuracy, 65% D and E, 40% food and 45% paddle at 6k. Otherwise stop. Read 12k, 24k and every 4k to 48k. At each late reading require 60% A+D, 60% paired conflicting D+F, 80% D and E, 45% food and 70% paddle. Count evictions, cold activations, mixed and wrong permanent writes, live-only successes and per-world permanent updates. Require useful access for each of the four specialists, defined as at least one correct retained update per specialist and no mixed or incorrect permanent writes. Report actual gain separately. Score ball localization and poison throughout. Verify old and new optimizer states, the stream, routing, saved predictions and metrics. This is one deliberately balanced training stream.
