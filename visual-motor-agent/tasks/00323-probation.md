# Task 00323 · Use a slot before committing its routing key

[Task 00322](00322-patience.md) found two opposing risks in one stream. An immediate decision stored a transition under the last free slot. Waiting for 32 requests found a stable key but assigned 12 consecutive pure motion examples to the wrong slot.

## Separate temporary activation from commitment

Reuse the 48,000 frames and two orders. Keep the latest error mark, cosine and 0.05 preference in task 00322. Keep **ThirtyTwo** as the reference. Its first choice is immediate. When a free slot is requested later it requires 32 consecutive requests, meanwhile sending the observations and model updates to an existing slot.

- **Provisional**, primary, uses the requested free slot immediately for the proposed model update. It makes no change to any visual sum, count or familiarity statistic during the first 31 requests. At the 32nd, initialize the new slot's routing statistics with that current observation alone. The last **active** slot is the previous choice. Uncommitted slots are ineligible when comparing existing slots. If the requests stop, leave the free slot available. No earlier observations are replayed. Any model updates made during the provisional period would persist in the slot.
- **Wait24** is a timing control selected after seeing the earlier result. Reuse the earlier delay rule, keeping everything in the existing slots until the 24th consecutive request. This is one visual history and falls inside the apparent useful range for this sequence.

Test only proposed writes and actual routing statistics. Do not change predictor weights. Count all 47,963 choices per order, including any short provisional groups that never become permanent. Retain the [same criteria](00321-unbroken.md) for pure accuracy, consecutive mistakes, recovery and independent open lookup. Also measure how often a quick recovery is followed by a run that misses all the pure windows in that visit. Treat that as failure. Report active and permanent opening ticks, mixed assignments, and the numbers of temporary assignments and abandoned temporary assignments. Independently verify the prior control, inputs, timing and every choice. Keep the closed exam sealed.

Advance Provisional only if it passes both orders. Compare to the simpler delay without selecting a new threshold on these observations. Confirm either success on unseen streams before a long run. This test is on development data.
