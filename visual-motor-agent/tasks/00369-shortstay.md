# Task 00369 · Save the first eight updates of a short visit

None of the four 96-tick visits to an adjustable specialist in [vm-00349 Quarter](../00349-uneven/README.md) retained a weight update. Each had at least 37 pure updates. [vm-00335](../00335-offset/README.md) changed the confirmation delay throughout the run, also affecting long visits. Test a narrower change in this bank with replacement.

## Single change

Replay no examples for training. Use the exact original observation schedule from vm-00349 once, starting from vm-00340 as before, including the same incoming active and pending writer. Keep the same 32-consecutive-proposal requirement. On **new** writer activations, use the otherwise idle pending buffer to collect a snapshot at update 8. Promote it at update 32 if still uninterrupted, and immediately use that same buffer for the regular update-32 snapshot. Resume the ordinary promotion at 64, 96, 128 and so on. Count unique retained updates. Promoting the snapshot at 64 adds 24 further updates, never count the first eight twice. Drop the pending snapshot on interruptions.

Keep one working writer, one pending copy, four private vectors, two resident histories and frozen vision. On a cold start use the same quarter rate for the whole uninterrupted run. The earlier first promotion may change which histories survive. Report that separately. Preserve vm-00349's immediate key policy, reader and exact label-free writer schedule. No switch signal or rehearsal. Use the closed exam only as a protected boundary and do not access it.

## Test

First audit the timeline on the fixed assignments. Stop before training if any mixed or wrong update would be retained or if fewer than three of four 96-tick visits to adjustable writers can keep a correct update. At 0, 500, 3k and 6k compare live and permanent scores with vm-00349 Quarter. Stop if A+D or paired D+F is below 50%, D or E below 65%, food below 40% or paddle below 45% at 6k. Otherwise read 12k, 24k and every 4k through 48k.

Require at least three of four short visits to retain something, no mixed or incorrect permanent updates, and the prior six late floors for both readers. That means 60% A+D and D+F, 80% D and E, 45% food and 70% paddle. Report poison and ball. Treat any loss greater than two points in mean late paddle score as a trade. Count effects of the change on 64-tick and longer visits, cold activations, replacement and final values. This is a retention test on known worlds. It cannot alone establish new learning in a single short visit.
