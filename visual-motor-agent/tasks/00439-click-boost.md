# Task 00439 · Does a short learning-rate increase on success improve later play?

Start Explorer at the end of the 100,000 demonstrations in vm-00423, before any detours have been learned. Carry its weights, clock, Adam moments and frozen vision into the same 100,000-decision game. Compare against the archived constant-rate Explorer from that study, including its exact training and evaluation settings. One seed, no additional examples or replay.

Change only the rate used by Adam. Once the world has confirmed a successful click, use 0.0000045 instead of 0.000003 for that update and the next three. Another hit renews the four decisions without stacking. A wrong click, collision or timeout cannot start the boost. Success changes the target immediately. The new rate does not revisit the route that led to the click. Log actual rates and check the first boosted steps against an independent reconstruction.

## Readings chosen in advance

- Compare the fractions of completed targets clicked during play. Count a five percentage point improvement over the full stream as meaningful. Report hits per 100k decisions, failed clicks, timeouts, collisions, exploration overrides, boosted updates and average rate. Choices can lead to different future layouts despite shared seeds.
- Freeze weights and disable exploration at 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k. Primary inference test is at least 18 additional successes on the 360 fixed obstacle games at **both** 75k and 100k. Guard against regressions by requiring at least as many successes on the 144 forced detours and no more than nine fewer complete empty-board games out of 180 at both readings.
- Also report the previous absolute goals of 18/36 diagonal pairs in three moves and 144/180 complete empty-board pairs at both readings. Check direction bias and which layouts changed. Keep live and unassisted results separate. A higher average learning rate is a possible alternative explanation for any effect. No closed exam.
