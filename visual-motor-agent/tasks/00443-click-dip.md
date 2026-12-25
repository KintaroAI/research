# Task 00443 · Reduce the learning rate briefly after a successful click

Does halving the size of Adam’s step after a hit protect the learned cursor game without losing the ability to learn detours? Mirror the 50% increase of vm-00424 with a 50% decrease. One new Explorer run called Dip, 100,000 autonomous decisions, one seed. Reuse Constant from vm-00423 and Boost from vm-00424. All three start from the exact vm-00423 practice checkpoint and optimizer, with frozen vision, the same fading familiarity penalty, greedy command choice and the same layout and light seeds. No temperature, extra movement credit, replay or teacher corrections. Open tests only.

Apply 0.0000015 to the update on a confirmed successful click and the following three decisions. Renew the four-update window on another hit without stacking. Use 0.000003 otherwise. Wrong clicks do not trigger it. Keep one dense update on the executed command and actual outcome every decision.

## Criteria fixed before training

- Compare with Constant, using Boost for context. Seek a five percentage point improvement in successes per resolved attempt over the full run. Report halves, last 10k, counts of hits, collisions, timeouts, recovery and wrong clicks. Count the updates affected, renewals, the effective mean nominal rate, and how often the reduction affects the following target.
- Freeze learning and remove the familiarity penalty at 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k decisions. At both 75k and 100k require 18 more obstacle wins out of 360, no fewer forced detours out of 144 and at most nine fewer empty games out of 180 than Constant. Check the earlier absolute targets of 18 three-turn pairs out of 36 and 144 empty games at both checks. Report matched wins and losses, direction, retained detours, click opportunities and missed clicks.
- Check all action histories and rates, the shared start through the first hit, selected predictions and Adam updates, then reproduce scores and media from the source tag. The schedule changes both timing and the mean learning rate. One run cannot separate those effects.
