# F00135 · Does retention depend on when the second surprise arrives?

**Plan · 28 December 2026** · [Report](../00135-live-arrivals/README.md)

The original F131 pair split only four updates after a copy
on the sole gradual schedule. F133 is running a timing check
on 12 new schedules. Before inspecting its alerts, test this
on **all twelve** in live training. We know their exposure
counts. In trial 4 only one Shakespeare passage arrives by 128.
The other eleven have two to five. An early split with two
true examples is impossible in trial 4. Keep that trial.

## Only the streams vary

Use F133 Gradual in full, matching its F128 story-only
starting weights, moments, schedule, AdamW updates and
source order per trial. Train the F125 Single and Permanent
controls and F131 Twice on each. Use F133 Plain histories
for the alarm check. No replay, labels, boundary hints,
test feedback or closed exam. No tuning. Replace the prior
copy every 64. Twice promotes it after two unusual passages
within 128, each with prefix and suffix loss more than three
sample standard deviations above its respective previous
256. Score the next passage with both using equal initial
shares on the suffix updated per observed character. Give
the one update to the reader better on the whole passage.
Keep all 16,384 updates per arm and all six F125 test points.

## Score timing and outcomes separately

Retain the 128-passage rule even in trial 4. Require no
plain alarm and no premature alarm. At each trial report
whether the pair passes **all performance tests** apart from
timing. Keep the F131 tests against Single and Permanent.
Require at least 0.03 improvement in Shakespeare from before
the mix to mix end, at most 0.03 lost during return, at most
0.03 extra story loss at either endpoint against pre-mix.
Require final Shakespeare at least 0.03 better than Single,
final stories within 0.03 of Single and both final losses
within 0.03 of Permanent. Require both live components,
overall mix and return within +0.03 of both. Compare live
target counts to Permanent. Lower in bits per character is
better. Count savings only with all criteria. Report both
the strict result and whether every trial met the performance
tests with fewer target forecasts, including late splits.
Distinguish stable roles from exchanging copies. Show the
copy age, actual allocation and test loss at return.

Expect Single to reproduce every F133 mixed forecast and
common checkpoint. Independent reconstruction must verify
those, the first alert against the F133 trajectory, decisions,
assignments, moments, scores and sampled forecasts. Repeat
from independently reproduced inputs. Stop on integrity,
budget, finite loss, chronology or repeat failures. Only two
seeds and a shared Shakespeare corpus. These tests do not
measure the cost of splitting when nothing has changed.
