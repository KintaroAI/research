# F00133 · When will an ordinary stream cause a split?

**Plan · 28 December 2026** · [Report](../00133-quiet-stories/README.md)

[F130](00118-rare-passages.md) selected Twice on eight
changes and six largely overlapping controls. In the first
[F131](00119-twice.md) run it promoted a successful pair on
each, and also on two new initializations. Is the good timing
an accident of which examples arrived together? How many
ordinary streams would buy a second learner unnecessarily?

## Independent ordinary passages and paired arrivals

Use the first-encounter story models of F128 after 32,768
TinyStories passages, including Adam moments. Give seed 2702
the even trials numbered 0–10, seed 2703 the odd ones 1–11.
Take 12 disjoint sets of 16,384 normalized 129-byte story
excerpts from GPT-3.5 in TinyStories shards 10–17 in order.
Use one random offset per story, shuffle accepted rows and
exclude any 48-byte match to another accepted row, pretraining,
open probes or either F128 live stream. Keep local shard hashes.
Seed 1332701 for selecting materials.

Train one reader on each ordinary stream and a matched
stream with an unannounced gradual arrival. Seed 1332800
plus trial number. After 4,068 ordinary passages replace
32, 96, 160, 224, 288, 352, 416 and 480 random slots in
successive blocks of 1,024. Independently shuffle the 2,048
Shakespeare excerpts from F128 into these slots. They are
new for these readers but reused across trials. No replay,
probes, label access, schedule hints or closed exam.
Both trajectories run for all 16,384 updates even if an alarm
fires. Score 128 targets before each update, identical AdamW
step and clipping to F128.

## Decide only on the first alert

Compare F131 Twice and F125 Rolling with unchanged parameters.
Use the prior 256 and strict thresholds. Twice needs both
first 32 and last 96 losses high on two passages in the last
128. Rolling compares the last 32 suffix scores with the 256
immediately before those 32. Compute both after observing
each passage. Use live losses only. Log all events for
diagnosis. This is a timing test with no actual branching.

Keep the previous strict gate. Require zero false alarms
across all 12 uninterrupted story streams, no early alarm
on any mixed trajectory and every alert through passage
128 from mix start, no earlier than the first changed
example. Report each failure. Separately count detection by
the eighth Shakespeare example or by 1,024 passages, and
within 128 for streams with at least two Shakespeare passages
in that window. Report whether both triggering examples
really were Shakespeare. Explain false alarms using observed
losses without adjusting thresholds. These are descriptive
secondary checks even if all pass. The trials share two
initializations and a literary corpus. Failure costs in actual
deployment and a general false alarm probability remain open.

Check inputs, identical common predictions, no training
leakage, valid clocks and one update per row, sample direct
forecasts and independently reconstruct decisions. Repeat
from the reproduced F128 opening weights. Stop if checks,
finite values, material identity or repeat fail.
