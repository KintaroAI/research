# F00134 · Can a partial backup learn a new style as it arrives gradually?

**Plan · 28 December 2026** · [Report](../00134-partial-twice/README.md)

[F129](00117-compact-split.md) saved one subset of weights
and optimizer moments until a change. Both choices passed
on abrupt changes between familiar styles. Can either still
match a complete backup on the [F132](00120-first-gradual.md)
first encounter? The two original F132 starts both alerted
at 4,100, only four updates after the snapshot. The hard
part may be learning with much of the learner frozen.

## Four fits on unchanged passages

Recompute the Twice alarm online. Change only which weights
are backed up and can subsequently learn. Use both F132
stories-only starts after 32,768 GPT-3.5 TinyStories passages,
seeds 2702 and 2703, and their exact moments. In each of
16,384 steps predict 128 targets before the update. Keep
AdamW at effective 0.0001 with norm clipping at 1. Every
64 passages replace the private backup including moments
and clock. Train all original weights while waiting.

After each passage starting at 257, check whether both
the first 32 and last 96 losses per character strictly exceed
their respective previous 256 means plus three sample standard
deviations. On the second such passage in the last 128, retain
the current private path and promote the most recent private
backup. Both use the current shared weights, frozen in one
allocation without moments. From the next passage, start
each scored suffix with equal shares and update the shares
after each character. Give the single training update to the
lower total loss over all 128 targets, first on ties. No
replay, source labels, inherited assignments, switch cues,
probe feedback, closed exam, tuning or release.

- Interface keeps the feedforward layers, tied character
  weights, position embeddings and final normalization private.
- Late keeps the feedforward layers and last block attention
  private.

Reuse F132 Single, Permanent, Rolling, Twice and the paired
ordinary control. The full Twice trajectory controls for the
alarm, snapshot age and forecast budget. Permanent starts
with two identical learners. Use the same 4,068 stories,
eight blocks of 1,024 with 32 to 480 Shakespeare passages
in increments of 64, then 4,124 returning stories. Keep
the six F132 open tests of 506 passages per style at 0,
4,068, 4,324, 6,116, 12,260 and 16,384.

## Criteria fixed before training

Apply every F132 requirement to each fit. Require no alarm
on the ordinary control or before the first changed passage.
Promote by passage 4,196. Require a Shakespeare gain of at
least 0.03 bits per character during mixing and a loss of at
most 0.03 through return. Keep story loss at both endpoints
within +0.03 of pre-mix. Finish at least 0.03 better than
Single on Shakespeare, within +0.03 on stories. Match
Permanent on both final losses within +0.03 while making
fewer live forecasts. Match both on all four live losses
within +0.03. If Rolling passes F132, also match it on both
final and four live losses within +0.03.

Additionally match full Twice within +0.03 on all four
live losses (mixed stories, Shakespeare, whole mix and
return) and both open styles at both mix end and final.
Use F129's minimum 15% reduction from Twice in all three
counts. With W weights per original model and P per private
group, require 3(W+P) values while monitoring, W+5P after
promotion and W+P weights at inference. Count weights and
Adam moments. Exclude scalar clocks, detector history,
activations, transient workspace and probes from those
counts. Report monitoring overhead, test and live forecasts,
assignment switches, updates by source, first and last 256
Shakespeare scores and individual roles separately.

Require both seeds. Prefer Interface for its smaller storage
if both pass. A failure on either seed rejects that subset
on this schedule. Distinguish a learning penalty from loss
during return. The same arrival and reused texts limit the
claim. Verify inputs, common predictions, private inheritance,
shared storage, clocks, assignments, scores and decisions
independently. Repeat with reproduced F132 inputs. Stop as
inconclusive on a mismatch, nonfinite scores or failed repeat.
