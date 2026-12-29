# F225 · Can Bridge reach beyond its trained window on request?

[F214 Bridge](../00214-bridge-long/README.md) · [F217 positions](../00217-prompt-shift/README.md)
· [F221 matched controls](../00221-name-place/README.md) · [F224 final-layer requests](../00224-last-retry/README.md)

The fourth layer of Bridge can directly inspect 513–640 raw keys after
the first few blocks. A longer gap puts the earlier spelling outside
this window. Can a short, explicitly timed request recover a far name
while preserving the model's medium-gap performance?

## Frozen protocol

Require both F214 Bridge checkpoints at 100,000 updates, seeds 1461
and 1462, with their individual verified scores and scope checks.
Use F217's Late 8,192-byte inputs as restored in F221. Both mentions
follow a 6,144-byte prefix. The name gaps are unchanged. Keep every
distractor, all four earlier-name and candidate combinations, and
the original right padding. Compare to F221's matched F202 Dense
scores on precisely these inputs. Run in FP32 on the 3090. No fit,
learning, closed exam or ordinary text comparison.

**Base** runs the actual F214 reader. **Last4** runs this same
reader, including the native Key tournament and empty votes in the
first three layers. The final layer computes F214's exact block
window everywhere. Before its output projection, replace four
attention outputs with causal attention to all available raw K/V of
that layer. Use the normalized Q/K and unchanged hidden states from
the current forward pass. All other outputs keep the original
window. No later layer can feed back into the final layer's inputs.

A caller supplies the query just before the second name. Four reads
begin there, regardless of the spelling. No length, earlier location
or candidate identity enters the policy. Only the actual spelling
contributes to the score. The letter after the first is conditioned
on the supplied first letter. This tests requested access on reused,
teacher-forced examples. It cannot establish autonomous retrieval,
free generation or recall across a full 8K gap.

## Decisions

A win requires both strict full-name preferences to follow the earlier
mention. Score both contexts using summed next-byte log probabilities.
Report matching and competing costs in bits per complete name. Count
shared, added and lost paired wins. Use 5,000 shared whole-story
bootstrap draws per gap, seed 225. Give two-sided 95% intervals
for paired gains and cost changes. Also show shared versus different
initials and the presence of either name in the prefix.

**Primary, far.** For each start on the 128 stories with at least
640 intervening bytes, Last4 must reach at least 80% of the shifted
Dense win count, improve on Bridge Base with a strictly positive
lower confidence bound on paired gains, and strictly lower the mean
cost of the matching spelling compared with Base.

**Separate preservation check, medium.** On each start's 128 stories
with 256–511 intervening bytes, Last4 may finish at most five paired
wins below Base. The tolerance is on the count. Report changed
individual stories even if the count holds. State both decisions.
Overall success requires both checks on both starts. Any valid miss
is negative. An unavailable reader or failed admission or verification
leaves the comparison inconclusive.

## Controls and work

Pin F214, F221 and all inputs, including the earlier F202 controls.
Reproduce the F214 original placement for **both** gaps, including
its far scope check. The F214 readers were trained on the 4090.
Allow at most two changed pair decisions per 128 cases and 0.005
mean absolute bits of score drift per reader and gap on the 3090.
Report the largest drift too. Require a positive shifted Dense
denominator and recheck Dense pilot scores on the same device.

Check both initial classes in each gap. Verify the native window
boundaries against the actual spelling positions. Check unchanged
projected states, unchanged logits outside requests, prefix causality
under future edits, direct FP64 prefix sums, agreement with a separate
all-query full final layer at the four positions, and independent
log normalization. The parallel final layer is a pilot control only.

Charge all native rectangles including empty votes plus four 8K
rectangles per head in layer four. Report useful causal pairs,
unscored reads, raw K/V storage, time and peak allocation. One fixed
request adds linear work to the O(n log n) reader at fixed width.
Every-position full access would be quadratic. No speed claim.

Reload both checkpoints and independently verify all scores, request
positions, work and verdict. Stop on failed checks, nonfinite values
or eight total GPU minutes. Target five minutes.
