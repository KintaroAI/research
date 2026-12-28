# F00130 · Does repeated surprise reveal a gradual change?

**Plan · 28 December 2026** · [Report](../00130-rare-passages/README.md)

[F125](00113-rolling-loss.md) caught all six abrupt
arrivals. Neither [F127](00115-gradual-style.md) learner
had alerted through 2,048 mixed passages in the first
runs in progress. Can several unusual passages provide
evidence that a rolling average diluted? Test for timing
only, without changing any training.

## Decisions on a moving predictor's observed losses

Use the pre-update target losses of the single learner.
No training, weight changes, replay, frozen testing or
closed exam. Check after each passage. A decision may
first affect the following passage. Only the first hit
counts. Test separately in earlier SG and GS histories.

- **Mean** is F125 Rolling with the 32 recent suffix losses
  and 256 preceding ones. Start at 288.
- **Suffix** takes a difficult passage in the spirit of F121.
  Starting at 257, compare mean loss on targets 33–128 to
  the mean plus three sample standard deviations of those
  same losses on the preceding 256 passages. Strict excess.
- **Both** requires that the same check also succeeds on
  targets 1–32 with their own history and statistics.
  It tests whether the evidence spans both parts of the
  passage, as in [F116](00104-prefix-agreement.md).
- **Twice** requires at least two Both events in the most
  recent 128 passages, including the current one.
- **Four** requires at least four Suffix events in the
  most recent 128. It needs no prefix computation.

Use the preceding 256 completed passages even if they
already contain examples after a change. Qualifying flags
are computed once on arrival and kept as bits. No restarts
or feedback from the tests. For diagnosis count individual
exceedances and the largest 128-passage counts on plain
controls. Identity of each passage is for scoring alone.
Count checks, state, preexisting forecasts and no new
model calls. A shared input does not make prefix and suffix
independent.

## Challenge and selection rule

Check the six F125 abrupt streams plus F127 Gradual in both
orders. Use F123 Single for Early and Late, F125 Single
for Fresh, F127 Single for Gradual. Use F123 Plain, F125
Control and F127 Control in both orders. All have 16,384
passages. Compare the alert to the start of the mixture,
including any wait before the first Shakespeare passage.
Verify the F125/F127 Mean decisions exactly. The two earlier
offsets share the Plain control as in F125.

Require no early alert, no alert on any plain stream and
all eight detections within 128 passages. If multiple
alternatives pass, prefer Twice over Four, then Both and
Suffix. This prioritizes corroboration. If none passes,
report a weaker lead only if the same safety conditions
hold, both Gradual delays are at most 1,024 and all six
abrupt delays are at most 128. Keep such a result explicitly
late. Test a qualifying detector with actual promotion and
training separately. Prefer retaining Mean on abrupt changes
if a new method breaks the earlier timing.

These are similar streams with a common seed, one gradual
order and repeated windows. Require identical original and
repeated inputs and outputs, independent reconstruction
and causal suffix checks. Stop on mismatch. Neither a low
false alarm rate in general nor protection of a skill can
be established by offline timing.
