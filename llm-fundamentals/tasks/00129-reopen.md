# F00141 · Can uncertainty reopen competition?

**Plan · 28 December 2026** · [Report](../00141-reopen/README.md)

[F140](../00140-second-chance/README.md) checked twice and
committed irreversibly. Can a solo reader reopen competition
when its errors rise? Does its uncertainty give earlier warning?
Keep the winner rule fixed. Compare future predictions, time,
reactivations, switches and recovery after a change.
Leave the earlier lower first threshold proposal for another test.

## Shared experiment

Use the [F140 protocol](00128-second-chance.md) unchanged for
learning, paired episodes, warmup, scoring, work, timing and
replication. Start all twelve F135 Twice pairs from the same
endpoints, eight draws per pair. Both readers score every
training passage before one updates. The prediction rules
share identical weights over time. No replay or closed exam.
Use TinyStories GPT-3.5 shards 18 then 19 as needed, fresh
Gutenberg Shakespeare excerpts and seeds 1412701, 1412702,
1412800 plus episode for scheduling and 1412900 plus episode
for timing. Exclude both F139 and F140 lanes and all earlier
F140 history exclusions. Retain the 64 ordinary opening
passages for calibration. Score only the following 256.
Report results by seed for first and later returns and
ordinary stories in both streams. Also report mixed loss.

## Three choices and a reference

- **Second** is F140 with calls at 32 and 64, no reentry.
  Keep **Always** as the shared full mixing reference.
- **Error** checks before every scored prediction while solo.
  Take the active reader's mean loss on the 32 observed
  targets immediately preceding that prediction.
- **Confidence** checks the larger of two standardized signals.
  The first is the same loss. The second is mean Shannon
  entropy of the reader's last 16 predictive distributions
  including the one just produced for the next target.
  Use all output classes, before looking up that target.
  An uncertain forecast can call for help on that very target.
  Use observed performance alone to decide who stays.

Calibrate each reader separately on the opening 64 passages
of each draw, before any scored passage. For each signal
standardize over 64 × 96 windows with sample standard deviation.
For each rule use a strict cutoff halfway between the 18th
and 19th largest per-passage maxima. This fixes the initial
alert rate on calibration at 18/64, close to F140's 28.2%
on mixed-stream stories. Freeze both cutoffs. This matches
opportunities on calibration only. Report actual work, extra
alerts, entropy-only calls and elapsed time. The quiet reader
has only ordinary stories for calibration, a potential weakness
on returns from Shakespeare. Never use a source or event flag
in a prediction.

Begin each passage with the busy reader, as in F140. At an
alert, catch the other up through all observed targets,
retaining its cached state if available. Charge for all missing
forecasts. Mix from equal shares and update them by the
probability assigned to each observed character. As in
[F116](../00116-prefix-agreement/README.md), keep both until
the winner on the preceding 32 targets leads by eight bits on
the new observations. Reader zero wins ties on the prefix.
Charge both readers on the crossing character. Give the winner
16 solo forecasts before allowing another alert to avoid
immediate retriggering from the same evidence. Never revise
a forecast. Reset at the next passage. A switch requires
handing control to the other reader for at least one target.

## Recovery and decision

Natural passages seldom change source in the middle. Add
a paired diagnostic at the first replacement in each episode
using the common pre-update state. Join the story through
target 64 with the play's targets 65–128 and vice versa.
Score without learning or informing any rule. No stitched
passage enters the main stream or timing. Compare loss on
65–128 by direction, first active use of the incoming reader
and time to regain solo control, counting failures. Check
whether that reader actually won the remaining predictions.
Report true reentries after release separately from first
invitations and continuous sharing. Artificial boundaries may
themselves cause surprise.

Keep F140's primary gates per seed. Require excess loss over
Always at most 0.03 in each of four groups and the busy reader
alone worse by over 0.03 on first returns. Require at least
35% fewer forecasts per seed and stream, at least 10% less
aggregate sampled CPU prediction time per stream on both runs.
Prefer a continuous candidate only if it passes and improves
pooled first loss or mixed loss versus Second without worsening
the other by over 0.003. To credit entropy require it also
improves one of those losses versus Error with the same guard
and saves within two percentage points of Error's work or
better. Treat recovery as diagnostic. Report near misses and
whether extra work, timing or a seed explains gains.

Time cached CPU execution including routing and catch-up.
Verify decisions against full causal traces, sampled per-target
loss within 0.0003 nats. Repeat from scratch. Stop as
inconclusive on contamination, nonfinite output, a failed
audit or a deterministic mismatch. No tuning on scored rows.
