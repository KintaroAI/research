# F106 · Can recent errors tell us when to spend a backup check?

Proposed 27 December 2026, before replay. [F105](../00105-backup-patience/README.md)
lost 0.02878 bits per character before first participation on spelling returns.
Waiting through one failed check left the initial delay unchanged and went over
budget on eight streams. A bad forecast by the moving pair might tell us to
bring forward a check. A simpler explanation is that any earlier schedule helps.

## Fixed budget

Replay the same open [F98](../00098-rolling-backup/README.md) forecasts from
seed 2701 on CPU. Use [F100](../00100-backup-access/README.md) to check Always,
Never and Clock. No updates, new data or closed exam. Include all 12 histories,
the original two training orders, 20 or 40 G excerpts then 512 plain, swapped
or repeated H excerpts. Keep the 32 alternative G, S and H visits of 128 targets
each. Start each from identical end state within policy, including probabilities,
clock, outstanding check results and rolling errors. No source, passage or
boundary information enters the decision.

Start 32-target frames at the save after excerpt 16. Two eight-target checks
are due per frame, at offset 0, 8, 16 or 24 and eight later modulo 32. Use all
four offsets. As in F100 Clock, omit any wrapped slot before the first due
check after saving. Never transfer checks between frames. Each arm must pay
for exactly half of stream H and half of every single visit, at every offset.
Count every check even if silent. Only checked targets can get a vote and it
costs once to both vote and check. Count logical target forecasts. Both moving
predictors run throughout, with identical learning trajectories and storage.

- **Fixed** checks on schedule.
- **Recent** compares the pair's most recent eight completed Never losses with
  the preceding 128, in bits per character. When the short mean exceeds the long
  mean by more than 0.03, spend the next outstanding check now if none is due
  now and one remains in this frame. Cancel its old slot. Do nothing without
  enough history. Use the F105 check length and margin and one visit's worth
  of history as a local reference.
- **Lag** uses that exact signal delayed by 128 targets. This preserves the
  position in each excerpt while breaking the link to its most recent errors.
  It matches forecast counts exactly. Count advances separately, since their
  frequency may differ. Offset zero cannot move and must agree across arms.

Keep F105's two-failure rule within these paid slots. Start asleep. A checked
backup alone beating Never by over 0.03 on eight targets enables voting on the
next two checks, renewing on success. A check cannot change its own vote.
Split the moving sibling's mass on entering a voting stretch and merge it back
on exit. Keep F100's 1/256 switch rate. The new budget changes the check rate
and forces gaps even when willing to vote. Comparisons with F105 are contextual.
Also include F100 Clock which simply votes on all scheduled slots at equal cost.

## Decision and stopping rule

Require a strict decrease in mean 128-target G return loss after i/o versus
Fixed, Lag **and** Clock. Require earlier first voting than Fixed and Lag by
mean number of silent initial targets, counting a miss as 128. For adoption
also require all 12 histories within +0.03 of Always on stream H and each of
G, S and H visits, averaging offsets equally within each history. Keep the
50% limit in every case. Report 8, 32, 64 and 128 losses, phase sensitivity,
advances, costs, misses and later interruptions. Partition excess loss on G
into initial silence, voting and later silence, separating forced gaps from
failed checks. Show the fraction of paid blocks with a vote.

Stop on mismatched archives or controls, leakage, unequal bills, nonfinite
scores or failed independent reconstruction. Require Never to lose over 0.03
to Always on G in all four swaps and some changed checks on these visits.
Otherwise inconclusive. No tuning or additional policies after inspection.
Shared histories and repeated passages limit generalization.
