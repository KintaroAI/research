# 00072 · Can two readers teach a changed lower cell?

**28 December 2026** · [C81](../00081-reader-feedback/README.md) · [C80](../00080-local-readiness/README.md)

C80 released individually reliable lower cells with no mistakes
on the final open probes. Both layers originally received their
own feedback. Now keep the eight upper computations fixed and
remove direct lower feedback. Can each lower cell discover a
change and learn the replacement from its readers?

## Local rule and its limit

Each learned upper leader uses two message slots. Route its one
live correctness bit back over its two existing input connections.
A lower cell gets just the reports of its own two readers. Mark
its current guess wrong iff both readers are wrong. With reliable
XOR readers and at most one incorrect sender, that sender's two
readers fail together. Every other sender has at most one failed
reader because the two learned reader pairs are distinct. Thus
this inference should reproduce direct supervision even while
the changed cell experiments with wrong pairs.

This depends on an exact starting network. Use [C80 Ready](../dev/local_readiness.py)
on archived layouts 7401, 7402, 7901, 7902, 8001–8004 with pinned
histories. Run the same start on fresh layouts 8101 and 8102.
Verify all lower and upper pairs and tables before the experiment.
If a fresh start fails that assumption, report it, do not replace
it and leave the fresh group inconclusive. Do not train on a
network that lacks the specified two readers per cell.

## Episodes and matched controls

From each frozen network start eight independent runs, one per
lower cell, plus one stationary run. Give each run 1,280 clean
fair scenes of 24 raw bits and 16 fresh distractors per scene.
After a random 1–128 unchanged scenes replace one randomly
chosen argument of just that lower XOR with a randomly chosen
unused raw sender outside the ring. Change the corresponding
upper targets to parity of the new lower truths. Keep message
slots and active learned readers intact. Use 512 fresh fair test
scenes per run, excluding all prior raw vectors within layout.
All arms see identical scenes for that run.

Predict the entire stack before sending any reports. On the
first joint failure wake that lower cell once and start from its
original random four senders and empty counts on the **next**
scene. Check two pairs for 1,024 consecutive updates, rank all
24 inputs every 128 through 896 with C80's ordinary support
protection, then freeze the winner. Do not reuse the wake scene.
The local decision sees no intended roles, switch time, other
lower reports, test answers or true lower answers.

- **Readers** uses just its own current prediction and the
  joint failure to train on every active scene.
- **Direct** uses identical wake logic, learner and checks, but
  gets the true lower correctness bit for each active update.
- **Lag** also wakes on the same evidence. Train using the
  previous scene's inferred target (guess flipped iff both
  readers failed), starting with the wake scene's target.
  This preserves the reports and wake information but breaks
  the alignment of teaching with current inputs.
- **Frozen** makes predictions and records joint failures
  without updating.

## Decision before results

Count exact new lower rules (pair and all four XOR entries)
at 128-update checkpoints before ranking. Score actual upper
predictions on the two affected outputs after the change,
over the last 256 live scenes and on the final probe.
Report pre-change and unrelated errors, inferred correctness
errors across all cells, wake delays, ties, paired gains and
losses, total pair evaluations, report traffic, sorting, storage
and CPU. Charge active learner predictions once, count frozen
reads separately and show the C80 start cost separately.

1. In each group require no false or missing wakes, no inference
   mistakes at any time, no stationary or unrelated damage, and
   exact agreement of Readers with Direct through every update.
   Require the same wake dates and costs of learning for Lag.
   A wake too late for 1,024 updates fails the test.
2. [C72](../00072-six-from-start/README.md) recovered 118/128
   changed rules. Require at least seven of eight exact recoveries
   in aggregate per group, and at most 10% final and 20% late
   affected upper mistakes. These allow about one unresolved
   fair task in eight at the end and extra delay during practice.
   Require fewer live errors after the switch and fewer final
   errors than both Lag and Frozen in each group. Report every
   failure. Do not pool stationary answers into those rates.
3. Separately enumerate all 16 error subsets within each learned
   four-cell cycle, across all 256 message vectors. Count exact
   inferred error sets and complete restoration of upper
   predictions after flipping the flagged messages once. Show
   explicitly how two opposite errors and all four errors can
   confound local attribution. This is a frozen diagnostic only,
   with no claim about simultaneous relearning.

CPU only, open probes. Stop for broken stream or budget matching,
incompatible C80 anchors, failed independent reconstruction or
nonreproducible histories, summary or viewer. No extra conditions
or tuning.
