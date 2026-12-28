# F00123 · Can a story learner decide when to split?

**Plan · 28 December 2026** · [Report](../00123-notice-style/README.md)

The initial [F122](00110-natural-practice.md) Winner fits
assigned 2,046/2,048 Shakespeare passages to the same specialist
in each order. The identities differed. Reversal in F121 was
easier to distinguish. Repeats are pending. Both comparisons
offered two copies at the start of the mix. Can a predictor
initially learning alone decide when a second one is needed?

## Natural stream

Use F111 Most at 32,768 in each order, seed 2701. Keep F122's
entire 12,288-row mix and return in ordinary spelling with the
same 506 open probes per source. No labels, onset information,
previous examples, original readers or test feedback reach a
learner. Never use the closed exam. Preserve one update on
each full 128-target passage after forecasting. The moment
there are two learners, deploy and train by F122 Winner.
No lower rate, replay or teacher. Only compare when to promote
one temporary copy. The network cannot release it in this test.

Take 4,096 more ordinary H passages, the first unused F109
rows immediately following F121's last selected index. Require
48-byte separation against training and held examples. Start
each stream with the same first 4,052 (**Early**) or 4,084
(**Late**) of these, insert all F122 passages, then append the
remaining 44 or 12. Each receives 16,384 updates. Offsets
follow F119's two phases within a 64-row block. **Plain** uses
Early's order with the original H excerpts at the Shakespeare
positions. Log the first alert from each detector through this
entire unchanged control without acting on either. Report all
false detections on the shared warmup as well.

## One change at a time

- **Single** uses only the moving learner throughout.
- **Permanent** starts with two identical learners from row
  one. It can specialize in the opening stories before seeing
  any Shakespeare.
- **Progress** takes a temporary copy before each 64 new
  passages, including at zero. Compare the last 32 complete
  suffix forecasts with it. Follow F119. After this block,
  promote that snapshot if the moving learner saved more than
  0.03 bits per character on average. The temporary copy makes
  no contribution to service before promotion.
- **Loss** keeps the same temporary snapshot. At the same
  boundaries, compare the moving learner's most recent 32
  suffix losses to the preceding 256 using F118's heuristic.
  Signal if their mean exceeds the earlier mean plus five
  times the earlier sample standard deviation multiplied by
  sqrt(1/32 + 1/256). First eligible at 320. No forecast from
  the temporary copy is needed before promotion. F118 used
  frozen prefix losses. Here suffix loss comes from the
  learner that continues updating.

Always include weights and moments in a snapshot. After an
alert cease monitoring, promote the latest snapshot, and
make it available from the next row only. Compete over all
128 observed targets, first index wins ties. The copy which
predicted better gets the only update. The equal mixture of
two readers is reset at the start of every suffix, reweighting
after observing each character. All arms share F122's CPU
optimizer and effective rate 0.0001. Count all live targets,
including monitor checks, snapshots, updates, workspace and
persistent state, separately from tests.

## Criteria before running

Keep the 0.03 bar in bits per character. Require each offset
and order separately. Freeze for probes at opening, end of
initial H, after 256, 2,048 and 8,192 mixed passages and at
16,384. Also compare first and last 256 Shakespeare passages,
assignments, orientation and flip count, ordinary and
Shakespeare live mix components and all returning passages.

1. No alert on Plain or before the mix. Detect within 128
   passages of mix start, as in F119. Record delay, exposure
   of each snapshot and failures. Never use this test of
   timing in training.
2. Gain 0.03 or more on Shakespeare from the end of initial H
   to the end of the mix. Lose at most 0.03 on Shakespeare
   by the end of H return. Keep ordinary probes within +0.03
   of the end of initial H at both later endpoints.
3. Beat Single by at least 0.03 on final Shakespeare and
   stay within +0.03 on final H, both live mix components,
   the entire mix and the return. Match Permanent within
   +0.03 on both final probes and the same live scores.
4. Credit an autonomous split only if all three conditions
   hold. Credit a savings over Permanent if it also used fewer
   live target forecasts. Prefer the cheaper trigger only when
   both pass. A successful detector alone does not establish
   retention. If neither passes, distinguish missed detection,
   lost competence and misallocated updates.

Reject duplicate practice, changed starts, inconsistent
predictions, clocks, decisions or earlier histories and
nonfinite loss. Require independent verification and exact
repeat from reproduced inputs. The two offsets share a
single schedule and most observations. Earlier practice is
ongoing and interleaving is strong. These are local claims,
not a held-out validation of the detection thresholds.
