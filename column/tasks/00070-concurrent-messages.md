# 00070 · Can both layers learn from the first scene?

**28 December 2026** · [C79](../00079-concurrent-messages/README.md) · [C74](../00074-frozen-messages/README.md)

C74 learned all 16 upper rules after a human stopped lower learning
and started upper learning. The bottom was already exact. A continuous
upper learner will start with unreliable forecasts that can pollute
sender rankings and even the votes on the correct pair. Is a supplied
boundary necessary here?

## Streams and clocks

Reproduce C74's bottom and Learned upper on 7401 and 7402. Add
7901 and 7902 as fresh layouts. Keep the 24 independent fair inputs,
eight hidden adjacency XORs and upper true four-bit parity of two
disjoint adjacent pairs. Only the eight lower forecasts and 16
distractors feed the ordinary upper learners. The mapping is fixed
within a layout. Keep local correctness feedback at each learning
layer. No routing labels, confidence, switch cue or test information.

Use C74's 1,024 bottom scenes followed by its 1,024 upper practice
scenes. Add 16 independent fair distractors to each early scene.
Retain the same 512 recipient and 512 donor probes per layout.
Verify no practice/probe overlap. Keep C72 Six at two checks and
six histories per receiver, revising four slots every 128 updates
until the last block. No reset. Use identical starting slots at
each level. Keep every failure.

- **Staged** trains lower only on scenes 1–1,024. Freeze actual
  lower leaders and train upper only on scenes 1,025–2,048.
- **Concurrent** trains both layers throughout. Gather all lower
  predictions, then all upper predictions, before any feedback on
  that scene. Upper targets always use the true four raw bits.
- **Oracle** trains a separate upper layer throughout on true
  messages in the same slots with the same distractors. It needs
  privileged answers and no lower learner.

Compare Concurrent at 1,024 with final Staged at matched pair
updates and correctness bits. Take frozen states before any
revision due on that scene. The continuing run retains sorter
counts through 1,024, costing 128 extra sender observations per
cell versus a 1,024-update learner. Compare at 2,048 on matched
environment scenes and identical late raw inputs. Concurrent
spends twice the pair updates then. Staged also pays frozen
lower reads. Report both clocks, memory, sender counts and tests.

## Decision

Use fresh frozen recipients every 128 updates. Keep a single
fixed panel without feedback. Repeat C74's whole-vector donor
and distractor-only swaps at each endpoint. Track live errors,
ties, demotions, untied paired differences on shared late scenes,
access, exact routes and whether the relevant lower answers
were correct before the upper updates. For each upper receiver
trace contradictory reports on the intended pair and losses of
access. Compare histories when actual late messages agree.
Earlier training changes rankings and ballots together, limiting
causal attribution to either component alone.

At both clocks separately apply C74's positive limits on **each**
layout. Require at least 85% recipient accuracy, 80% live accuracy
over the last 512 updates at that clock, at least 1,800 donor
disagreements out of 4,096, at least 80% joint original and donor
success there and at most 10% distractor flips overall. Require
at least seven exact lower leaders and six exact full paths for
learned layers. Oracle must meet the accuracy and swap limits
and solve at least six upper leaders, at the corresponding
update count. It has no lower path.

Call concurrent learning sufficient at a clock only if both it
and final Staged pass, Oracle passes at that clock, and Concurrent
trails neither reference by more than ten points on late live
or recipient accuracy. Without successful references keep
attribution open. Report layout-level reversals and exact solution
losses. Distinguish needing more updates from needing an imposed
boundary. This tests timing with local supervision, not automatic
discovery of the decomposition or generalization to unseen rules.

No extra runs, tuning or conditions. CPU only, open probes.
Stop for C74 drift, budget or timing violations, failed independent
reconstruction or failed repeat of evidence, summary and viewer.
