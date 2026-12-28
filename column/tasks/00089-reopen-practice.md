# 00089 · Can a frozen learner reopen only where a hidden rule changed?

**28 December 2026** · [C98](../00098-reopen-practice/README.md) · [C95](../00095-second-check/README.md)

C95 Target learned all 224 lower rules from upper reports on
four-flip walks. Its lower outputs have a common unknown sign
per learned cycle. [C82](../00082-ambiguous-feedback/README.md)
localized two simultaneous mistakes by consulting neighbors.
Can we combine those ideas to discover changes and renew just
the affected rules without lower supervision or a phase cue?

## What changes

Start each comparison from each of C95's 28 frozen Target
networks at four flips. Retain only the deployed lower pairs,
tables and output signs, learned upper rules and message slots.
Use C95's earlier twelve and later sixteen layouts as two
groups. All continuations are fresh. They share four C80
upper networks. Require exact starts before proceeding.

Continue from the last four-flip vector. At every step flip
four uniformly drawn distinct raw bits and draw new upper
distractors. Run 1,280 scenes. After 1–128 unchanged scenes,
uniformly chosen by the evaluator, silently replace a random
argument of a random lower pair with an unused raw input.
Independently redraw its XOR/XNOR sign. Keep its message slot.
Upper truths now depend on the new lower truths.

1. **Stable** keeps all rules.
2. **Single** makes that one change.
3. **Across** also changes a second cell three places away
   around the original lower ring, on a different learned cycle.
4. **Opposite** instead changes a second cell four places away,
   opposite the first in the same learned cycle.

Hold the first change, second argument side, second new input
and second sign draw fixed where shared. The two replacement
inputs are distinct. Use identical raw scenes and 512 new fair
test vectors per layout across all cases and methods. Exclude
its C80 and C95 practice and probes and the continuation from
tests. Open probes only. No lower labels after C95.

## A local restart

Predict every message and answer before feedback. Return the
correctness of each learned upper XOR reader to its two
senders. Each sender can forward the report of its other reader
to a neighbor via their shared reader, as in C82.

- **Frozen** keeps the deployed functions as they are.
- **Readers** reopens a frozen cell when both of its readers
  fail together. It needs just the direct reports.
- **Relay** requires that both neighboring reports also show
  success. This identifies a single error if at most two
  messages on the cycle have the wrong sign on this scene.
  Two simultaneous errors can be ambiguous. Do nothing then.

After waking, save the current raw input and the complement
of the outgoing bit. This bit anchors the new relative table
at this scene, in the orientation of the still reliable cells.
Initialize empty C95 histories on the deployed pair plus the
two lowest other input IDs. Start predicting with the new
learner next scene. No backdated check. No hidden targets,
world index, change notice, update mask or role information.

Use C95's two checks, reader agreement, conditional second
check, votes relative to the wake input and local stop rule.
Readers recover their answers from guesses and correctness.
Send two changes per active cell. Update sender counts even
when the two readers disagree. Test readiness before revising
every 128 attempts since waking, throughout the continuation.
Freeze immediately on qualification. A frozen cell may wake
again. Charge all attempts, including unfinished and repeated
ones. Freeze the deployed snapshot for test without feedback.

For a matched sign control, **Carry** uses the identical saved
Relay histories and final pairs and relative tables. At test
only choose each offset to preserve its C95 output at local
pattern 00. Use the ordinary zero fallback for a missing vote.
This tests preserving the old functional sign at equal practice
and test cost. It does not simulate alternative wake histories.
Readers and Relay also match on monitoring opportunities,
inputs, training algorithm and per-active-scene budget. Price
the extra exchange and any difference in actual training.

## Decisions

Score Single, Across and Opposite separately on each group.
Require a clean Stable run, no pre-change wakes, detection of
every changed cell, no false Relay wake, exact preservation
of unaffected deployed functions and zero errors on unaffected
upper outputs. At least 90% of changed cells must qualify and
end with the correct pair and full table in the inherited
orientation. On affected upper outputs require at most 5%
late and test mistakes and at least 50% fewer live mistakes
after the change than Frozen. C95 and C82 recovered all rules
in their related settings. One unsolved sender can cost about
half its readers' final answers. Report missed criteria.

Claim localization benefit of the exchange on Opposite only
with fewer false starts, lower total active work and no more
affected live or test mistakes than Readers in both groups.
For Single and Across expect direct reports to suffice. Count
all collateral errors, repeat wakes, detection and recovery
times, costs and any opposite result. Separately test whether
the new sign beats Carry on changed signs without raising
affected probe errors on preserved signs. Count orientation
errors against C95's convention, allow either shared sign per
cycle when scoring valid functions, and distinguish restored
identities from usable messages and upper paths.

CPU only. No tuning. Stop on broken controls, budget or
timing violations, failed independent reconstruction or
different histories, summary or viewer on repeat.
