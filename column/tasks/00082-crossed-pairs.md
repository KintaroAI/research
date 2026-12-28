# 00082 · Can old readers compute the missing pair messages?

**28 December 2026** · [C91](../00091-crossed-pairs/README.md) · [C88](../00088-transfer-pairs/README.md) · [C86](../00086-shared-pairs/README.md)

C88 trained two new readouts on different frozen predictions.
When neither could express the new rule, all 831,040 strict
preferences after eight reports hurt. Test whether the same
frozen components can provide a missing third option. First
test continuous availability. Delayed opening and economical
selection are separate proposals.

## Proposed wiring

Pin C86's two learned networks. Each reader's Demand and Shuffled
routes use the same four raw addresses. Inspect only those
addresses to choose connections. On 35 readers the two partitions
differ. Call the smallest address a, its Demand partner b,
its Shuffled partner c, and the last address d. The old signed
messages represent ab and cd for Demand, ac and bd for Shuffled.

- **Select** repeats C88, choosing between new four-entry
  tables on those two pairs of messages.
- **Cross** also calls the old frozen Demand upper table on
  the predictions for ab and bd. Call the old frozen Shuffled
  upper table on ab and ac. Train one additional four-entry
  readout on those two outputs from scene one. Both old upper
  tables learned XOR up to sign in C86. The repeated bit should
  cancel, giving ad and bc up to sign. The new readout must
  learn to use the actual resulting signs.
- **Original** pays for the same two old upper calls and the
  same additional readout, with each old upper given its own
  original inputs. This controls extra computation and votes.
  It should yield two copies of the old parity answer.

No learner beyond the original senders sees raw values. The
wiring rule uses knowledge of parity. The old computations,
positions and tables must all remain unchanged. If the original
routes coincide, no crossed pair is available. All three methods
then use Select with no extra calls. Report those 13 readers
separately. No gating based on practice evidence or replay.

## Comparison

Repeat all 1,152 C88 tasks. For each of the 48 readers the
evaluator takes three possible partitions of the four positions
and all eight nonlinear two-input Boolean rules over their two
unsigned pair parities. Each has one rare entry, either a one
or a zero. Check all 16 input patterns. A learner receives no
partition, sign or target hint. Train from zero on each of
the 1,820 subsets of four rows, 12,870 subsets of eight, and
1,820 subsets of twelve, in increasing binary order. Hold out
every other row. Practice labels, cases and budget match C88.

Use C88's per-entry majority, falling back to the observed
overall majority on a tie or missing entry, then to zero.
Each method guesses before receiving one correctness bit.
Recover the answer and update every available candidate.
Choose before each guess and again after practice by the
fewest contradictory votes. Sum the smaller count per entry.
Prefer Demand, then Shuffled, then the new candidate in ties.
Freeze through all tests. Require each Select result to match
C88, including live errors. Retest all old tasks before and
after and check table hashes.

## Decisions and diagnostics

Primary outcome is error on unseen rows after eight reports.
Weight each task and practice subset equally. Report all
starts, all eligible, each of the three possible matching
partitions among eligible readers, and the two groups with
coincident routes. Report all budgets, live scores, rare
outcomes and perfect predictions on all 16 rows. Count correct
selection separately from representability. Report practice
ties where at least one original route had zero conflicts.

1. Credit composition if both new messages implement the
   missing partition up to independent signs on all eligible
   readers with old answers intact. Require strictly fewer
   held errors and more complete functions for Cross than
   Select and Original on the missing partition, fewer errors
   on each layout overall and no losses on either originally
   representable group. Also compare against C88 Direct on
   identical subsets, retaining any negative results.
2. Test access by forcing the new candidate after training
   without changing its votes. Compare with actual delivery
   on missing tasks. Force the best of the two original
   candidates to measure the benefit of each new choice.
   Count improved and harmed subsets, changes and net errors.
   Credit selection only for fewer errors on the subsets
   choosing the new candidate than after removing it.
3. Flip each composed message separately at the final readout
   on held rows where it was chosen. Require some changed
   forecasts and increased aggregate error for each flip.
   Tied controls do not establish an advantage.

Report calls, message deliveries, trainable entries, reused
tables, stored connections and actual CPU separately. Match
Cross and Original's training work. Count only used paths at
ordinary deployment and charge diagnostics separately. All
subsets share a finite 24-function family per old reader.

CPU only, open probes, fixed budgets and no tuning. Stop on
unmatched practice, information or budget violations, changed
old state, failed independent reconstruction or a nonidentical
repeat of summary, evidence or viewer.
