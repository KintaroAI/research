# 00100 · Can a new reader find two useful frozen detectors?

**28 December 2026** · [C109](../00109-recombine-detectors/README.md) · [C107](../00107-context-bits/README.md) · [C88](../00088-transfer-pairs/README.md)

C107 learned most lower detectors up to sign, but direct
prediction won on the original tasks. Test the proposed
benefit on new tasks. Can a reader find the right messages
among eight and generalize from fewer correctness reports?

## Transfer tasks

Pin C107 Last. Freeze every lower and upper table, including
wrong ones. Use separate groups of 48 layouts each, the
C105 walks and the two new C107 blocks combined. Test every
unordered pair of senders that share no raw input and were
never paired by an old reader. Use each of eight nonlinear
two-input gates (one exceptional combination, either sign)
on the **true** lower outputs in increasing original sender
order. This gives 12 pairs and 96 transfers per layout.
Check that no new raw quartet was used by an old reader.

Start each transfer empty with an announced task boundary.
Use independent practice order per layout and target pair,
shared across gates and controls, uniform without replacement
over all 256 assignments to the eight ring inputs. Complete
each with random nuisance bits to avoid the old layout's
practice, test and donor vectors. Show the first 64 rows
once. After each guess return one correctness bit. No hidden
labels, lower feedback, reports from other tasks, old examples
or held answers enter learning. Raw support combinations can
recur across old and new data.

## What the reader can use

Keep task identity and target pair hidden from Search.
Randomly permute the eight sender addresses on each stream,
keeping the order fixed during that task. No pair labels,
raw inputs, adjacency, old readout or wire relevance enter
this reader. All 28 pairs compete, including old and
overlapping ones. Searchers know the upper gate family.
Use each full hypothesis's cumulative mistakes and predict
with a single minimum before every report, including the
first. Use a fixed random ordering to break ties. Also
report the reverse order as a frozen sensitivity check from
the same counts. Correctness and prediction recover the
answer, so a different tie choice gives the same updates.

- **Search** uses all 28 pairs of frozen messages times
  eight upper gates. **Shuffled** uses identical search,
  tie order and access with lower tables randomly reassigned
  to the same raw pairs by a derangement per layout, keeping
  accidental matches. **Told** receives only the correct
  pair of frozen messages and tries the eight gates in the
  relative order of Search on that pair.
- **Scratch** receives the eight raw pair inputs in the same
  permuted order and no detector tables. Search the same
  28 pairs with all four choices of exceptional raw pattern
  per detector and all eight gates. Detector signs are
  absorbed by the gate. This has 3,584 hypotheses.
- **Quartet** gets the correct four raw inputs, randomly
  ordered, and tries all three partitions, all four choices
  per detector and all eight gates. Retain duplicate functions
  in these two searches. **Direct** gets the same privileged
  quartet. Remember the answer at each observed pattern, using
  the majority of all past reports on a miss and zero on a
  tie, as in C88.

Use independent deterministic random streams for nuisance
bits, wire order, quartet order and candidate priorities,
shared across the eight gate trials for a given pair. All
methods get identical examples and feedback budgets. Report
candidate checks, online errors, frozen and training work,
storage and the prior cost of learning the frozen network.

## Decisions before execution

- Freeze at 8, 16, 32 and 64 reports. Score errors on
  all remaining eight-bit rows. Also score the stricter
  subset whose four target raw values never occurred in
  practice and give its denominator. Count exact functions
  on all 256 assignments, including seen rows. Credit any
  exact solution. Separately record which methods recover
  the intended pair or partition, how often a function can
  be represented, ties, conflicts and live errors. Separate
  the effects of rare gates and wrong frozen inputs.
- At **32** require strictly fewer frozen errors on remaining
  rows and more exact functions in each group for a gain
  over each comparator. Credit transfer beyond equal-cost
  reassignment only against Shuffled, faster learning than
  direct lookup only against Direct, and an advantage over
  searching from raw inputs only against Scratch. Assess
  Quartet and Told separately. Report paired layout outcomes
  and whether dropping any one layout changes the verdict.
  Check reversal of tie order, stricter unseen patterns and
  live errors separately. Ties leave the respective test
  inconclusive. Use the other checkpoints descriptively.
- Before and after, check every old lower and upper function
  and frozen table against C107. At 32 and 64 flip each of
  the eight messages separately on every assignment for the
  message methods, comparing with the expected intervention
  on the corresponding true sender. Count missing, excess
  and off-target effects. Check old and new scene overlap.
  Do not change any learner in response.

CPU only, at most four workers. Stop for leakage, failed
source or retention checks, invalid timing, unmatched
budgets, failed separate reconstruction or different scores,
histories or viewer on repeat. No tuned reruns. Keep nulls.
