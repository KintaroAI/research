# 00079 · Which equally accurate grouping transfers?

**28 December 2026** · [C88](../00088-transfer-pairs/README.md) · [C86](../00086-shared-pairs/README.md) · [C78](../00078-first-disagreement/README.md)

C86 achieved exact parity under multiple groupings. On 8602
two solutions even used the same minimum number of sender calls.
Test whether a new task exposes a difference and whether it
pays to retain both solutions. C78 chose between already trained
readers after distinguishing feedback. Here the new reader
tables start empty and sometimes **neither** route suffices.

## Frozen starts and new tasks

Pin C86's Demand, Shuffled and Direct tables and addresses for
all 48 readers. Each new task has the same four discovered raw
positions as its old reader. Sort the positions and enumerate
all 16 binary patterns. For the evaluator, divide the four
positions into two pairs in each of three possible ways. Take
the XOR within each pair and apply each of the eight nonlinear
two-input Boolean tables using both inputs. These have one rare
entry, either a one or a zero. All signs and pair orderings are
covered. The 1,152 tasks balance the three partitions equally
per reader. They repeat a finite family across starts and are
not independent statistical samples.

Score separately when the generating partition matches Demand
alone, Shuffled alone, both or neither. Split neither by
whether the inherited routes agree. Classify using the actual
frozen pair addresses after scoring. No task class, partition
or new rule is supplied to any learner. Supply the old reader
identity, raw support and an explicit start for a fresh readout.
Retain the ability to query the old task separately.

## Equal data access

For each task start fresh on every unordered subset of **4, 8
or 12** distinct patterns, with 1,820, 12,870 and 1,820 subsets
respectively. Show the rows in increasing binary order. The
final tables depend only on counts. Live results are specific
to this order. Predictions precede the feedback. Each method
gets one correctness bit for its submitted binary forecast.
Use its own guess to recover the answer. Never report a held
answer, route score or second learner's prediction to a learner.

- **Demand** and **Shuffled** each train a fresh four-entry
  readout indexed by their two frozen C86 messages. Use the
  actual learned signs and input addresses.
- **Select** trains both such readouts from its single report.
  Score each by the sum over its entries of the smaller count
  of zeros and ones. Use the one with fewer conflicts, giving
  Demand priority on ties. Choose before each prediction and
  once at the end. No changes during the test.
- **Direct** trains a 16-entry readout on the raw quartet.
- **Parity** trains a two-entry readout on the frozen C86
  Demand reader's final output alone.

All use the same vote rule, preferring the majority at an entry,
then the majority across observations for a tied or unseen entry,
then zero. No method gets a prior on the number or type of rare
outputs. Direct can memorize every shown row. Its fallback makes
it a strong control on imbalanced targets.

## Decision

Primary outcome is the fraction of **unseen** rows wrong after
eight reports, weighting each task and subset equally. Repeat
descriptively at four and twelve. Report live errors, mistakes on
the rare and common outcomes separately, subsets with all 16
outputs right, conflict scores, choices and ties. Verify every
old table and output on all 16 patterns before and after.
Retention under explicit access and freezing is a control.

1. Credit task-specific transfer for each exclusive match only
   if that fixed route has strictly lower held error than the
   other fixed route, Direct and Parity within its own group.
   Credit a general advantage of one fixed route only if it
   wins overall and loses in no group. Equality leaves it open.
2. Credit the benefit of choosing between frozen routes on the
   balanced family only if Select beats **both** fixed routes,
   with no layout losing to either. Separately require lower
   error than Direct and Parity for a gain over those simpler
   controls. Report groups harmed, even when the average wins.
3. Hold both learned readouts fixed and force the opposite
   final decision at the same learning cost. Separate ties,
   strict choices with one representable route and strict
   choices with neither. Count episodes improved and worsened,
   predictions changed and net errors saved. Credit observed
   conflicts for useful selection only where strict choices
   beat their reversals. Ties are inconclusive. Check that
   forcing either branch recovers its standalone forecasts.

Count reports, readout updates, inherited lookups, new storage
and CPU, separating the logical per-episode work from batched
execution, cached outputs and diagnostic comparisons. Use only
CPU and open probes. Save per-task statistics, example traces
and digests covering each subset's live and final forecasts and
choices. Stop for changed starts, leakage, incorrect budgets,
failed independent reconstruction or a nonidentical repeat of
summary, evidence or viewer. No tuning.
