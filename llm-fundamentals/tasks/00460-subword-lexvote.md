# F472 · Can literal overlap rescue the second reader choice?

The flat beam in [F467](../00467-subword-depthbudget/README.md)
reached 487 and 359 true passages that did not fit in the
two finalists. Among these, 274 and 199 would make the
top 16 even in a full scan. Keep the same tree and ask if
a second kind of evidence can bring useful records back
into contention without adding reader checks.

## Scope and controls

Use both **reused open panels** in F467. F460 contains
story endings and F455 uses different stories. A
consistent direction is support across known cases.
Neither is a fresh confirmation. Keep all frozen weights,
the existing query and folded keys, the Even beam, the
same two banks and both stops at 56 and 64 chunks. Keep
paired histories with an arrived source and the opposite
bank without it. Do not train or open the closed exam.

Take the best 16 records by the same folded score among
the 192 Even reaches. Reuse the scores already computed.
Keep the first for all arms. The question is which of
the remaining 15 to send as the other finalist.

Extract [F360](../00360-subword-longrecall/README.md)
events from the observed 96 subwords and each candidate's
stored 128. Count distinct single IDs containing an ASCII
letter and distinct ordered adjacent pairs in which at
least one ID contains a letter. No cross-record events.
An event's weight is log₂((N+1)/(df+1)), where N counts
arrived records in this bank and df counts those with
that event. Sum these weights over distinct events
shared by record and query. Each event contributes once.

A literal rank is one plus the number of the 15 records
with strictly greater literal score. This leaves ties
equal. For combined choices minimize the sum of this
rank and the record's rank within those 15 by folded
key. Break remaining ties by the folded order, which
uses append order on equal key scores.

* **Even** keeps the original second candidate. Compute
  literal features alongside it in the matched test and
  also report its actual cost without them.
* **Blend** combines ranks using all weighted events.
* **Shift** runs Blend with the literal scores assigned
  to the wrong candidates by a nonzero circular shift.
  At position j use the score at (j + s) mod 15, with
  s = 1 + (sum of observed subword IDs mod 14). This
  changes the assignment and preserves the score values.
* **Literal** takes the best literal rank directly.
* **Singles** combines ranks using weighted single events.
* **Pairs** combines ranks using weighted adjacent pairs.
* **Count** combines ranks using the unweighted number
  of shared events.

All arms compute the same features on the same 15
records. Log raw overlaps, scores and selections.
Lock all finalists before using source labels or future
answers. Price exactly two with F258, pick the winner
and use the same acceptance and soft mixture as F467.
The true source is 96 unseen subwords before the
observations. Predict the next 32 subwords with previous
true answers. No hidden signal for search or scoring.

## Decisions

At 64 chunks test Blend against Even as the primary
comparison. Require a positive change in deployed
savings over Recent on both panels and a positive
paired lower bound on F460. Also require Blend to beat
Shift on the same terms. This tests whether a benefit
depends on attaching literal scores to the right record.
Keep finalist coverage within two percentage points
of Even and within five at the lower bound. Missing
savings over Recent and Even must both exceed −.001
including lower bounds. Apply these coverage and
missing guards in both panels. A failed point is
negative and an isolated interval failure inconclusive.

Report the other arms against Even, the incomplete
prefix, changes in the newest four chunks and at full
size the savings as a fraction of the original Static
reference. These are descriptive comparisons. Report
correct first choices, second choices gained and lost,
actual winner changes, access to the true source in
the shortlist and the source rank before reranking.
Always pair both supports and all policies within a
story. Use 5,000 whole-story bootstrap draws at each
stop, with 2.5th and 97.5th percentile limits. Use seed
4720 plus chunk count on F460 and 4820 plus count on
F455. Do not pool panels or snapshots.

## Work and safeguards

Preserve the same scored dots and 1,302 logical reader
positions per query as F467. Include all padded copies
in cost. Report literal work separately even when
shared across arms. Maintain document counts over each
arriving prefix. Count records and event updates, keys,
retained bytes and principal scratch space. Include
counter implementation overhead, data touched from
candidate records, candidate comparisons and CPU timing
for counting, lookup and selection. Distinguish the
original key-only baseline from the matched no-op and
the offline diagnostics. State assumptions about the
event dictionary and scaling. No GPU timing claim.

Verify F467 and upstream artifacts, original Even visits,
prices, forecasts, support and per-story savings on all
eight combinations of bank, panel and stop. Use the
known-source F460 pilot and future damage check. Verify
the original earlier-prefix counts remain independent
of later records. Check event weights, ASCII filtering,
direction of ordered pairs, repetition, tie handling,
shift, eligibility and hidden-answer isolation. Confirm
the known numbers 274 and 199 remain in the actual top
16 where F467's exact ranks imply that. Carry synthetic
cases through the final pair statistics and independent
verdict before admission. Require full batches, reversed
replay and separate CPU reconstruction of rankings,
events, decisions, costs and intervals. Stop on failure.
