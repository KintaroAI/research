# F649 · Spend unused graph reads on promising unexpanded neighbors

[F640](../00640-e5-placement/README.md) retained 545, 514, 519 and
517 of 580 original exact hits across four orders at 131,072 passages.
[F642](../00642-e5-edge/README.md) found that merely preserving alternate
edges did little for consistent retrieval. Test whether the search
itself stops early because already-expanded entries still hold places
in the 32-entry list. No new edges, fits, embeddings or queries. Reuse
all eight terminal snapshots. One CPU comparison, 40 minutes.

## Intervention

**Baseline** is the unchanged [F639 search](../00639-e5-cap/README.md)
on each graph. Track two additional sorted lists during the identical
trace. Keep the best four base results separately. In a 32-place queue
keep the best unexpanded candidates, removing each as soon as it is
expanded. The original search takes the closest eligible candidate.
It must be the front of the pending list at every shared expansion.
Require equality of every call, expansion decision, distance, queue
counters for the original list and top four at the baseline cutoff.

After the baseline stops, if scores remain and the pending list is
nonempty, **Pending** takes its nearest candidate. **Shift** takes the
middle rank, floor(length / 2), starting at zero. Both repeat under
the same 1,010-score cap including all upper calls. The same physical
graph and query are used for every policy. No offline target labels
or future per-query cutoffs are available to either search. Keep full
traces. Also compare the top four at the smaller of the two read counts
on each request. That matched comparison is an offline control.

Count every score, frontier operation, examined edge, scratch allocation
and trace byte separately. Report logical queue work even for bookkeeping
that a production implementation could omit. Count original insertions
from the archived logs. This is one fixed-size endpoint. Do not extrapolate
total cost over an unseen stream, exclude graph construction from the
work ledger or claim a timing speedup from scores. Constant queues,
bounded degree and a logarithmic read cap retain the original work
bound at fixed vector dimension. Extra saved traces are for diagnosis.

## Admission and audit

* Pin original F624 workload, F631 archive, F639, F640 and F642.
  Replay all eight original snapshot query sets before any intervention.
  Require the 580 exact old successes, every published retrieval total
  and the common intersections of 458 and 460. Validate the address
  mapping even for the shuffled and rotated orders.
* Recheck F639 native kernel counters and synthetic controls. Verify
  Pending prefix equality, Shift displacement, ties, chain edges and
  limits on synthetic graphs. On the 192 early real cues require each
  search to retain at least 80% and at most 5% under displaced targets.
  Both new policies must match the original pre-extension trace.
* Save selections before scoring. Check every distance against the
  original vectors, replay the selected base edges and queues, match
  prefix and suffix lengths, recompute both top four and the matched
  control, verify identical input snapshots, recount with stable IDs.
  Verify an unchanged-order lookup and a deliberately wrong address
  mapping as in F640. Stop on any failed check.

## Primary decision and interpretation

The four F639/F640 orders are primary. Each of 934 queries has a
four-address result. Require retention of at least 522/580 exact old
successes in **each order**, at most 1,010 scores per request and
positive lower paired 95% bounds on common retained hits against the
baseline and Shift at matched scores. Compare the actual Pending results
to the baseline and the matched Pending to matched Shift. Use the 638
old requests clustered by source article, ratio relative to the 580
exact successes, resampling articles in 20,000 common draws with seed
649. Score the same decision separately on F642. This checks another
graph construction on the same data, not independent replication.

Report gained and lost identities, ordinary old and newer retrieval,
and full two-, three- and four-source results. A gain over the original
without a gain over Shift supports continuing, without identifying the
right continuation policy. After the reads are frozen, identify where
each eligible old miss occurs. Distinguish unseen semantic predecessors,
seen but rejected or dropped, queued or partly expanded at the cap, and
scored targets that missed the top four. Count chronological edge
recoveries separately. Keep the closed exam sealed.
