# F652 · Reserve chronological links for a stalled semantic search

Every recovered old target in [F649](../00649-e5-pending/README.md)
arrived on a semantic link. Earlier chronological links might still
have led there. Test the value of spending scores on chronological
links in a graph whose construction reserved two neighbors for them.
Only query traversal changes. No index rebuild, changed prompts,
new embeddings, fitting or closed exam. One CPU comparison, 35 minutes.

## Three policies on each frozen graph

Use the same upper levels, base entry and maximum 1,010 similarity
calls per query as F649 Pending. Keep a sorted list of 32 waiting
passages. Expand the closest and track the top four separately.

* **Pending** reproduces F649. Try the preceding and following
  arrival IDs first, then the stored semantic neighbors.
* **Last** tries the stored neighbors first, then the same two IDs
  in the same order. This control changes neither the selected
  passages nor the set of scores through complete expansions. No new
  passage is expanded in the middle of scanning a list. Only a final
  interrupted list can change the available candidates. Verify this.
* **Deferred** tries the semantic neighbors first, then enqueues
  both valid adjacent IDs without checking or marking them. Only
  when the ranked waiting list empties may search draw from this
  second queue in arrival order of offers. Skip already scored IDs.
  Score the first unseen one, insert it and immediately resume
  nearest-first search. Stop at the same limit or on exhaustion.
  Save the best answers before the first such rescue as **Semantic**.
  This gives the outcome without a rescue on each walk.

Record actual scores and the same top four at the shortest of the
three walks per request, matching on total calls including upper
levels. This is an offline control. Short answers count as returned.
Count edges, chronological and semantic discoveries, FIFO operations,
scores, work at insertion, interpreter-independent buffer sizes and
queue work. Preserve the original scoring budget. Extra FIFO capacity
is two uint32 entries per possible base expansion plus two cursors.
Work and space for this queue are linear in the logarithmic score
limit. No latency conclusion. Test early and dispersed targets even
if their differences disagree with the proposed mechanism.

## Admission

Pin the F649 archive and the original graph and workload sources.
Require F649's full replay on all eight endpoint snapshots including
every score, queue event, result, work count except time and the
four-order intersections of 482 and 488. Verify the 580 old exact
successes, arrival-to-canonical mapping and a wrong-ID control.
Check all three walks on the same 192 early cues (≥80% correct and
≤5% under displacement). Require instrumented score counts, chain-only
rescue, bridge, tie, duplicate and cutoff fixtures. Verify selection,
queue and distance traces independently before scoring. Use expected
answers for offline diagnosis only. Stop on any mismatch.

## Decision

For the [F640](../00640-e5-placement/README.md) Cheap graph Deferred
must keep at least 522 of the same 580 old exact hits in every order,
and at least the 558 original hits by count. Require positive lower
paired 95% bounds on the change in common hits across all four orders
over both Pending and Last. Require these criteria also at matched
scores. Resample 43 original articles in 20,000 paired draws with
seed 652, using all 638 old requests and the 580-hit mask. Evaluate
[F642](../00642-e5-edge/README.md) Path separately as sensitivity on
the same workload. Report individual gains and losses, ordinary
retention, newer requests, complete multi-source coverage, earlier
chronological links on successful discovery paths, and missed
targets. A null result on rescue when it never activates cannot
establish what rescue would do on disconnected input.
