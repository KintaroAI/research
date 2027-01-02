# F649 query contract

Build with `python -m e5_memory.pending_build OUT ARCHIVE`. It creates OUT/cap.so and OUT/cap_build.json. The library retains F639's cap_run and adds cap_pending. The instrumented synthetic probes run as part of the build. To replay a graph use F639 cap_index.Index(out,N,path=snapshot) unchanged, from the same build folder. No calls to add are required.

In `e5_memory.pending`, `query(tree,q,shift=False,limit=None)` returns `(answer,trace,events,extra)`. Answer is `(ids,distances,work)` as in cap_index. Trace is the immutable tree.trace tuple of (level,−1,arrival ID,distance) calls. Events is an np.int32[reads,8] array indexed by the same call order. EVENT_FIELDS gives names in this order.

* parent is the arrival ID whose edge first discovered this base vertex. Entry and upper rows have −1.
* original_admit, pending_admit are 1 if admitted at offer time, else 0. Original is −1 after the original would stop. The two queues are updated on every new base call until that switch. No entry is offered twice at base.
* step is the zero-based base expansion number. before is the total number of similarity calls already consumed immediately before this expansion, including upper calls.
* attempts counts inspected neighbors, including previously seen ones and a blocked final novel neighbor. Chain left, chain right, then stored semantic edges.
* size and rank describe the pending queue immediately before this pop. Rank is zero while the original is active and for Pending. Shift uses floor(size/2) after the switch, at every subsequent pop.

The last five fields are −1 for unexpanded rows. All fields are −1 for upper rows. Step, not call index, defines expansion order.

EXTRA_FIELDS gives extra integer fields in this order. prefix_reads includes upper levels. prefix_expansions and base_expansions count only base pops. old_checks, old_writes, pending_checks, pending_writes, result_checks, result_writes count logical queue comparisons/expanded-flag inspections and item or flag assignments. Pending pop selects an index directly and shifts subsequent elements left. The work queue_checks and queue_writes fields charge the sum across all three queues. Other work fields retain their F639 semantics. Prefix stops on the first old take returning none, or at the original score cap including the blocked expansion. If the cap was reached there is no suffix.

Helpers in pending.py
* `top4(trace,reads=None)` returns (ids,distances) of distinct base IDs using the specified total score prefix, counting upper calls too.
* `prefix(result)` returns the exact original trace tuple for one query result.
* `check_prefix(result, original, original_trace)` requires exact call prefix and top-four equality to F639 tree.query(q,trace=True). Capture original_trace=tree.trace before another query.
* `matched(pending,shift)` accepts both four-tuples and returns a dict with integer reads and additional (common reads minus prefix_reads), plus Pending and Shift ID lists, both at the smaller total read count. Final untruncated outcomes are in each answer. The paired truncation is an offline diagnostic.
