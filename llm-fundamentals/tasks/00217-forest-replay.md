# F229 · Can a query reopen the right branches after a binary carry?

**29 December 2026** · [Memory proposal](../../LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader)
· [F178](../00178-attention-replay/README.md) · [F203](../00203-attention-idle/README.md)
· [F223](../00223-fold-front/README.md)

## Question

Would a model benefit from reopening the largest estimated attention
mass in a chronological tree? An improvement over roots alone could
come entirely from buying more detail. Require an advantage at equal
numbers of key dots and final value contributions before recommending
a query-dependent priority. Keep a separate comparison to moving bands.

## Stream and policies

Replay the saved F178 Dense queries, keys, values and native outputs on
CPU. Use both starts, row 0 for validation and row 32 for reporting,
all 16 heads and the last query of each 128-byte block. Keep the
current and one previous block exact, or four previous blocks in layer
four, as in F223. No future position is visible to the reader. Keep
separate occurrences even if their representations agree.

* Fold128 uses the F223 partition into 1, 2, 4 and successively more
  blocks of older history, clipping the oldest band. Give each band
  128 chronological means. Use prefix sums for this reference.
* Roots retains all previous blocks in a chronological binary forest.
  Append one leaf as each complete block leaves the exact window.
  Repeatedly merge adjacent equally sized roots, preserving the two
  children. Average adjacent pairs across 256 ordered child entries
  into 128 new entries. Each mean votes by count. Never update a
  stored vector. Use FP64 calculations for all policies.
* Mass selects the eligible node with greatest sum of count-weighted
  exponentiated query scores. Replace that node with its two children.
  Score only new keys and reuse old scores. Maintain a disjoint cover
  of the prefix. Stop at three openings or when only leaves remain.
* Recent opens the newest eligible node. Shift assigns the Mass winner
  to the next eligible address in chronological order with wraparound.
  With one choice Shift and Mass agree. All arms compute priorities
  and pay the same key and final value budgets for each query. Resolve
  ties by earlier position. Repeat at one and five openings as
  diagnostics. These are fixed caps across the entire forest.
* Exhaustively open every branch for the exact check. Also read the
  roots immediately before each carry, after appending its newest
  leaf, for a same-query comparison. These extra reads and the full
  reference are evaluator work only.

## Decision and controls

Primary score is pooled relative RMS output error against dense
attention on late packet ends 32–64, 528 head queries per report
start. Following F208's two-percent threshold, require Mass at three
openings to cut error by at least 2% versus each of Roots, Recent
and Shift on each start. Two passing starts mean success, one is
inconclusive and zero is negative. Separately report whether Mass
beats Fold128 in error and key dots together. Report layer errors,
95th percentile error, fraction of strongest old keys exposed
individually, and error immediately before and after carries of
at least three merges. Also report adjacent packet ends around those
boundaries. Keep validation separate. Only two reused passages are
available. This does not measure training, language quality, cached
decoding speed or drift of an adapting reader.

Count routed key dots, final value contributions, retained raw and
summary payload bytes and construction work. Record timing as a
single-thread CPU diagnostic with its scope. Keep the full oracle out
of policy costs. Stop on failed setup, nonfinite values, coverage or
accounting errors, changed frozen nodes or ten minutes per command.
Pin the F178 capture. Require native and exhaustive controls,
causality under suffix edits, a sign corruption, a synthetic hidden
key rescued by reopening, and an independent reconstruction from
raw ranges. Check all routes, answers and work against that
reconstruction before reporting.
