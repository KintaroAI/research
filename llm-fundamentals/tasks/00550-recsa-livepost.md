# F562 · Can RareKeys accept a new passage every step?

[F550](../00550-recsa-fastpost/README.md) verifies an exact native
RareKeys index. Updating it in three large batches is cheap. But
each insert rebuilds one logarithmic weight for every possible
document frequency. With single inserts that alone grows quadratically.
Measure an alternative under the same work and posting budget.
Both panels are open. Keep the closed exam sealed.

## One change at a time

Use all four F550 banks. An insertion is a passage of 128 existing
subword IDs. A query is 96 IDs. Use F550 letter flags, clue generation,
posting cap, work accounting and the complete lexical ranking. Compare
three update methods.

* **Original** uses F550 unchanged. The Python wrapper computes
  all current weights and hands them to the native code.
* **Eager** computes that same full table in native code. Use the
  same insertion and query calls as the following method.
* **Query** updates frequencies and postings during insert. Before
  scoring a query, compute only the weights needed by its observed
  distinct clues, using the current bank size and frequencies.
  At most 191 weights per query. Never reuse a stale value.

Reuse the F550 C++ term, posting and query code. Count every
logarithm used for inverse frequencies. Include newly allocated
capacity in the index size, including weight scratch space. Neither
method keeps record-specific term sets or query results.

## A full stream and matched windows

For Query, start empty on each bank. Insert every record individually
in original order and ask one query after every 16 inserts, using
all 3,072 queries in the original order. Check the final postings
and frequencies against a cold F550 build, then match all 3,072
final ranked lists against the archived bank. Reconstruct the full
stream independently in Python before making any speed claim.
This tests an index, without any claim that the current query
source has already arrived.

For timing, isolate windows of 128 consecutive single inserts
ending at bank sizes 1,024, 4,096, 16,384 and 49,152. Start from the
same untimed prefix for each arm and ask one question immediately
after each insert. Use the first 512 questions per bank in order,
128 per window, identical over arms and rounds. Rotate over six
rounds after a warmup. Check every ranking, binary64 score, work
count and frequency refresh count. Keep all verification and
comparison outside timing. Catch any discrepancy before reporting
speed. Include the work of creating query outputs and returning
them to Python. Use one CPU thread.

Report separate insert, lookup and combined elapsed time, including
the matched native control. For each panel and size sum both banks
within a round and take the median paired ratio over rounds.
At **49,152 records on each panel**, require Query to use at most
10% of native Eager insert time, at most 120% of native Eager
query time and at most 50% of Original combined time. Require
no extra final posting and weight capacity over F550's cold index,
no weight refresh work on insert and at most 191 such evaluations
per query. Smaller sizes and tail latencies are descriptive.
A valid miss is negative. Broken comparison blocks speed claims.

## Checks

Exercise repeated events, stale values, changing bank size,
growing a posting through its cap, empty terms, tie order and table
growth. Compare complete ordered lists, work counts and scores
against F550 and its Python reference for at least 16 real changing
prefixes on each bank before admission. Check timing thresholds and
refreshed weight counts. Repeat in a fresh process and audit the
chronological rankings, counts, timing arithmetic and storage
independently on CPU.

Report allocations for both the initial and final index. Separate
amortized work from occasional allocations. These are CPU posting
times from available IDs. They exclude folded key encoding,
reranking and the reader. No changes to trained models and no
extrapolation beyond the tested bank sizes.
