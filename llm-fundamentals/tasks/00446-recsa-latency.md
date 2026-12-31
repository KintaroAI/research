# F458 · How long does it take to append the next token?

[F429](../00429-recsa-scale/README.md) timed prefill. Generation uses
cached history and has a different memory access pattern. Require both
incremental readers to pass [F456](../00456-recsa-append/README.md)
before making any speed claim. Use the same F420 checkpoints, device,
precision, cache implementation, one stream, no auxiliary search and
no further training.

## Two scopes

* **Eager** includes Python dispatch for 64 successive updates and one
  synchronization at the end. Each step reads a predetermined token,
  updates the cache, executes four layers and scores all 10k next IDs.
* **Graph** replays the same sequence captured once in a CUDA graph.
  It estimates what the kernels can do with reduced dispatch overhead.
  It can specialize to positions, sequence lengths and closure schedules.
  Exclude capture and warmup. Report capture wall time separately.

Both start after prefill, use batch one and count all carries including
the last step. Both omit sampling, CPU transfer, a network server and
model loading. Time actual end-to-end synchronized wall clock per
token and report device event time as a check. Use the last 64 tokens
of the same first open F257 report prefix for both readers at lengths
1,024, 8,192, 32,768, 65,536, 131,072 and 262,144. This concentrates
high carries at the end. Cache metadata restoration between measurements
is untimed. Reuse already allocated space beyond the live prefix. Each
append must write before reading. Report bytes allocated to K and V.
Test logits in both scopes after poisoning unused storage. Check the
graph actually writes new cache contents and depends on its inputs.
Verify timing, storage and decisions separately on CPU.

## Decision

Two sweeps in opposite length order on an otherwise free RTX 3090.
Warm both implementations at every length. Within each sweep alternate
orders for eight matched blocks per implementation and scope at each
length. Require no other GPU compute processes in snapshots around each
measurement series. Recheck logits and cache after each series. Stop
for failed controls or verification, timeout or nonfinite values.

Call a sustained crossover for a scope at the first length where speedup
of median dense wall time over tree reaches 1.10 in both sweeps and
every larger tested length. Call the primary Graph comparison successful
only if that holds at both 131,072 and 262,144. Negative if either of the
two lengths misses in both sweeps. Otherwise inconclusive. Score Eager
separately with the same rules. Report timings even when those disagree.
Do not infer any language quality advantage or from-scratch learning speed.
Replay checks use stored timing samples. Repeat forward computation and
cache contents independently without expecting identical runtimes.
