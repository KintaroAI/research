# F237 · Can a small active cache keep arbitrary older detail available?

**Passed for recovery** · [Plan](../tasks/00225-forest-archive.md)
· [Storage and reads](../dev/forest_store.py) · [Driver](../dev/forest_archive.py)
· [Tests](../dev/test_forest_archive.py) · [Audit](../dev/audit237.py)
· Source `facc61e6` · `exp/00237`
· [Measurements](/home/user/data/research/llm-fundamentals/exp_00237/001_archive/verified.json)

**All 256 original K/V pages came back bit for bit.** The
archive left every prediction unchanged. It kept 8.75 MiB of
active GPU K/V and added 110.50 MiB of pinned host K/V for one
8K passage. Median streaming time was 0.14% longer. Fetching
one known older page took 26.4 µs at the median. Fetching the whole
last layer and reading it once took 2.23 ms.

## What is stored?

Use [F232](../00232-forest-stream/README.md)'s streaming Recent
reader and the frozen [F157](../00157-story-normalized-long/README.md)
TinyStories model, seed 1461, FP32, batch one, RTX 3090.
Both arms use the same single-byte CUDA graphs. Active discards
each pair of merged children. Archive sends both to pinned host
memory before overwriting them. The copies precede the merge on
the same CUDA stream. Ordinary prediction still reads only the
active pages. Each page contains 128 rows of 256 key and 256
value coordinates, or 256 KiB.

After 8,192 bytes, 221 merges have occurred across four layers.
A page's address is the layer, start block and exclusive end block.
Two equal pages have independent addresses. The union of active and
archived pages contains each leaf and each constructed parent once.

| Layer | Original leaves | Parents created | Active GPU pages | Host leaves | Host parents |
|---|---:|---:|---:|---:|---:|
| Each of 1–3 | 64 | 56 | 8 | 60 | 52 |
| 4 | 64 | 53 | 11 | 56 | 50 |
| Total | 256 | 221 | 35 | 236 | 206 |

Total K/V storage is **119.25 MiB** versus 64 MiB for Dense.
The active count grows logarithmically. The complete archive
grows linearly. The active attention mask adds 17.5 KiB.
The timing benchmark reserves 16 MiB of GPU space for a full
last-layer retrieval and reuses it for smaller requests. A single
page request needs only 256 KiB of destination space. The
evaluator separately records 64 MiB of original K/V and checks
copies of all constructed pages. Payload counts exclude the
address dictionary, model, allocator overhead and CUDA graphs.

## How deep can a read go?

* Given an exact address, fetch the original 128 rows directly,
  or gather a byte range touching any number of leaves.
* To inspect a branch, start at its active root. Each split
  fetches both children, leaving the sibling available while the
  requested side is refined. Stop at any depth down to one original
  page. For example, block 7 is inside the first 32-block root of
  layer four. Five splits reach it. Fetching those 10 child pages
  transfers 2.50 MiB. A direct request for block 7 skips the path.
* To give a single query all 8,192 original positions, gather the
  56 older leaves of layer four and the eight exact leaves already
  on the GPU. The query then uses ordinary attention over this
  complete chronological history.

Every final-layer path was checked. Among the 56 paths that
needed host reads, 8 needed three splits, 16 needed four and
32 needed five. A path reads more data than a known leaf because
it exposes finer alternatives at each step.

## Write cost

Six synchronized warm streams per arm, alternating the first
arm in each pair. These seconds include all logits and cache
updates, host bookkeeping and writes. Exclude reservation,
capture, transfer of inputs, initial reset and optional reads.

| Seconds | 1 | 2 | 3 | 4 | 5 | 6 | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Active | 6.8544 | 6.8529 | 6.8584 | 6.8545 | 6.8982 | 6.8967 | 6.8564 |
| Archive | 6.8640 | 6.8618 | 6.8673 | 6.8616 | 6.9065 | 6.9098 | 6.8657 |

The ratio of median elapsed times was 1.00135×. Archive
passed the predeclared 1.01× limit. Active processed
1194.8 bytes/s and Archive processed 1193.2.
In an extra instrumented pass the 221 pairs of transfers
totaled 9.27 ms on the CUDA stream, with median and 95th
percentile 41.82 and 45.50 µs per 512 KiB pair.
The wall comparison and event total measure different work.
Small elapsed differences also include run-to-run variation.

## Optional read cost

Warm synchronized microseconds per request include address
resolution and transfer. Visit every archived leaf in shuffled
order with seed 237. Full reads include a fresh gather on every
request. The query comes from the final byte of the report
passage. None of these reads changes the streaming predictions.

| Request | Trials | Host to GPU per request | Median µs | 95th µs |
|---|---:|---:|---:|---:|
| Exact leaf, all layers | 236 | 256 KiB | 26.37 | 34.05 |
| Path to leaf, last layer | 56 | 1.50–2.50 MiB | 142.42 | 146.76 |
| Gather whole last layer | 64 | 14 MiB | 860.70 | 902.21 |
| Gather and attend once | 64 | 14 MiB | 2229.00 | 2264.71 |

For scale, a normal Archive byte took 838.1 µs across all four
layers. One separate full read of the last layer took the time
of 2.66 such bytes. This is a latency comparison. A reader that
replaces its usual final attention would have different costs.

## Recovery checks

Use F232's open report passages 256 and 257 for preflight and
comparison. In an untimed pass, hooks record every original key
and value directly after projection and normalization. They also
record the final query. The archive gets all its K/V from its
own live stream. All 2,097,152 stream logits matched Active bit
for bit in both the recording and archive passes on each passage.
Active reproduced the earlier F232 saved array exactly on passage 257.

| Maximum absolute discrepancy | Preflight | Comparison | Limit |
|---|---:|---:|---:|
| Active vs parallel Recent | 0.000203 | 0.00016 | 0.001 |
| Original K/V of all 256 leaves | 0 | 0 | 0 |
| 221 parents vs direct FP64 means | 4.17e-07 | 4.17e-07 | 0.00001 |
| Full read vs explicit FP64 attention | 8.45e-07 | 4.04e-07 | 0.0001 |

All 256 paths per passage covered the right intervals and passed
unaligned range checks. Swapping two archived leaves produced a
visible error in every layer. The smallest maximum discrepancy
was 3.896.
Six CPU tests covered partial openings, equal content, stale and
wrong addresses, live model outputs and timing accounting.
A fresh process repeated the main recovery checks and verified
the saved digests, counts and timing reductions.

**The recovered vectors are exactly those computed by Recent.**
Compressed decisions earlier in the sequence can already have
changed later hidden states relative to Dense. Reopening all
leaves here recovers the exact final attention on Recent's history.
This experiment supplied explicit addresses and measured reads
after the passage. It did not test learned selection, use of those
reads during generation, changes to model weights or histories
beyond 8K. There was no training. The closed exam stayed sealed.

## Reproduction

Use the topic Python environment, F157 and F232 archives, the
F146 cache and an RTX 3090. Run from this directory with CACHE
set to the directory containing the verified report stream.
Check admission after preflight.

```sh
export OUT=$(mktemp -d)
make test preflight
```

```sh
make run verify
```
