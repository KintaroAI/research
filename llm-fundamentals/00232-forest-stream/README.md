# F232 · Can Recent stream with one merge per retired block?

**Passed for cached decoding** · [Plan](../tasks/00220-forest-stream.md)
· [Page updates](../dev/forest_cache.py) · [Driver](../dev/forest_stream.py)
· [CPU tests](../dev/test_forest_stream.py) · [Audit](../dev/audit232.py)
· Source `9ee987a3` · `exp/00232`
· [Measurements](/home/user/data/research/llm-fundamentals/exp_00232/001_stream/verified.json)

**Recent matched its parallel logits within 0.00017 and used
8.75 MiB of K/V instead of Dense's 64 MiB at 8,192 bytes.**
It needed at most one sibling merge per layer per retired block.
The measured throughput was 3.67× cached Dense on this RTX 3090.
Once a pair is merged, this version cannot retrieve its children.

## What happens when a token arrives?

Start with empty caches. Append one normalized key and one value per
head at each layer. Read the exact current block up to this position,
plus one prior block in layers 1–3 and four in layer 4.
Each block has 128 slots. When a block leaves that exact window,
keep its slot and count it as an old leaf. Combine two siblings
only when the fixed [F230](../00230-forest-frontier/README.md)
Recent rule calls for it. There is no lookup in older raw bytes.

For n old leaves the ordinary binary forest has made n − popcount(n)
merges. They occur in increasing order of right endpoint, smaller
spans first for ties. Reopening the newest splittable range undoes
the last such merge. Repeating this until bit_length(n) ranges
remain therefore keeps the first n − bit_length(n) merges.
That number increases by one on each retirement except when n is
a power of two. We can execute this shorter schedule directly.
Two counters identify the next merge's endpoint and level.

| Retired blocks | Live widths in time order | Update |
|---:|---|---|
| 7 | 4 + 2 + 1 | Merge the preceding two leaves |
| 8 | 4 + 2 + 1 + 1 | Just append |
| 9 | 4 + 2 + 2 + 1 | Merge the leaves ending at 8 |
| 10 | 4 + 4 + 1 + 1 | Merge the two pairs ending at 8 |
| 11 | 8 + 1 + 1 + 1 | Merge the two groups of four ending at 8 |

A parent stores 128 ordered means over neighboring pairs of child
entries. Its attention bias is log(width), one vote for each byte
represented by that mean. Store the parent in the first slot,
reuse the second for the new exact page and leave other pages alone.
Equal summaries retain distinct addresses. The live history grows
logarithmically in block count. Supporting arbitrary query-driven
reopening would require saving or rebuilding discarded children.
Keeping all 256 exact pages and the 221 delayed parents would
cost 119.25 MiB at this length. This is a storage calculation.
An archive would recover the keys and values computed by Recent.
Recreating Dense states throughout the network would require
recomputing layers whose inputs already differ.

## Does a cached byte reproduce the parallel result?

Use the frozen [F157](../00157-story-normalized-long/README.md)
TinyStories reader, seed 1461, FP32, one prompt at a time. All four
layers run on the actual earlier states of each arm. No training or
parallel initialization. Each reader consumes the same recorded bytes.
The parallel reference uses the same policy as the corresponding
cache. Equivalence here means incremental Recent agrees with parallel
Recent, even when both differ from Dense.

On open report passage 257, compare all 2,097,152 logits per arm.
The boundary column restricts the maximum absolute error to the first
byte of each block. Changes count disagreeing top bytes out of 8,192.

| Reader | Stream bits/byte | Parallel bits/byte | Max error | Boundary | Changes |
|---|---:|---:|---:|---:|---:|
| Dense | 0.760018564 | 0.760018680 | 0.0001698 | 0.0000992 | 0 |
| Recent | 0.782804624 | 0.782804522 | 0.0001602 | 0.0000968 | 0 |

Both passed the limits of 0.001 absolute logit error and 0.00001
bits/byte loss difference. The largest change from the parallel
reference under preflight on passage 256 was 0.0001373 for
Dense and 0.0002034 for Recent. Dropping the log count bias
raised the maximum discrepancy to 16.30. Editing the suffix
from position 6,505 left every earlier logit unchanged and altered
later logits. The smaller of the two maxima was 23.77.

## Memory and speed

Each layer stores 256 K and 256 V coordinates per position in FP32.
Dense holds 64 pages per layer. Recent holds 8, 8, 8 and 11 pages.
The first three layers each retired 62 blocks and made 56 merges.
The last retired 59 and made 53. Recent saved 86.33% of the
persistent K/V payload. The bias mask, private CUDA graph pool
and largest extra PyTorch allocation during timed decoding are
separate. These are component sizes, excluding shared weights,
input bytes, positions, graph executables and the CUDA runtime.

| Reader | K/V MiB | Mask KiB | Graphs | Pool MiB | Scratch KiB |
|---|---:|---:|---:|---:|---:|
| Dense | 64 | 128 | 64 | 2 | 0 |
| Recent | 8.75 | 17.5 | 14 | 2 | 256 |

One graph per occupied shape computes a single byte. Both methods
mask the unfilled tail of the current page. Slot counts sum one
head per layer over the stream. Multiply by four for all heads.
Dense used 4.54× as many active slots over the full passage. The
end-of-passage memory ratio is larger because the caches have
similar numbers of active slots at the beginning.
Device medians and 95th percentiles cover 384 blocks of 128 bytes
per reader. The wall column is the median of six complete streams.

| Reader | Active slots | Padded slots | Wall µs/byte | Block ms | Block p95 ms |
|---|---:|---:|---:|---:|---:|
| Dense | 134,234,112 | 136,314,880 | 3102.03 | 396.636 | 727.976 |
| Recent | 29,589,504 | 31,670,272 | 844.68 | 110.842 | 122.380 |

| Seconds | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 25.4024 | 25.4052 | 25.4152 | 25.4295 | 25.4373 | 25.4085 |
| Recent | 6.9252 | 6.9348 | 6.9189 | 6.9195 | 6.9196 | 6.9196 |

After warmup, alternate Dense first and Recent first three times.
Synchronize elapsed time around the full stream. Include host
scheduling, all page changes and all logits. Exclude capture, input
transfer, initial reset and scoring. The speed comparison passed the
1.25× target. These timings describe this PyTorch FP32 implementation
on one GPU. Different attention kernels, batching or precision
could change the ratio. Parallel prompt throughput is a separate
measurement.

## Checks, limits and reproduction

The checkpoint and corpus hashes matched. The page layout and
original contiguous means matched all 256 layer and block checks.
Four CPU tests covered 16,384 retirement counts, FP64 logits,
incorrect count biases and invalid arguments. An initial
test counted the current page as retired. Its corrected reference
keeps that page exact. A fresh process reloaded both saved logit
arrays, recomputed parallel predictions and checked the losses
independently using NumPy FP64. It also checked page and work counts
and timings. The closed exam stayed sealed.

One open passage and one start establish an implementation check.
They cannot establish generation quality, long-range recall,
stability after updating weights or performance beyond 8K. Use
F230 for the paired retrieval and ordinary text comparisons.

Use the F157 archive, the F146 cache with the verified report
stream, the topic Python environment and an RTX 3090. From this
directory choose an empty OUT and set CACHE to the cache path.
Verify admission after preflight before timing.

```sh
export OUT=$(mktemp -d)
make test preflight
```

```sh
make run verify
```
