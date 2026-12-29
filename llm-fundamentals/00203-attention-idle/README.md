# F203 · Can we defer the cost of maintaining attention memory?

**Negative for refining outliers** · [Plan](../tasks/00191-attention-idle.md)
· [Streaming code](../dev/attention_idle.py)
· [Study](../dev/attention_idle_study.py)
· [Independent reconstruction](../dev/attention_idle_verify.py)
· Code `534d0849` · `exp/00203`
· [Results](/home/user/data/research/llm-fundamentals/exp_00203/001_idle/verified.json)

Delaying refinement moved a third of the modeled foreground work
into idle periods. With sufficient service the final answer matched
immediate maintenance exactly. **Ordinary chronological means gave
lower late error than either refined version on both report starts.**
A scheduler can postpone work, but this refinement failed its
usefulness check. The choice of which records to preserve matters.

## Matched causal history

Reuse [F178](../00178-attention-replay/README.md) Dense TinyStories
queries, keys and values. Each of 16 heads gets 64 successive packets of
128 observations. Read the current last query at each arrival. Keep
the newest two packets exact. Carry equally sized older ranges into
a binary forest. Each root contributes 16 entries weighted by count.
Initially these are chronological means. A background job reads a
pending packet, forms eight outlier and remaining-mean pairs, then
merges with earlier refinements as required. Child winners compete on
distance from the new mean. A root is ready only once all its records
are ready. This is a streaming hierarchy. [F189](../00189-search-transfer/README.md)
also searched for specific leaves, used different intervals and tested
the resulting language predictions. Its improvement there does not
guarantee an improvement in individual head outputs here.

| Schedule | Service | Peak pending | Oldest wait in packets | After final gap | Peak bytes per head |
|---|---|---:|---:|---:|---:|
| Immediate | Inline | 0 | 0 | 0 | 584,256 |
| Idle | Eight after each eight arrivals | 8 | 7 | 0 | 1,002,048 |
| Overload | Six after each eight arrivals | 20 | 19 | 14 | 1,763,904 |
| Never | Keep raw pending | 62 | 61 | 62 | 4,442,688 |
| Drop | Discard once indexed | 0 | 0 | 0 | 444,992 |
| Archive | Idle plus all raw history | 8 | 7 | 0 | 4,581,952 |

Wait starts on leaving the exact window. Payload includes raw FP32
data, FP64 summaries, overlapping live nodes and explicit workspace.
See the plan for excluded process and library costs. Up to 30
completed packets were hidden by unfinished parents. On the 33 late
reads, Idle exposed refinements on 26 and Overload on 18. On the
others the reader had exactly the Never answer. All jobs drained
to identical final answers for Immediate, Idle, Overload and Archive.

## Accuracy

Relative RMS error of the whole head output against dense attention.
Two starts on the same report passage. Late includes packets 32 to
64, with 528 answers per start. The subset has at least 1,024 positions
served provisionally by Idle, measured at the same 464 queries for all.

| Schedule | Late, 1461 / 1462 | Subset | All 64 | Worst late relative error |
|---|---:|---:|---:|---:|
| Immediate | .2141 / .2205 | .2152 / .2220 | .1758 / .1815 | 1.397 / 2.199 |
| Idle | .2103 / .2190 | .2111 / .2202 | .1844 / .2009 | 1.445 / 2.172 |
| Overload | .2081 / .2174 | .2089 / .2184 | .1831 / .2000 | 1.445 / 2.172 |
| Never | .2063 / .2162 | .2073 / .2173 | .1820 / .1993 | 1.451 / 2.169 |

Drop matched Never. Archive matched Idle on ordinary reads. On the
26 late positions where Idle actually showed refinements, its errors
were .2152 and .2234 against .2102 and .2199 for Never. On validation,
Idle scored .2212 and .2280, Immediate .2203 and .2221, Never .2169
and .2250. Both report starts missed the required .001 gain over Never.
Over all 64 reads Immediate was best. The late average obscures a
layer difference as well.

| Late report | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|
| Immediate | .266 / .230 | .139 / .144 | .214 / .220 | .245 / .258 |
| Idle | .281 / .236 | .136 / .148 | .208 / .219 | .240 / .253 |
| Overload | .286 / .237 | .135 / .149 | .205 / .217 | .238 / .251 |
| Never | .288 / .237 | .132 / .148 | .202 / .215 | .236 / .250 |

## Cost and the occasional exact read

Each head used 19,232 routine slots. At fixed width this construction
has O(log n) roots per read and linear total merging. Foreground
arithmetic fell from 9,446,491 to 6,258,411 modeled units, down
33.75%. Removing the provisional pass from the Immediate estimate
still gives 23.65%. Achieving identical final summaries cost the same
total arithmetic including the 3,188,080 units of deferred work.
Overload needed 704,592 of those units after the last gap. One head
wrote 4 MiB of raw data and read 8,323,072 raw bytes for routine
attention. Provisional indexing read another 4,063,232 and complete
refinement 6,348,800 under the stated accounting model.

| Policy | Median foreground µs | p95 µs | Gaps ms | Extra drain ms |
|---|---:|---:|---:|---:|
| Immediate | 280 / 275 | 517 / 520 | 0 | 0 |
| Idle | 167 / 164 | 210 / 206 | 8.68 / 8.58 | 0 |
| Overload | 165 / 164 | 210 / 208 | 6.90 / 6.86 | 1.76 / 1.75 |
| Never | 169 / 170 | 215 / 220 | 0 | 0 |
| Drop | 168 / 164 | 210 / 201 | 0 | 0 |
| Archive | 171 / 165 | 216 / 214 | 8.79 / 8.70 | 0 |

These are single-thread NumPy measurements with concurrent unrelated
jobs. Foreground includes a read and packet arrival. Gap and drain
totals are per head over the whole passage. Archive also spent
8,192 slots, 4 MiB raw traffic, 2,126,080 units and 1.40 / 1.37 ms
on one extra dense read. Error was below 1.1e−15 on all four captures.
The raw archive takes linear space. A full read per token would be
quadratic. One exact saved query cannot undo earlier model changes.

## Verification and limits

Nine tests, a synthetic rare-key case, a damaged value path,
suffix edits and all 4,096 native checks passed. Independent CPU
reconstruction from raw ranges agreed within 1.9e−15. The archive
contains per-event queues, decisions, times and costs. No fitting,
language performance or broad deployment claim. Use the F178 archive.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
make OUT="$work" run verify
```

Require [admission](../tasks/00191-attention-idle.json) before the
second stage. Next compare grouping by key similarity with grouping
in time and measure how much idle work is worthwhile.
