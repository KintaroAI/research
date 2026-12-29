# F211 · Does adaptive placement improve a language reader?

**Negative for the proposed rule. Some calibrated gains.**
[Plan](../tasks/00199-menu-transfer.md) · [Reader](../dev/menu_transfer.py)
· [Audit](../dev/audit211.py) · [Tests](../dev/test_menu_transfer.py)
· Code `69bb0ee4` · `exp/00211`
· [Scores and costs](/home/user/data/research/llm-fundamentals/exp_00211/001_transfer/verified.json)

**Giving shorter intervals more detail in the first two layers
failed both starts.** Transferring the head-specific rules from
[F208](../00208-attention-menu/README.md) improved the average in
both starts. Only the second cleared the 0.005 bits/byte threshold.
Adding key scores gave no reliable advantage over width alone.

## Reader

Use both frozen F157 Dense readers on the 32 ordinary 8K report
passages from [F189](../00189-search-transfer/README.md). The first
query of every 32-byte tile selects four 32-byte leaves per head
and a partition of older memory. The exact part includes the causal
current and previous 128-byte blocks. Each query computes its own
attention weights. Approximate outputs now change later queries.
The same 262,144 next-byte targets appear in each comparison.

* Full uses ordinary Dense. Time8 adds eight equal-duration means
  per rejected interval. Uniform reproduces it through the new code.
* Early favors the shortest intervals in layers one and two.
  All applies the same rule in all four layers. They give 32 votes
  to each promoted interval, two to each demoted one and eight
  to the rest. Four demotions pay for one promotion.
* Static transfers F208's per-head choices based on interval
  width. Tuned can also use key scores available in the common
  routing step. Only the first query supplies them here. The
  corresponding Random arms shuffle assigned counts across
  intervals of the same tile, retaining the votes and selection cost.

## Measured outcomes

Entries give 1461 / 1462. Last quarter is bits per byte. Time is
one synchronized FP32 measurement on a 4090 for 32 passages with
one warmup. Setup measures compilation of the reusable schedules
separately. MiB is peak allocated memory including the trace buffers.

| Reader | Bits/byte | Byte error % | Last quarter | Seconds | Setup s | MiB |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0.75948 / 0.74983 | 16.84 / 16.62 | 0.75855 / 0.74485 | 0.396 / 0.367 | 0.000 / 0.000 | 166.7 / 166.7 |
| Time8 | 0.80899 / 0.80108 | 17.82 / 17.69 | 0.85036 / 0.84464 | 0.811 / 0.854 | 0.000 / 0.000 | 574.0 / 574.0 |
| Uniform | 0.80899 / 0.80108 | 17.82 / 17.69 | 0.85036 / 0.84464 | 0.852 / 0.839 | 0.003 / 0.003 | 608.8 / 608.8 |
| Early | 0.81112 / 0.80126 | 17.87 / 17.70 | 0.85333 / 0.84529 | 0.838 / 0.865 | 0.057 / 0.056 | 608.8 / 608.8 |
| All | 0.80912 / 0.79903 | 17.85 / 17.64 | 0.85149 / 0.83959 | 0.881 / 0.867 | 0.108 / 0.110 | 608.8 / 608.8 |
| Static | 0.80497 / 0.79442 | 17.77 / 17.55 | 0.84445 / 0.83159 | 0.834 / 0.841 | 0.089 / 0.108 | 608.8 / 608.8 |
| Tuned | 0.80456 / 0.79444 | 17.74 / 17.55 | 0.84305 / 0.83309 | 0.906 / 0.921 | 0.042 / 0.050 | 609.1 / 609.1 |
| RandomEarly | 0.81010 / 0.80208 | 17.85 / 17.71 | 0.85277 / 0.84675 | 0.852 / 0.843 | 0.214 / 0.210 | 610.1 / 610.1 |
| RandomAll | 0.81236 / 0.80467 | 17.90 / 17.77 | 0.85617 / 0.85098 | 0.837 / 0.857 | 0.285 / 0.294 | 610.1 / 610.1 |
| RandomStatic | 0.81033 / 0.80233 | 17.86 / 17.72 | 0.85240 / 0.84641 | 0.843 / 0.854 | 0.255 / 0.288 | 610.1 / 610.1 |
| RandomTuned | 0.81037 / 0.80264 | 17.87 / 17.74 | 0.85250 / 0.84669 | 0.902 / 0.900 | 0.191 / 0.205 | 610.1 / 610.1 |

Gains are comparator minus candidate in bits/byte. Intervals are
95% limits over 10,000 paired whole-passage bootstrap draws, shared
across arms. These measure passage variation within one open fixture.

| Candidate | Comparator | 1461, gain [interval] | 1462, gain [interval] |
|---|---|---:|---:|
| Early | Time8 | -0.00213 [-0.00303, -0.00129] | -0.00018 [-0.00065, +0.00036] |
| Early | RandomEarly | -0.00103 [-0.00190, -0.00023] | +0.00082 [+0.00028, +0.00136] |
| All | Time8 | -0.00013 [-0.00146, +0.00114] | +0.00205 [+0.00109, +0.00309] |
| All | RandomAll | +0.00323 [+0.00200, +0.00448] | +0.00563 [+0.00462, +0.00669] |
| Static | Time8 | +0.00402 [+0.00271, +0.00525] | +0.00666 [+0.00574, +0.00762] |
| Static | RandomStatic | +0.00536 [+0.00412, +0.00655] | +0.00792 [+0.00693, +0.00896] |
| Tuned | Time8 | +0.00444 [+0.00317, +0.00563] | +0.00664 [+0.00580, +0.00750] |
| Tuned | RandomTuned | +0.00581 [+0.00442, +0.00712] | +0.00819 [+0.00718, +0.00924] |
| Tuned | Static | +0.00042 [-0.00032, +0.00112] | -0.00002 [-0.00061, +0.00052] |

Early had to improve at least 0.005 versus both Time8 and RandomEarly
with positive lower bounds and stay within 0.05 of Full. It lost to
Time8 in both starts. Static and Tuned won against Time8 on 28/32
and 32/32 passages but both first-start gains fell short. Full was
still faster and more accurate. The higher-slot F189 Key reader
scored 0.78947 and 0.78382.

## Accounting

Per passage, a nonuniform schedule was eligible on 6,144 of 8,192
queries. The rest lacked 16 rejected intervals. All sparse arms
allocated 648 slots per query and head including padding. Across
four layers and four heads, that is 84,934,656 allocated and
60,325,888 legal pairs. Search used 169,088 actual candidate
scores with 266,240 allocated. Each rule still computes every
selected child score. The F208 trick for recovering one child
from its parent's score is unavailable to the other 31 queries.

The new paths build two-byte means as well as the original scales.
Their table occupies 33,552,384 bytes per layer. Prefix sums assign
group boundaries, and bounded integer buckets select priorities.
The ordinary paths have O(n log n) work at fixed width and beam.
The mean index uses O(n) storage and batched queries can consume
O(n log n) temporary space. The saved work records include plan
bytes, mean operations, histogram, packing, permutation and beam
accounting. Identical vote counts do not imply equal latency.

## Checks

Seven synthetic tests, admission, the shared suite, repeat scoring
and an independent audit passed. These checks include all first
prompt traces, FP64 raw-group comparisons, hashes, causal edits,
F189 Full and Time8, cost recounts and paired intervals. No model
was fitted here and the closed exam remained sealed. A larger
trial should first beat the width-only rule across new material.

Use F146, F157, F189 and F208. Check admission before continuing.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```
