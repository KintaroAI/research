# F229 · Which branches should a query reopen?

**Negative for mass priority** · [Plan](../tasks/00217-forest-replay.md)
· [Streaming tree](../dev/forest_replay.py) · [Tests](../dev/test_forest_replay.py)
· [Independent reconstruction](../dev/audit229.py) · Source `84ac0bc2` · `exp/00229`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00229/001_forest/verified.json)

**Opening the three highest-mass branches reduced late error by
12.08% and 14.50% relative to leaving the forest closed. Opening
the newest eligible branches did better on both starts.** The
largest merges increased error by 20.85% and 29.72% on identical
queries. Preserving the children makes that loss reversible.

## Same histories, different detail

Replay the [F178](../00178-attention-replay/README.md) Dense
TinyStories queries, keys and values on CPU. Use validation row 0
and report row 32 on starts 1461 and 1462. Read the last query
of every 128-byte packet, keeping this packet and the previous
one exact in layers one to three. The fourth layer keeps four
previous packets plus the current one. Only completed packets
are exposed to the reader. All arithmetic is FP64 after capture.

* **Fold128** averages older histories in bands of 1, 2, 4 and
  successively more packets by age. Clip the oldest band. Give
  every band 128 ordered means via prefix sums, matching the
  [F223](../00223-fold-front/README.md) partition at packet ends.
* **Roots** uses [F203](../00203-attention-idle/README.md)'s
  binary carry with 128 ordered entries per node. When a leaf
  leaves the exact window, append it to the forest. Repeatedly
  combine the last two equally sized roots into a new parent.
  Average adjacent pairs of the 256 child entries. Retain both
  children and never change completed vectors. Eight older
  packets give a single root, seven give three roots spanning
  four, two and one packet respectively.
* For each mean of c positions use one score
  `dot(query, mean key) / 8 + log(c)` and its mean value.
  **Mass** opens the eligible node with the largest total
  exponential weight across its 128 entries. **Recent** opens
  the newest eligible node. **Shift** moves Mass's choice one
  eligible position later with wraparound on its own current
  partition. Ties prefer earlier addresses. A single choice
  is forced for all rules.
* Replace the chosen parent with its children. Score only new
  keys, and normalize over the final disjoint cover. Every read
  attempts one, three or five openings. All late reads used the
  full allowance. The controls compute the same priorities and
  use exactly the same key and value counts on each query.

## Report results

Starts 1461 / 1462. Late covers packet ends 32–64 over 16 heads,
528 queries per start. All covers 1,024. Error is the norm of
concatenated output residuals divided by the norm of the dense
outputs for the same rows. P95 is the 95th percentile of the
individual relative errors. Peak counts how often the strongest
key outside the exact window was represented individually in
the final cover, including already exposed leaves.

| Reader | Late error | All error | P95 late | Peak /528 |
|---|---|---|---|---|
| Fold128 | 0.126845 / 0.133149 | 0.096034 / 0.106190 | 0.5171 / 0.9566 | 137 / 145 |
| Roots | 0.142913 / 0.151939 | 0.109162 / 0.122650 | 0.5932 / 1.1108 | 60 / 66 |
| Mass1 | 0.135743 / 0.142869 | 0.102884 / 0.113335 | 0.5771 / 1.0691 | 81 / 83 |
| Recent1 | 0.135738 / 0.143147 | 0.102681 / 0.113193 | 0.5333 / 0.9702 | 119 / 128 |
| Shift1 | 0.137404 / 0.146662 | 0.103962 / 0.117927 | 0.5587 / 1.0268 | 73 / 79 |
| Mass3 | 0.125652 / 0.129905 | 0.093523 / 0.095562 | 0.5038 / 0.9856 | 109 / 113 |
| Recent3 | 0.123576 / 0.128953 | 0.092057 / 0.094809 | 0.4604 / 0.821 | 181 / 191 |
| Shift3 | 0.130834 / 0.139309 | 0.097446 / 0.111518 | 0.5287 / 0.8531 | 87 / 102 |
| Mass5 | 0.116293 / 0.119265 | 0.084733 / 0.086146 | 0.4293 / 0.853 | 136 / 139 |
| Recent5 | 0.111343 / 0.115235 | 0.081857 / 0.083825 | 0.399 / 0.6939 | 231 / 238 |
| Shift5 | 0.122318 / 0.131904 | 0.090314 / 0.105631 | 0.5085 / 0.8306 | 99 / 132 |

Following the [F208](../00208-attention-menu/README.md) margin,
Mass3 needed at least 2% less late error than each of Roots,
Recent3 and Shift3 on both starts. It beat Shift3 by 3.96% and
6.75%, but had **1.68% and 0.74% higher** error than Recent3.
Their complete opening sequences matched on only 37 and 52 of
528 queries. Against Fold128, Mass3 gained 0.94% and 2.44% in
error while spending 40.91% more key dots. This missed the
separate requirement of lower error and fewer dots together.

| Reader | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Validation late |
|---|---|---|---|---|---|
| Fold128 | 0.20875 / 0.16392 | 0.12886 / 0.13576 | 0.11075 / 0.12025 | 0.12744 / 0.13998 | 0.126757 / 0.129893 |
| Roots | 0.2439 / 0.19779 | 0.13093 / 0.14212 | 0.13525 / 0.14898 | 0.14186 / 0.15401 | 0.141013 / 0.145615 |
| Mass3 | 0.20422 / 0.15815 | 0.12848 / 0.13637 | 0.10712 / 0.11213 | 0.12823 / 0.13912 | 0.124744 / 0.126274 |
| Recent3 | 0.18344 / 0.13691 | 0.12693 / 0.13375 | 0.11508 / 0.12002 | 0.12065 / 0.13401 | 0.123338 / 0.124759 |
| Shift3 | 0.21652 / 0.17912 | 0.12598 / 0.13016 | 0.12039 / 0.13625 | 0.13045 / 0.14207 | 0.129438 / 0.133331 |

Layer three is the exception. Mass3 improved over Recent3 by
6.91% and 6.58% there, with the same direction on validation.
Layer one favored recency by a wide margin. This suggests testing
mass only in layer three against a fixed recent allocation on
fresh text. Choosing a layer now would reuse the report examples.

## What does a carry change?

Each head has four late steps with at least three merges, when
the number of older packets reaches 32, 40, 48 or 56. This
gives 64 queries per start. **Before** appends the newly old leaf
but postpones this step's merges. It scores exactly the same
current query, token history and local window as Roots. The
adjacent packet columns change queries, so only the middle
column isolates the effect of the merges.

| Reader | Prior packet | Large carry | Following packet |
|---|---|---|---|
| Before | 0.124445 / 0.134829 | 0.117829 / 0.117492 | 0.146119 / 0.157342 |
| Fold128 | 0.117426 / 0.128886 | 0.117083 / 0.116857 | 0.128628 / 0.139136 |
| Roots | 0.124445 / 0.134829 | 0.142392 / 0.152412 | 0.146119 / 0.157342 |
| Mass3 | 0.107724 / 0.114350 | 0.124167 / 0.133707 | 0.127085 / 0.137064 |
| Recent3 | 0.110523 / 0.118162 | 0.122193 / 0.133421 | 0.124974 / 0.137989 |
| Shift3 | 0.113285 / 0.122183 | 0.128814 / 0.137840 | 0.132242 / 0.143958 |

On the same large-carry queries, three recent openings recover
part of the loss. Before has more visible entries than Roots,
and Fold128 has a different grouping. A node can remain perfectly
intact after a merge yet disappear from the default read.

## Cost per head

Mean late counts include the exact window. Dots include discarded
parents. Values count final contributions. Logical read KiB uses
512 bytes per FP64 key or value and excludes selection metadata,
the query, construction and any cache effects. Timing uses one
NumPy thread in a rotating order. It includes building Fold128
bands from prefix sums, scoring, routing, normalization and value
aggregation. It excludes streaming inserts, peak scoring, audit
and dense reference. This is a CPU diagnostic, sensitive to
scheduling and data layout.

| Reader | Key dots | Final values | Read KiB | Median µs | P95 µs |
|---|---:|---:|---:|---|---|
| Fold128 | 1109.3 | 1109.3 | 1109.3 | 475.5 / 467.4 | 553.2 / 539.5 |
| Roots | 795.2 | 795.2 | 795.2 | 147.5 / 148.7 | 220.4 / 216.2 |
| Mass1 | 1051.2 | 923.2 | 987.2 | 191.5 / 192.6 | 258.2 / 258.7 |
| Recent1 | 1051.2 | 923.2 | 987.2 | 184.6 / 186.8 | 249.7 / 251.4 |
| Shift1 | 1051.2 | 923.2 | 987.2 | 188.0 / 186.9 | 257.1 / 255.5 |
| Mass3 | 1563.2 | 1179.2 | 1371.2 | 268.2 / 270.5 | 339.0 / 345.8 |
| Recent3 | 1563.2 | 1179.2 | 1371.2 | 263.5 / 262.9 | 332.3 / 335.2 |
| Shift3 | 1563.2 | 1179.2 | 1371.2 | 270.6 / 271.0 | 342.3 / 348.1 |
| Mass5 | 2075.2 | 1435.2 | 1755.2 | 357.9 / 355.1 | 429.5 / 435.8 |
| Recent5 | 2075.2 | 1435.2 | 1755.2 | 342.1 / 342.6 | 418.1 / 416.0 |
| Shift5 | 2075.2 | 1435.2 | 1755.2 | 355.0 / 355.6 | 429.3 / 434.7 |

A static Recent implementation could avoid all intermediate
parent dots by choosing the final ranges first. The timed reader
keeps them to isolate selection. With fixed caps and width, the
root count and key dots grow at most logarithmically in history
length. A full scan to find the strongest raw key is evaluator
work only. The reader never sees that location.

At 8,192 positions all retained raw vectors occupy 8 MiB per
head. For layers one to three and layer four respectively, 57
and 54 immutable parents add 7.125 and 6.75 MiB. A merge averages
16,384 coordinate pairs, 32,768 scalar additions and multiplies
combined. The busiest step creates five parents. Construction
takes 1,867,776 and 1,769,472 such operations over the stream.

Fold128 needs 8 MiB plus 1 KiB per head for its local vectors
and old prefix array together. Updating its prefix sums costs
2,023,680 and 1,925,760 scalar additions. Forming the group means
adds 194,622 and 191,643 scalar operations per late read on
average. These retained payloads exclude Python objects, links,
answer logs, transient workspaces, caller data and allocator
effects. Both policies retain linear storage.

## Checks and limits

The hash-pinned capture matched dense replay within 2.45e-6.
Opening every branch reproduced dense FP64 within 1.88e-15
on all 4,096 queries. Every saved node stayed unchanged. A suffix
edit left earlier answers and decisions intact. Flipping value
signs changed every head and a planted key hidden by its opposite
was recovered after opening their parent. Five targeted tests
passed. A separate static scorer reconstructed all 49,152
policy outputs from original ranges, verifying paths, peak hits,
merge counts and budgets. Maximum deviation was below 2e-15.

The two starts share the same validation and report passages.
Queries and states came from Dense. We measured isolated attention
outputs. We cannot infer text generation, end-to-end speed,
stability across weight updates or recall on unfamiliar passages.
The closed exam stayed sealed.

## Reproduction

Use the F178 archive, the original task files for F178 and F203
and the topic Python environment. From this directory set OUT
to an empty directory. Run the comparison after checking admission.

```sh
export OUT=$(mktemp -d)
make test preflight
```

```sh
make run verify
```
