# F256 · One compressed value difference per split

**Passed on both frozen starts** · [Plan](../tasks/00244-path-detail.md)
· [Driver](../dev/path_detail.py) · [Tests](../dev/test_path_detail.py)
· [Independent audit](../dev/audit256.py) · Source `cd68de34` · `exp/00256`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00256/001_detail/verified.json)

**Detail8 preserved every paired decision with 13.28% of the
archived value bytes.** It achieved 203 and 199 wins in 256
stories per start, matching Key4. Mean cost of a matching name
changed by −0.000114 and +0.000101 bits. The three limits were
five changed pairs, 0.05 extra bits and 15% of the child value
bytes. Keys remained exact and took just as much space.

## What the read keeps

[F255](../00255-path-values/README.md) found that ranking by
the exact keys while reusing each original parent's value
lost most of the spelling gain. Keep a cheap record of what
distinguishes the two children instead.

**Base** reads Recent's original cover. **Key4** selects four
pooled parents per head by key score, follows the better child
down each path and keeps siblings in the final read. The scores
include the log count of represented bytes at normalization.
**KeysOnly** uses those same scores and paths and repeats the
original parent's value across that subtree.

Let L and R be means over equal-sized children. Their live
parent holds P = (L + R) / 2. When merging, store D = (L − R) / 2.
Recover L as P + D and R as P − D. Every deeper split starts
from the child just recovered. This is a Haar decomposition.

**Detail32** stores D in FP32. **Detail8** stores 64 signed
int8 entries per head and one FP32 scale. Set the scale to
the largest absolute entry divided by 127, or one for an
all-zero vector. Divide by the scale and round to nearest
with ties to even. Multiply by the scale when reading. Both
use exact Key4 keys and scores. The detail decoder gets only
the live values, addresses and detail payload.

## Matched name probes

Reuse F157's two frozen starts on all 256 open
[F242](../00242-path-transfer/README.md) stories. Run native
Recent in the first three layers. Score just the required
answer queries in the final layer, in FP32 on the RTX 3090.
Prompts contain 8,192 bytes. Earlier names are inside pooled
groups of 2–8 entries at all relevant final-layer queries.
No reader receives their positions.

Each story has two possible spellings for the earlier name
and two possible answers. A win requires the corresponding
answer to score strictly higher in **both** directions.
Sum log probabilities over the whole name. Match and swap
are mean costs per complete answer in bits. Influence is the
median half-change in spelling log odds, in bits. Retained
counts the specific stories that Key4 won and Base missed,
124 on start 1461 and 121 on start 1462.

| Start | Reader | Wins /256 | 800–1,023 /189 | 1,024–1,279 /67 | Retained | Influence | Match / swap |
|---|---|---:|---:|---:|---:|---:|---|
| 1461 | Base | 79 | 66 | 13 | 0 | 2.55 | 9.070 / 12.295 |
| 1461 | Key4 | 203 | 160 | 43 | 124 | 7.60 | 5.644 / 13.330 |
| 1461 | KeysOnly | 131 | 107 | 24 | 52 | 4.49 | 7.564 / 12.375 |
| 1461 | Detail32 | 203 | 160 | 43 | 124 | 7.60 | 5.644 / 13.330 |
| 1461 | Detail8 | 203 | 160 | 43 | 124 | 7.60 | 5.644 / 13.330 |
| 1462 | Base | 79 | 68 | 11 | 0 | 2.72 | 8.851 / 11.929 |
| 1462 | Key4 | 199 | 157 | 42 | 121 | 7.77 | 5.401 / 13.403 |
| 1462 | KeysOnly | 131 | 107 | 24 | 52 | 4.69 | 7.288 / 12.199 |
| 1462 | Detail32 | 199 | 157 | 42 | 121 | 7.77 | 5.401 / 13.403 |
| 1462 | Detail8 | 199 | 157 | 42 | 121 | 7.78 | 5.401 / 13.403 |

Subtract each control from Detail8. Gained and lost refer to
wins unique to one side. Positive changes in percentage points
and negative cost changes favor Detail8. Brackets give 95%
percentile intervals from 5,000 matched whole-story draws with
NumPy seed 256.

| Start | Reader | Control | Gained / lost | Change in points | Matching cost change in bits |
|---|---|---|---|---|---|
| 1461 | Detail8 | Base | 124 / 0 | +48.4 [+42.6, +54.7] | -3.426091 [-3.679245, -3.176142] |
| 1461 | Detail8 | Key4 | 0 / 0 | +0.0 [+0.0, +0.0] | -0.000114 [-0.000337, +0.000103] |
| 1462 | Detail8 | Base | 121 / 1 | +46.9 [+41.0, +53.1] | -3.449382 [-3.721508, -3.191101] |
| 1462 | Detail8 | Key4 | 0 / 0 | +0.0 [+0.0, +0.0] | +0.000101 [-0.000101, +0.000308] |

No single spelling preference changed either. The largest
absolute change in an individual complete answer score was
0.0229 and 0.0249 bits respectively. The zero-width intervals
for paired wins follow from resampling identical decisions.
They give no bound for unseen stories.

## Archive bytes per prompt

The read needs an exact key at each child and one detail for
the pair. A head's two FP32 value vectors occupy 512 bytes.
Detail8 uses 64 signed bytes and a four-byte FP32 scale. That
is **13.28125%** of the child value bytes, including scales.
Detail32 needs 256 bytes. Neither method compresses keys.

The parallel diagnostic builds a complete hierarchy of six detail
levels for an 8,192-byte input, including nodes outside the
live searches. There are 8,064 splits per head across all
levels. Four heads give these tensor storage sizes.

| Value payload | Bytes | Fraction of child values |
|---|---:|---:|
| Both children, FP32 | 16,515,072 | 100% |
| One FP32 detail | 8,257,536 | 50% |
| Detail8 codes | 2,064,384 | 12.5% |
| Detail8 scales | 129,024 | 0.78125% |
| Detail8 combined | 2,193,408 | 13.28125% |

The [F247 streaming layout](../00247-path-stream/README.md)
reserves 128 archive pages per component. It would need 64
detail pages for 128 child pages. Its 53 merges write 106
child pages, corresponding to 53 detail pages. Each Detail8
page would hold 128 × 4 × 68 bytes. With that layout, persistent
key and value storage at 8K would be as follows.

| Reader | Live K/V | Reserved keys | Reserved values | Total |
|---|---:|---:|---:|---:|
| Key4 | 8.75 MiB | 16 MiB | 16 MiB | 40.75 MiB |
| Detail32 | 8.75 MiB | 16 MiB | 8 MiB | 32.75 MiB |
| Detail8 | 8.75 MiB | 16 MiB | 2.125 MiB | 26.875 MiB |

These are projections for F247. This diagnostic materializes
control arrays and workspaces together. It measures neither
peak device allocation nor latency. The archive still grows
linearly. Search still pays for the same keys and splits.

## Checks and limits

The [setup checks](../tasks/00244-path-detail.json) verified
1,056 variants and all 264 hidden-name cases including eight
pilots. The F242 Dense references won 178 and 206 pairs. F255
showed at least 1.886 bits of cost benefit from retaining the
original values on each start.

A separate NumPy decoder rebuilt all sibling and terminal
vectors from raw pilot slices on 512 path checks, reproducing
the values exactly. All 32 direct FP64 attention checks came
within 2.57 × 10⁻⁷ of the reader. Poisoning the backing value
archive after retaining the live cover and detail payload
changed none of 464 pilot readouts. Omitting the details
changed attention by at least 0.178 in the largest component
of every pilot batch. Future edits left earlier logits intact.
Visible edits changed every policy.

The three controls reproduced F255's scores exactly. Detail32
matched Key4 within 0.000009 bits with zero pair changes.
The read kept F255's 79,991 and 82,563 splits across 3,468
answer-byte queries per start. Five CPU tests and both shared
suites passed. A fresh process reproduced every score
within 1e−6 bits using alternate
FP64 reductions. The independent CPU audit checked rescue
identities, decisions, controls, intervals, storage and rules.

These are open, reused name probes on two small frozen models,
with the target bytes in groups of 2–8 entries. Rounding
errors may accumulate in deeper trees. There was no training,
ordinary-text evaluation or closed exam. Test a real streaming
writer and recursive reader against full Key4 on ordinary
passages and deeper paths before relying on this storage budget.

## Reproduce

Use the [Makefile](Makefile), archived F157, F242, F251 and
F255 records and the original F146 cache. Set `CACHE` to the
absolute cache path. Run here on the RTX 3090.

```sh
export CUDA_VISIBLE_DEVICES=0 OUT=$(mktemp -d)
make test preflight
```

Check admission before continuing in the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
