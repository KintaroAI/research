# F214 · Train with a wider final layer

**Success on the primary test** · [Plan](../tasks/00202-bridge-long.md)
· [Code](../dev/bridge_long.py) · [Attention](../dev/branch_bridge.py)
· [Tests](../dev/test_bridge_long.py) · Code `53a68357` · `exp/00214`
· [Results](/home/user/data/research/llm-fundamentals/exp_00214/001_bridge/verified.json)

**Bridge trained at 1.70× Dense throughput and
recovered 112 of 128 medium pairs.** Narrow got
4, Key 13 and Dense 97.
On the second start Bridge got 107 against 2 for Narrow.
Both Bridge readers scored **zero** on the longer gaps. The widened layer was useful where the earlier name was
within direct reach. It left the harder retrieval problem open.

## Experiment

[F210](../00210-span-probe/README.md) identified a useful layer
by narrowing a frozen Dense reader. Here the models actually
**train** using their assigned windows. No cue marks a query.

Use the same four layers, 256 channels, 3,215,872 parameters, F151
normalized queries and keys and 1,638,400,000 TinyStories byte
targets per reader. All use 100,000 AdamW updates, two 8,192-byte
rows each, deterministic CUDA Graphs and Flash BF16. Continue
qualified seed 1461 [F213](../00213-branch-bridge/README.md)
pilots with their optimizer and schedule. Seed 1462 starts anew.

* [F202](../00202-branch-long/README.md) Dense and Key are the
  matched references. Key uses the current causal 128-byte block,
  the preceding block, and a tournament winner and remaining mean
  per older interval and head.
* Both Narrow and Bridge use Key in layers one through three.
  In layer four, Narrow uses the current causal block and one
  previous block. Bridge extends this to four previous blocks.
  That layer has no remote summaries or empty votes.
* Local4 uses the same wide local view in all four layers.

The first three layers of Bridge retain the O(n log n) work of
Key at fixed width. The exact layer costs O(n) for a fixed window.
A direct read there covers 513–640 keys once the window fills.
Old information can still propagate through the lower layers.

## Ordinary prediction

All 1,024 report rows, 8,388,608 targets. Edge covers the first
16 positions of each block. Erased zeros the lower remote slots
without changing their number. Local4 must be identical after
erasure. Times sum synchronized training windows, including
pilot steps where present. Setup, storage and evaluation are
excluded. Peak measures allocated MiB in the final fitting segment
including resident data, setup and validation. It does not cover
the full lifecycle.

| Seed | Reader | GPU | Bits/byte | Edge | Accuracy | Erased loss | Seconds | Peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1461 | Dense | 4090 | 0.76491 | 0.77921 | 83.05% | — | 2149.7 | 2746 |
| 1461 | Key | 4090 | 0.70393 | 0.73605 | 84.37% | 0.70553 | 1279.4 | 2761 |
| 1461 | Bridge | 4090 | 0.66484 | 0.68326 | 85.17% | 0.66502 | 1266.4 | 2735 |
| 1461 | Narrow | 4090 | 0.70211 | 0.73354 | 84.42% | 0.70454 | 1234.6 | 2735 |
| 1461 | Local4 | 4090 | 0.69839 | 0.71578 | 84.47% | 0.69839 | 1239.7 | 2658 |
| 1462 | Dense | 3090 | 0.75649 | 0.77013 | 83.23% | — | 4422.0 | 2666 |
| 1462 | Key | 3090 | 0.70104 | 0.73265 | 84.42% | 0.70263 | 2588.7 | 2761 |
| 1462 | Bridge | 4090 | 0.67325 | 0.69286 | 85.00% | 0.68039 | 1267.4 | 2735 |
| 1462 | Narrow | 4090 | 0.69931 | 0.73267 | 84.49% | 0.69995 | 1235.0 | 2735 |

Compare speed only on seed 1461. All F214 models ran on the
4090. F202's second start used the 3090, so hardware is also
different in the secondary quality comparison.

## Paired recall

Use F195's original 8K-padded open tests. Count a pair only if
both versions prefer the complete name matching the earlier
mention. Medium gaps have 256–511 bytes between names, far
gaps 640+. Each group has 128 stories inside the first 2K bytes.
Accuracy scores the two preferences separately. Median is the
signed effect in bits of changing the earlier name. Erased and
Narrowed are medium pair counts. Narrowed retains the trained
Bridge weights but shrinks the fourth layer's access at test time.
Dashes mark comparisons outside this measurement.

For query position i and p previous blocks, the direct window
starts at max(0, (floor(i/128) − p) × 128). Checking every
candidate query on the fixture, Bridge can see the complete
earlier spelling directly in 128/128 medium stories and 0/128
far stories. Narrow can do so in 0/128 medium stories. Local4
also widens the lower layers, so its comparison changes two things.

| Seed | Reader | Medium | Accuracy | Median | Erased | Narrowed | Far |
|---|---|---:|---:|---:|---:|---:|---:|
| 1461 | Dense | 97 | 87.89% | 8.400 | — | — | — |
| 1461 | Key | 13 | 55.08% | 0.090 | 0 | — | — |
| 1461 | Bridge | 112 | 93.75% | 9.861 | 110 | 1 | 0 |
| 1461 | Narrow | 4 | 51.56% | 0.521 | 3 | — | 3 |
| 1461 | Local4 | 94 | 86.72% | 9.619 | 94 | — | 0 |
| 1462 | Dense | 95 | 87.11% | 8.215 | — | — | — |
| 1462 | Key | 14 | 55.47% | 0.606 | 4 | — | — |
| 1462 | Bridge | 107 | 91.80% | 10.557 | 105 | 1 | 0 |
| 1462 | Narrow | 2 | 50.78% | 0.112 | 1 | — | 1 |

Primary seed 1461. Require Dense to recover at least 80 pairs.
Require Bridge to reach 80% of Dense with positive influence,
at least 1.25× training speed, no higher ordinary loss, and
positive lower bounds against both trained Narrow and the
test-time narrowing. Benefit from summaries is a separate test.

Bridge minus control in percentage points. Paired 95% intervals
use 5,000 shared whole-story draws.

| Comparator | 1461 |
|---|---:|
| Trained Narrow | +84.38 [+77.34, +90.62] |
| Same weights, narrowed access | +86.72 [+80.47, +92.19] |
| Remote slots erased | +1.56 [+0.00, +3.91] |
| Key | +77.34 [+69.53, +84.38] |

On the second start (1462), Bridge minus Dense +9.38 [+3.91, +14.84], Key +72.66 [+64.06, +80.47], Narrow +82.03 [+75.00, +88.28] points.

The separate test of a positive effect from the summaries did not pass.

The first Bridge kept all four of Narrow's medium wins and gained
108. Shrinking its window without retraining reduced it from
112 to one. By comparison, erasing lower-layer summaries lost two
and gained none, with a lower bound of zero. The second Bridge
went from 107 to one when narrowed, and to 105 with erasure.
The loss increase on ordinary text under erasure was 0.00019
on the first start and 0.00714 on the second.

Local4 kept 94 medium pairs and zero far. Its loss was 0.69839
bits per byte, higher than Bridge at 0.66484. Its faster training
and similar medium reach make it worth keeping as a control.

The earlier layer choice used this development material.
A win within a known window does not establish retrieval over
the full 8K history. The closed exam stayed sealed.

## Checks and reproduction

The pilot restore, future edits, optimizer replay, initial values
and data order were checked before training. Each fit passed the
10k bigram gate and optimizer counters. Independent FP64 scoring
from reloaded checkpoints, three dedicated tests and the shared
suite passed. Use the F146 cache, archived dependencies and one
4090. The fit order below reflects completed fits. Check all preflight
observations against the [registered thresholds](../tasks/00202-bridge-long.json)
and stop before training if any fail.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight
```

After admission, in the same shell, run

```sh
for item in Bridge-1461 Narrow-1461 Local4-1461 Bridge-1462 Narrow-1462; do
  make fit evaluate verify ARM="${item%-*}" SEED="${item#*-}"
done
make summarize
```
