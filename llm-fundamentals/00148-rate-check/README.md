# F148 · Did graph replay cause the Dense failure?

**Verified · 29 December 2026** · Run revision `2334908b` · [Plan](../tasks/00136-rate-check.md) · [Training](../dev/rate_check.py) · [Verifier](../dev/rate_check_verify.py) · [Makefile](Makefile)

**Dense collapsed with and without graph replay at 0.0015.** At
0.0003, both modes improved at every scheduled validation check.
They finished just 0.00134 bits/byte apart on the report set.
Use the lower rate as a candidate for a longer matched comparison.
This test covers one start on one 3090 through 20,000 updates.

[Explore the four trajectories](/home/user/data/research/llm-fundamentals/exp_00148/001_rate/comparison.html) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00148/001_rate/verified.json) · [Training log](/home/user/data/research/llm-fundamentals/exp_00148/train.log)

## When the advantage reversed

[F146](../00146-story-depth/README.md) lost over three bits/byte
on the 4090 between 7,700 and 15,400 updates with graph replay.
On the 3090 the high rate still led at 7,700 updates in both modes.
By 12,000 both high-rate fits trailed their low-rate counterparts.

Validation bits per byte on the same 524,288 targets at every check.
The last two columns score 8,388,608 separate report targets at
20,000 updates. Lower loss and higher top-one byte accuracy are better.

| Mode | Peak rate | 7,700 | 10,000 | 12,000 | 15,400 | 20,000 | Report | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph | 0.0015 | 0.89318 | 0.86164 | 1.29591 | 3.84783 | 4.14627 | 4.14630 | 22.14% |
| Eager | 0.0015 | 0.89123 | 1.15915 | 1.23395 | 4.44991 | 4.45290 | 4.45460 | 18.55% |
| Eager | 0.0003 | 1.00009 | 0.94264 | 0.91156 | 0.87595 | 0.83982 | 0.84087 | 81.51% |
| Graph | 0.0003 | 0.99989 | 0.94560 | 0.91768 | 0.87944 | 0.84229 | 0.84221 | 81.48% |

Both high-rate runs first met the planned collapse rule at 15,400.
Their losses rose at least 0.50 from a previous sampled best at
or below 1.5. At 20,000 they remained 3.28462 and 3.56167 bits/byte
above those bests in graph and eager mode respectively. Each lower-rate
fit met the 1.5 ceiling on both sets and the 0.10 limit on regression
from step 6,000 onward. The final report gap met the 0.05 limit.

## What changed inside the model?

Root mean square of first-layer queries and keys on the same eight
validation rows, followed by the largest mean gradient norm over
nonoverlapping 100-update windows before clipping.

| Mode and rate | Query / key at 7,700 | Query / key at 15,400 | Peak norm | Window ending |
|---|---:|---:|---:|---:|
| Graph 0.0015 | 0.75 / 0.43 | 546.93 / 498.79 | 1,069.92 | 14,200 |
| Eager 0.0015 | 1.08 / 0.68 | 1,010.02 / 929.20 | 1,185.31 | 14,900 |
| Eager 0.0003 | 0.29 / 0.22 | 0.42 / 0.26 | 4.90 | 100 |
| Graph 0.0003 | 0.27 / 0.21 | 0.35 / 0.23 | 4.90 | 100 |

At the higher rate the first layer's query weight RMS also rose
from 0.042 to 0.829 with replay and 0.045 to 1.109 without it.
The corresponding value weights shrank. Query and key growth
coincided with lost accuracy. Establishing a causal role needs a
separate intervention. Replay was unnecessary for failure here,
though the two paths diverged in timing and severity. Both paths
share the fused optimizer, Flash attention and reduced precision.
Either device or start could affect the threshold for instability.

## Why the comparison is matched

Train [F143](../00143-crossed/README.md) Dense, four layers of
width 256 with 3,215,872 parameters. Each fit starts at seed 1461
and uses the first 160,000 rows from the full F146 permutation of
800,000. Each update predicts 8 × 2,048 bytes before learning,
for 327,680,000 targets per fit. Use the [F144 step](../dev/crossed_graph.py)
with FP32 weights, BF16 Flash attention, gradient clipping at one
and fused capturable AdamW, betas 0.9 and 0.95, decay 0.05. Ramp
linearly to peak over 1,000 updates and hold. Eager executes each
operation directly. Graph replays the captured update with new
data and rate buffers. Timings are outside the comparison.

**Admission passed.** The [setup records](/home/user/data/research/llm-fundamentals/exp_00148/001_rate/setup.json)
match F146 cache, code, starting weight and order hashes. There were
no repeated training rows or shift errors. Every validation oracle
answer passed and every rotated answer failed. Uniform error was
under 0.00000003 bits. Three suffix edits left earlier logits unchanged.
Across eight steps at each rate, loss differences stayed below 0.000054
nats against 0.01 allowed. Weight discrepancies reached 0.0593%
of eager displacement against a 2% limit. Batch, rate and step checks
passed, including the pilot warmup boundary.

A discarded low-rate replay pilot reached 1.31137 validation
bits/byte at step 3,000, below the coarse 3.29849 threshold from
the F146 report bigram. [Rescoring the pilot](/home/user/data/research/llm-fundamentals/exp_00148/001_rate/pilot-audit.json)
agreed within 1e-9. The pilot reused this stream and supplies no
independent replication.

## Self-review and reproduction

The [audit](/home/user/data/research/llm-fundamentals/exp_00148/verify.log)
rebuilt held inputs and targets from the cache, loaded all 40 main
checkpoints and rescored every validation point and final report.
It reused the reader with [F146's separate scorer](../dev/check_story_depth.py),
checking the first batch against FP64 log partition minus target logit.
A forward hook checked the first-layer projections. Recomputed scale
measurements matched within 0.0002% at the checkpoints. The per-update
loss and norm histories come from saved traces. Intermediate updates
were not replayed during verification.

Use the F146 cache and PyTorch 2.10.0+cu128 on GPU 0 in PCI order.
From this directory, export `CACHE` as the existing cache directory and
`OUT` as a fresh local directory. To rebuild a missing cache separately,
use F146's [corpus builder](../dev/story_corpus.py). Keep the shared
cache read-only. Run `make preflight`, check admission against the
[specification](../tasks/00136-rate-check.json), then run
`make run verify page` after admission. The original
[commands](/home/user/data/research/llm-fundamentals/exp_00148/study.sh)
and [checksums](/home/user/data/research/llm-fundamentals/exp_00148/results.sha256)
record paths and artifacts. Reduced precision can produce differing
trajectories even with the same start.

Topic tests passed before and after. The storage server refused
group ownership changes on the first copy. A [second pass](/home/user/data/research/llm-fundamentals/exp_00148/verify-archive.sh)
skipped metadata changes and [verified all 49 file hashes](/home/user/data/research/llm-fundamentals/exp_00148/archived.log).
