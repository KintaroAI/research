# F189 · Exceptional keys also helped ordinary TinyStories prediction

**Passed the quality comparison · 29 December 2026** · Source `exp/00189` · Code `7847276b` · [Plan](../tasks/00177-search-transfer.md) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00189/001_transfer/verified.json)

**Keeping the key farthest from its group mean reduced prediction
loss on all 32 passages for both starts against both equal-slot
controls.** Full attention remained more accurate and faster.
The new method lost 0.02998 and 0.03398 bits/byte against Full.

## What transferred

[F188](../00188-search-exception/README.md) used two adapted readers
on isolated records. Here both models are the original frozen F157
language readers with no embedding shift. Use F146 report rows
256–287, 262,144 ordinary targets per start. Keep the same shared
32-byte searches in every sparse layer. Each head opens up to four
32-byte leaves. The recent local window remains exact.

Time8 uses eight means per rejected node. Time16 uses two half-group
means per Time8 group. Key preserves one original key and paired
value per group and the mean of the other tokens. Each vote has
its corresponding count. Random preserves a fixed random location
instead. Time16, Random and Key have equal final slot counts.
Actual work differs. The index and choices depend on earlier states.

| Policy | Bits/byte | Byte error % | Last quarter bits/byte | Seconds for all 32 |
|---|---:|---:|---:|---:|
| Native Full | .75948 / .74983 | 16.84 / 16.62 | .75855 / .74485 | .399 / .366 |
| Time8 | .80899 / .80108 | 17.82 / 17.69 | .85036 / .84464 | .796 / .787 |
| Time16 | .79929 / .78933 | 17.65 / 17.44 | .83580 / .82549 | .801 / .797 |
| Random | .80113 / .79132 | 17.68 / 17.49 | .83888 / .82711 | 1.096 / 1.094 |
| Key | .78947 / .78382 | 17.46 / 17.33 | .81782 / .81364 | 1.118 / 1.118 |

Slashes separate 1461 and 1462. Key improved over Time16 by
0.00982 [0.00869, 0.01099] and 0.00552 [0.00468, 0.00636].
Gains against Random were 0.01167 [0.01037, 0.01300] and 0.00751
[0.00668, 0.00835]. Intervals use 10,000 paired row draws and
measure text variation. Both point estimates had to exceed 0.005
with positive lower bounds and loss within 0.05 of Full. The
second gain versus Time16 only just qualifies.

One synchronized measurement per arm on an RTX 4090, eager FP32,
one warmup, batch one including selection, index and scoring.
Key took 2.80 and 3.05 times as long as Full. These results do
not establish faster generation, savings in stored bytes or
generalization beyond these small byte models.

## Verification

[Code](../dev/search_transfer.py) · [Tests](../dev/test_search_transfer.py) · [Makefile](Makefile).
Use F146, F157 and F188 archives. Run `make test preflight`, review
admission, then `make run verify`. The original Time8 comparison
using direct group means differed from the F180 recursive reduction
by up to 0.000145 in FP32 logits, above the 0.0001 limit. Before
the study, the control was restored to the original reduction and
its mask built from absolute indices. It matched F180 exactly.
The three matched-slot methods retained their F188 implementations.
Earlier logits did not move under future edits. Independent score
errors were below 0.000002. Three tests and the topic suite passed.
Verification reproduced every score array. A separate calculation
checked hashes, totals and all paired intervals. No training or
closed exam. Next ask whether a short learned message can restore
the ordered states themselves.
