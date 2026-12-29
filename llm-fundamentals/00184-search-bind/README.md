# F184 · The reader found both possible values but failed to bind them

**Negative · 29 December 2026** · Source `exp/00184` · Code `ce166dd7` · [Plan](../tasks/00172-search-bind.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00184/001_bind/verified.json)

**Neither dense control qualified.** After 2,400 updates the full
readers selected a digit present in the two records on 368/384 and
384/384 questions. They chose the right one on only 183 and 192.
Changing just the question changed the predicted byte on 8/192 and
0/192 pairs. Neither reader got both questions right for even one
fixed assignment. Do not attribute this failure to sparse attention.

## Test

Adapt separate copies of F157 Dense 1461 and 1462 using exactly
the same synthetic stream. Each 2048-byte prompt contains two
records such as `@A5` and `@B2` in random lowercase filler, with
distinct digits 0–7. The last two bytes ask `@A` or `@B`. Predict
one unrestricted byte from the entire vocabulary. In each of 96
report groups, keep the filler and positions, swap the two digits,
and ask both questions again. Getting all four requires sensitivity
to the association. Literal parsing solved every example. The
bands comprise remote 32-byte leaves 2–9, 10–17 and 18–25. Each
query tests one of 128 targets per band, with balanced order.

| Mode | Start | Right / 384 | Other record | Hits by band / 128 | All four / 96 |
|---|---:|---:|---:|---|---:|
| Full | 1461 | 183 | 185 | 66 / 57 / 60 | 0 |
| Full | 1462 | 192 | 192 | 64 / 64 / 64 | 0 |
| Erased | 1461 | 38 | 38 | 14 / 12 / 12 | 0 |
| Erased | 1462 | 52 | 52 | 20 / 16 / 16 | 0 |
| Local | 1461 | 48 | 48 | 14 / 16 / 18 | 0 |
| Local | 1462 | 54 | 54 | 20 / 17 / 17 | 0 |

Erased replaces both records by x bytes. Local retains the current
and preceding 128-byte block in each layer, with F143 padding.
Neither can see a swap. The full predictions changed on only
16/192 and 0/192 swaps with the question held fixed. Admission
required at least 116 correct per band and 72 complete groups.

## Training and checks

One 4090, BF16 FlashAttention, FP32 weights, batch 8, AdamW with
0.0003 learning rate after 80 warmup updates, global norm clip 1,
weight decay 0.05 and betas 0.9 and 0.95. Eight copies per record
for 480 updates, then two for 480, then one for 1,440. FP32
single-record validation hits out of 384 were 0, 140, 165, 184,
176 and 185 on 1461 and 0, 135, 192, 190, 193 and 192 on 1462.
All complete counts stayed at zero. These disposable adapted
weights have no measured language retention. No closed exam.

Default backward execution failed the optimizer comparison before
training. Enabling deterministic algorithms and setting the cuBLAS
workspace made all three captured updates agree exactly with
eager losses and weights on both starts. The original reader lost
0.739 and 0.726 bits/byte on the validation text. All 19,968
examples passed independent parsing. Fillers were distinct between
groups and splits. Four tests and the topic suite passed. Reloaded
checkpoints reproduced every final logit. Separate rescoring used
the swapped labels to identify decoy predictions.

[Generator](../dev/search_records.py) · [Training](../dev/search_bind.py) · [Tests](../dev/test_search_bind.py) · [Makefile](Makefile).
Use the F146 cache and F157 archive. Run `make test preflight`,
review admission, then `make run verify`. Next supply the preceding
letter directly to the value's embedding. Compare with a shift
of two to check whether adjacency is what helps.
