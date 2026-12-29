# F186 · The question helped route the read, but the prefix mattered too

**Negative · 29 December 2026** · Source `exp/00186` · Code `b574409e` · [Plan](../tasks/00174-search-lookup.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00186/001_lookup/verified.json)

**A fresh search at the question improved all four comparisons
against recency and sharing. Neither reader reached the target.**
Even reading every key at the final position in all layers recovered
only 71 of 96 groups per probe on 1462. The same intervention solved
both probes perfectly on 1461. Earlier approximate computation can
limit what a later, more expensive lookup recovers.

## Isolating the last token

Use both frozen [F185](../00185-search-shift/README.md) one-byte
readers. Full has native attention everywhere. For all other arms
[F180](../00180-search-tiled/README.md) Time32 processes the same
prefix. Its query at 2016 selects branches before the two-byte
question at 2046–2047. Cache that prefix and replace only position
2047 in each of four layers, propagating the new state to the next
layer. Every lookup still scores the latest 256 positions exactly.

* Shared uses the original tile's choice. Fresh searches with the
  current question state. Recent opens the four newest remote leaves.
* Marked prioritizes both literal @ locations in remote text plus
  two recent leaves. It sees neither the correct answer nor the
  requested key. It tests a format-specific locator.
* These four choices each open four of 56 remote 32-byte leaves
  per head and keep eight counted means per rejected node. AllFinal
  reads every position at the last query. This is dense work for
  one row. Only Full also computes the earlier states densely.

## Answer accuracy

Slashes separate report and additional F185 probes. Each has 384
single questions, 192 matched question changes and 96 four-way
groups. A group requires both questions with both label assignments.

| Start | Last read | Right / 384 | Wrong record | Complete / 96 | Question changes / 192 | Requested leaf opened by any head / 384 |
|---|---|---:|---:|---:|---:|---:|
| 1461 | Full | 384 / 384 | 0 / 0 | 96 / 96 | 192 / 192 | 384 / 384 |
| | Shared | 124 / 110 | 48 / 43 | 1 / 1 | 132 / 121 | 176 / 168 |
| | Recent | 49 / 35 | 54 / 41 | 0 / 0 | 101 / 100 | 0 / 0 |
| | Fresh | 223 / 228 | 34 / 28 | 19 / 24 | 150 / 148 | 355 / 368 |
| | Marked | 384 / 384 | 0 / 0 | 96 / 96 | 192 / 192 | 384 / 384 |
| | AllFinal | 384 / 384 | 0 / 0 | 96 / 96 | 192 / 192 | 384 / 384 |
| 1462 | Full | 384 / 384 | 0 / 0 | 96 / 96 | 192 / 192 | 384 / 384 |
| | Shared | 148 / 148 | 14 / 30 | 8 / 6 | 128 / 105 | 64 / 77 |
| | Recent | 140 / 138 | 14 / 31 | 7 / 5 | 113 / 99 | 0 / 0 |
| | Fresh | 271 / 256 | 6 / 19 | 26 / 23 | 180 / 165 | 156 / 151 |
| | Marked | 259 / 256 | 8 / 20 | 25 / 27 | 179 / 169 | 384 / 384 |
| | AllFinal | 354 / 357 | 2 / 5 | 71 / 71 | 190 / 187 | 384 / 384 |

Fresh changed its four-address set on 86.8–89.6% of paired
head queries. Its requested versus other record access rates on
the first probe were 13.48% versus 8.94% on 1461 and 8.40% versus
4.13% on 1462 per layer and head. The other sparse selectors never
changed their leaf sets with the final letter. A hit in any head
does not ensure an answer. Earlier states and summaries can also
carry information when the leaf is never opened at the end.

Fresh's report band counts were 93/67/63 and 105/85/81 out of
128 each. Additional counts were 87/68/73 and 90/81/85. It beat
Recent by more than ten groups everywhere. It failed the required
116 per band and 72 complete groups. AllFinal on 1462 reached
122/113/119 and 122/116/119. Next expand exact attention backward
through the suffix to localize the remaining deficit.

## Checks

[Final read](../dev/search_last.py) · [Evaluation](../dev/search_lookup.py) · [Tests](../dev/test_search_lookup.py) · [Makefile](Makefile).
Use F157 and F185 archives and run `make test preflight`, check
admission, then `make run verify`. FP32 on the 4090. No training
or closed exam. Native predictions reproduced F185 exactly.
The shared last row agreed with batched Time32 to 0.000016.
The NumPy reference agreed within 0.00000030 on 64 reads.
Suffix edits had no earlier effect. Exact partition, marker and
recency checks, four tests and the topic suite passed. Verification
reproduced every logit and address. Separate scoring recovered the
requested and other locations directly from the bytes and checked
all arrays. This synthetic result does not establish story quality.
