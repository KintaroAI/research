# F239 · Four paths recovered much of the full next-byte distribution

**Passed for approximation of a full last-layer read**
· [Design](../tasks/00227-path-fidelity.md)
· [Implementation](../dev/path_fidelity.py)
· [Tests](../dev/test_path_fidelity.py)
· [Audit](../dev/audit239.py) · Source `0ebd9894` · `exp/00239`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00239/001_fidelity/verified.json)

**Four query-selected paths cut the average divergence from
the exact fourth layer by 77.7% and 85.6% on the two starts.**
Displacing those paths at the same cost removed almost all of
the benefit. Which archived children the query visits matters
even when the original bytes are outside the visible window.
This test cannot establish whether the model knew the answer.

## What this comparison measures

[F235](../00235-deep-names/README.md) remains blocked. One Dense
model missed its minimum count for a name-recovery test. Use
all 96 open long contexts without filtering by correctness or
preference. Keep both versions of the earlier spelling, giving
192 prefixes per start. End each prefix immediately before the
second spelling. Zero all later inputs and never score the
answer. Compare the entire probability vector over 256 possible
next bytes.

Keep the original F157 weights frozen, starts 1461 and 1462,
8,192-byte capacity, RTX 3090, FP32. Keep the first three layers
on [Recent](../00230-forest-frontier/README.md) throughout.
The teacher reads all original fourth-layer keys and values made
by those first three layers. All comparisons ask for agreement
with that fixed computation, including on wrong predictions.
A Dense model in all four layers could behave differently.

Use [F236's per-head search](../00236-forest-paths/README.md)
at the last layer. Base reads the initial Recent cover. Key4,
Key16 and Key32 start at the highest-scoring pooled entries,
then follow the higher-scoring child until reaching individual
keys, always keeping the sibling. Shift4 and Shift32 displace
each starting address by half its node while preserving its depth.
Near starts at 32 recent entries and descends right. No route
receives the earlier location.

## Results

Jensen–Shannon divergence in bits compares two probability
distributions. Lower is closer. Agreement counts matching most
probable bytes out of 192. Relative head error is the norm of
the difference in concatenated attention outputs divided by the
teacher's norm, across queries. Live entries average the size
of the final attention cover per head. Work also includes
visiting internal nodes and selecting the path.

| Start | Reader | Divergence | Agreement | Head error | Live |
|---|---|---:|---:|---:|---:|
| 1461 | Full | 0.000000 | 192 | 0.0000 | 4595.7 |
| 1461 | Base | 0.089269 | 145 | 0.2181 | 1267.7 |
| 1461 | Key4 | 0.019868 | 169 | 0.1541 | 1276.0 |
| 1461 | Shift4 | 0.089211 | 147 | 0.2175 | 1276.0 |
| 1461 | Key16 | 0.008156 | 179 | 0.1328 | 1301.3 |
| 1461 | Key32 | 0.007326 | 178 | 0.1222 | 1336.8 |
| 1461 | Shift32 | 0.088204 | 148 | 0.2113 | 1336.8 |
| 1461 | Near | 0.088773 | 146 | 0.2130 | 1325.7 |
| 1462 | Full | 0.000000 | 192 | 0.0000 | 4595.7 |
| 1462 | Base | 0.077090 | 144 | 0.2536 | 1267.7 |
| 1462 | Key4 | 0.011075 | 167 | 0.1797 | 1275.9 |
| 1462 | Shift4 | 0.077076 | 145 | 0.2526 | 1275.9 |
| 1462 | Key16 | 0.008606 | 170 | 0.1594 | 1301.2 |
| 1462 | Key32 | 0.007702 | 170 | 0.1477 | 1337.2 |
| 1462 | Shift32 | 0.068976 | 147 | 0.2434 | 1337.2 |
| 1462 | Near | 0.076694 | 146 | 0.2487 | 1325.7 |

### Matched comparisons

Each story contributes the average divergence over both prefixes.
Compute 95% percentile intervals over 5,000 paired whole-story
draws with seed 239. The table gives the **decrease** in divergence
in bits, relative to each comparator.

| Start | Key4 vs Base | Key4 vs Shift4 |
|---|---|---|
| 1461 | 0.06940 [0.04238, 0.10064] | 0.06934 [0.04230, 0.10053] |
| 1462 | 0.06602 [0.04062, 0.09441] | 0.06600 [0.04059, 0.09432] |

All four decreases exceeded the 20% relative threshold and had
positive lower bounds. Additional search decreased the mean
divergence further. The most likely byte agreed with the teacher
on 178 and 170 queries for Key32, compared with 179 and 170 for
Key16. A closer distribution need not change the top choice.

## Limits and reproduction

The 96 stories are selected for unusually long gaps and the
queries occur before names. The same archive is available in
memory on both sides. Performance on unselected queries, latency,
storage efficiency and correctness on the task remain separate
questions. No new training or exam data were used.

All 104 stories including eight pilots hid every earlier spelling
byte from direct access. Minimum pilot Base divergence was 0.0919.
Full and Base native logits matched within 2.39e−5, independent
FP64 attention within 1.97e−7. Suffix edits had zero effect while
an edit to the last visible input changed logits by at least
9.21 at their maximum on both starts. Matched search costs held
on every query. Reloading the models and independently computing
divergence through entropy differences gave the same decisions.
The CPU recount, four dedicated tests and shared suites passed.

Use the [Makefile](Makefile), F146 cache and archives F157, F235
and F236. Include the F235 failed setup, Dense audit and binary
streams. Set CACHE and run from this directory.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

After passing the [registered gates](../tasks/00227-path-fidelity.json)
use the same shell and output folder.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
