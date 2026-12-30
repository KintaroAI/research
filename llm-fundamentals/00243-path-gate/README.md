# F243 · Can a head tell when to search?

**Negative on the joint target** · [Plan](../tasks/00231-path-gate.md)
· [Code](../dev/path_gate.py) · [Tests](../dev/test_path_gate.py)
· [Audit](../dev/audit243.py) · Source `b10ea556` · `exp/00243`
· [Verified records](/home/user/data/research/llm-fundamentals/exp_00243/001_gate/verified.json)

**Opening paths in about 10% of eligible head queries on ordinary
text kept 91% and 81% of the name gain.** Peak opened about 21%
on name queries. On ordinary text it kept only 42% and 34% of the
improvement in distribution fidelity, missing the 50% goal. Both
starts cleared the budget, spelling and ordinary loss criteria.

## Mechanism

Each head in layer four compares the strongest pooled key
with the whole Recent cover. Compute the largest pooled dot
product after scaling by the square root of head width. Subtract
the log normalizer of attention over all the visible entries.
Only that normalizer counts how many bytes each mean represents.
Open four paths as in [F236](../00236-forest-paths/README.md)
when the resulting score exceeds the head's fixed threshold.
Keep the cheaper Recent read otherwise. An empty pooled set
never triggers a search.

Set per-head thresholds at the 90th percentile on the first 16
separate 8,192-byte validation passages. Mask out rows with
no pooled keys. Run frozen F157 at each start in FP32 on the
RTX 3090. Keep Recent in the first three layers. The gate has
no target, name, future byte or quota information. Combine the
resulting heads before the last attention output projection.
Full uses every legal key in the fourth layer over those same
states. Full supplies a distribution reference. It can also
choose the wrong spelling.

Rotate moves each selected head by two at the same position.
It matches the number of branches opened. The depths of those
branches can differ. Mass triggers on total pooled attention.
Entropy looks at uncertainty in the initial next-byte prediction,
opening all four heads together. Peak5 and Peak25 change the
nominal budget to 5% and 25%.

## Measured budget and quality

Score all 1,696 answer queries across the four versions of 128
[F228](../00228-fold-scatter/README.md) far stories. A win
requires both full spellings to be preferred in their matching
contexts. Separately sample one offset per group of 16 bytes
on report passages 256–287. The offset for group g and row r
is (11r + 3g + 5) modulo 16. Exclude the two samples without
a following byte. Average loss and divergence within each
passage and then across the 32 passages, 16,382 queries in total.

Shares count eligible head queries separately for text and names.
Dots are extra live key scores per head, averaged over all sampled
queries including the early positions. JS measures the distance
to the full final read in thousandths of a bit. The reference
can increase the cost of predicting actual bytes.

| Start | Read | Text share | Name share | Dots text | Dots names | Pairs | Bits/byte | JS × 1,000 |
|---|---|---|---|---|---|---|---|---|
| 1461 | Base | 0.00% | 0.00% | 0.00 | 0.00 | 85 | 0.787309 | 1.3985 |
| 1461 | Key4 | 100.00% | 100.00% | 14.68 | 16.32 | 108 | 0.787654 | 1.1588 |
| 1461 | Peak | 9.96% | 20.70% | 0.94 | 1.99 | 106 | 0.787073 | 1.2977 |
| 1461 | Rotate | 9.96% | 20.70% | 0.98 | 2.05 | 89 | 0.787269 | 1.3763 |
| 1461 | Mass | 10.16% | 31.32% | 1.55 | 4.34 | 100 | 0.787085 | 1.3525 |
| 1461 | Entropy | 10.47% | 14.03% | 1.55 | 2.43 | 92 | 0.787385 | 1.3556 |
| 1461 | Peak5 | 4.87% | 13.38% | 0.45 | 1.24 | 102 | 0.787196 | 1.3261 |
| 1461 | Peak25 | 24.61% | 37.69% | 2.48 | 3.93 | 108 | 0.787349 | 1.2670 |
| 1461 | Full | — | — | — | — | 102 | 0.789913 | 0.0000 |
| 1462 | Base | 0.00% | 0.00% | 0.00 | 0.00 | 87 | 0.786196 | 1.6996 |
| 1462 | Key4 | 100.00% | 100.00% | 15.03 | 16.91 | 108 | 0.786252 | 1.4257 |
| 1462 | Peak | 10.13% | 21.37% | 0.99 | 2.10 | 104 | 0.786018 | 1.6059 |
| 1462 | Rotate | 10.13% | 21.37% | 1.02 | 2.22 | 94 | 0.786132 | 1.6775 |
| 1462 | Mass | 9.99% | 28.04% | 1.63 | 4.05 | 99 | 0.785946 | 1.6296 |
| 1462 | Entropy | 10.44% | 13.86% | 1.55 | 2.39 | 90 | 0.786252 | 1.6393 |
| 1462 | Peak5 | 4.88% | 14.62% | 0.46 | 1.41 | 102 | 0.785889 | 1.6240 |
| 1462 | Peak25 | 25.18% | 36.95% | 2.67 | 4.03 | 107 | 0.786206 | 1.5745 |
| 1462 | Full | — | — | — | — | 107 | 0.790631 | 0.0000 |

Peak rescued 21 pairs and lost zero from the first Base. On the
second it rescued 18 and lost one. Net gains in percentage points
were 16.41 [10.16, 23.44] and 13.28 [7.03, 19.53].
In ordinary text the drop in JS versus Rotate was 0.0786
[0.0409, 0.1255] and 0.0716 [0.0305, 0.1244] thousandths
of a bit. These are paired 95% intervals over 5,000 whole-story
or whole-passage resamples with NumPy seed 243. They describe
these probes, with no adjustment for the secondary arms.

## Checks and limits

Calibrated gates matched independently sorted thresholds.
CPU features differed by at most 2 × 10⁻¹⁴. Editing the unseen
suffix had no effect. Editing the current byte changed logits
by at least 12.8 in maximum absolute difference. Native pilot
reads matched to 0.000035. Both primary endpoints and Full
reproduced all F236 decisions and scores within 0.001 bits.
A fresh process reproduced costs and agreement and checked losses,
JS and spelling scores against CPU reductions to 0.000001.
All four unit tests and both shared suites passed.

At least one head searched at 21.3% and 22.6% of all sampled
text positions under Peak. Opening on 10% of head queries does
not translate to a tenfold speedup. Each head still needs the
initial read. This evaluation computes both options before
selection. It cannot time the savings of skipping a device read.
[F240](../00240-path-prefill/README.md) measures always opening
on every eligible query. Prompt reuse and two frozen models
limit conclusions. No training or closed exam.

## Reproduce

Use the topic environment, [archives](Makefile), original
TinyStories inputs and verified F146 cache on the RTX 3090.
Set CACHE to its absolute location. From this directory run

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

After the [setup checks](../tasks/00231-path-gate.json) pass, run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
