# F00049 · Cautious branches

**Complete · 2026-12-27** · [Plan](../tasks/00036-cautious-branches.md) · [Code](../dev/cautious.py) · [Makefile](Makefile)

**One tree of local counts beat both neural memory systems on all twelve streams.**
Keeping the shorter prediction influential reduced held-out loss by 0.643 bits
per character for Shakespeare and 0.204 for TinyStories. After learning stories,
the new tree still lost 0.075 on Shakespeare. A frozen test on different text
is the next check.

[Move the parent weight on a real example](/home/user/data/research/llm-fundamentals/exp_00049/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00049/summary.json)

## One change

Keep all 38,836,401 bytes of count arrays from [F00048](../00048-suffix-tree/README.md).
At each length from zero through eight, a branch has seen T examples with D
distinct answers. C examples gave the character being scored. The branch
receives its shorter parent's prediction p. The first parent is uniform.

| Rule | Probability | Parent share with one example |
|---|---|---:|
| Original | `(C + D p)/(T + D)` | 50% |
| Cautious | `(C + 8 D p)/(T + 8 D)` | 88.89% |

An empty branch passes the parent prediction through. The new rule keeps
about 39% of the parent's influence through eight successive singletons.
The original keeps 0.39%. This matters when neighboring levels count the
same event. Both rules combine local distributions along one path. There
is no neural predictor, running domain estimate or learned choice of depth
in the tree. The factor was selected after seeing F00048's failure. It was
the only revised value tested in this study.

## Before and after learning stories

Each source contributes 786,425 training positions once and 65,529 test
positions. S is normalized Shakespeare and G is GPT-4 TinyStories. Lower
bits per character are better. The original and cautious columns use all
eight characters. Last column counts each training example four times with
the cautious rule, matching how often the neural banks saw the material.

| Training | Probe | Original | Cautious | Cautious four-letter | Cautious four passes |
|---|---|---:|---:|---:|---:|
| S | S | 2.9197 | 2.2885 | 2.3948 | 2.6081 |
| S | G | 3.1824 | 2.4314 | 2.4274 | 2.8220 |
| S then G | S | 3.0063 | 2.3635 | 2.4582 | 2.6984 |
| S then G | G | 1.6088 | 1.4050 | 1.7199 | 1.4949 |

The final mean was 1.8843, passing the 2.2419 early stop. S improved by
more than the required 0.10 and G improved within its 0.05 guard.
Repeated exposures sharpen this rule as if they were independent samples,
which hurt both. Adding G still costs 0.0750 on S because the same endings
now have different conditional counts. Every earlier count survives.

## Frozen mixed streams

[F00046](../00046-endings-in-context/README.md) and
[F00047](../00047-unbroken-passages/README.md) combine the final bank of
20,000 private networks with either its earlier snapshot (Pair) or pooled
four-letter counts (Hybrid). Both update the mixture using earlier errors.
Here all three methods see identical input on every test. Each row has
131,064 targets, including interruptions. Both means shuffled chunks and
visits. Chunks retains only the shuffle of 128-character chunks. Ordered
keeps each source in order. The source changes at the same times.

| Visit scale | Start | Cuts | Cautious | Pair | Hybrid | Gain vs better |
|---:|---|---|---:|---:|---:|---:|
| 512 | S | both | 2.0793 | 2.1779 | 2.1792 | 0.0986 |
| 512 | S | chunks | 2.0622 | 2.1614 | 2.1632 | 0.0992 |
| 512 | S | ordered | 1.9047 | 2.0009 | 2.0245 | 0.0962 |
| 512 | G | both | 2.0835 | 2.1813 | 2.1820 | 0.0978 |
| 512 | G | chunks | 2.0625 | 2.1586 | 2.1622 | 0.0961 |
| 512 | G | ordered | 1.9043 | 2.0000 | 2.0244 | 0.0957 |
| 64 | S | both | 2.3423 | 2.4554 | 2.4106 | 0.0683 |
| 64 | S | chunks | 2.1964 | 2.3008 | 2.2774 | 0.0810 |
| 64 | S | ordered | 2.0403 | 2.1443 | 2.1494 | 0.1040 |
| 64 | G | both | 2.3465 | 2.4533 | 2.4123 | 0.0659 |
| 64 | G | chunks | 2.1929 | 2.3012 | 2.2804 | 0.0875 |
| 64 | G | ordered | 2.0402 | 2.1466 | 2.1486 | 0.1064 |

Both long ordered comparisons cleared 0.02. Even the smallest gain anywhere
was 0.06586. Tree eight also beat the four-level version and the flat
eight-character baseline on every stream. All twelve rows rearrange two
open texts. They are dependent measurements. The banks used independent
3,931-parameter feed-forward networks and four training passes per source.
This comparison covers character prediction with eight characters of
history. It says little about long-term reasoning or freely generated text.

## Verification

Run `make test run verify page OUT=/tmp/cautious49` in this directory with
F00042 and F00046–48 archives. The 18 tests and complete CPU repeat passed.
Original parameters, counts and scores matched the earlier arrays exactly,
including the four-pass flat count baseline for every mixed position.
A [separate string-based calculation](../dev/check_suffix_tree.py) verified
the full distribution at 128 contexts per source and all six estimators.
The worst loss discrepancy was below 1.5 × 10⁻¹⁴ bits.
