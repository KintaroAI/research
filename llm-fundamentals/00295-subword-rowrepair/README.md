# F295 · Does the original word table restore the lost vocabulary?

**Complete · Negative** · [Plan](../tasks/00283-subword-rowrepair.md)
· [Intervention](../dev/subword_rowrepair.py) · [Measures](../dev/rowrepair_panel.py)
· [Tests](../dev/test_subword_rowrepair.py) · [Audit](../dev/audit295.py)
· Source `7e0213a3` · `exp/00295`
· [Data](/home/user/data/research/llm-fundamentals/exp_00295/001_rowrepair/verified.json)

**Restoring F259's word table inside the F263 Mean reader recovered
zero of the 870 natural regressions and broke 4,348 previously
correct IDs.** Restoring only the input lengths helped 22, but
broke 68 others. Neither intervention repaired Kate. No tested
condition met the protection criteria.

## What changed

[F292](../00292-subword-integrity/README.md) found systematic loss
of subwords even when reading short packets. Lost embedding rows
had moved and grown. With all learning off, replace the entire
10,000-row text table at input, output or both. Keep hidden layers,
merges, descent, position queries and every non-text row fixed.
Output-only substitutions read the same packet bytes. Changes at
input require re-encoding.

* **Current** uses the terminal F263 table at both interfaces.
* **Old** restores both direction and magnitude from F259.
* **Norm** restores the earlier row lengths with current directions.
* **Direction** restores earlier directions with current lengths.

The first two accuracy columns give each eligible subword one vote
at its first natural occurrence in the original pool (5,239 IDs)
or in other blocks (5,014 IDs). Both are open, from the same split,
and can share stories. Fixed counts previously regressed first
occurrences that the intervention restored. Damaged counts all
previously correct primary first occurrences it spoiled. Report
columns use normal token frequencies on 2,048 passages of 64 IDs.
Root starts from two FP16 vectors and descends three times.

## Mean · Primary intervention Old both

| Replacement | First | New positions | Fixed | Damaged | Report leaf | Report root | Exact 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 83.15% | 85.88% | 0 | 0 | 99.30% | 98.27% | 49.61% |
| Old input | 0.00% | 0.00% | 0 | 4356 | 1.01% | 0.24% | 0.00% |
| Old output | 13.93% | 14.36% | 0 | 3626 | 64.27% | 56.77% | 0.00% |
| Old both | 0.15% | 0.20% | 0 | 4348 | 3.70% | 0.39% | 0.00% |
| Norm input | 82.27% | 85.46% | 22 | 68 | 99.24% | 98.19% | 49.76% |
| Norm output | 81.41% | 84.12% | 1 | 92 | 99.26% | 98.07% | 45.36% |
| Norm both | 81.01% | 84.02% | 6 | 118 | 99.22% | 97.99% | 44.63% |
| Direction input | 0.00% | 0.04% | 0 | 4356 | 0.97% | 0.25% | 0.00% |
| Direction output | 12.64% | 13.40% | 1 | 3695 | 65.64% | 57.99% | 0.00% |
| Direction both | 0.17% | 0.22% | 0 | 4347 | 3.98% | 0.35% | 0.00% |

The old input table changed even common words. In “Once upon a time,
in a small” the original opening word became “in” under the full
rollback. On the separate positions Norm input fixed 17 and damaged
38. The small improvement in complete report passages for that
variant came with worse accuracy on both marker sets.

## Vector · Secondary comparison

| Replacement | First | New positions | Fixed | Damaged | Report leaf | Report root | Exact 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 78.28% | 81.45% | 0 | 0 | 99.20% | 95.36% | 14.89% |
| Old input | 0.73% | 0.86% | 0 | 4063 | 10.86% | 10.05% | 0.00% |
| Old output | 10.82% | 11.67% | 1 | 3535 | 62.38% | 52.06% | 0.00% |
| Old both | 8.17% | 9.15% | 0 | 3673 | 51.60% | 19.94% | 0.00% |
| Norm input | 77.29% | 80.18% | 14 | 66 | 99.15% | 95.21% | 14.50% |
| Norm output | 76.92% | 80.00% | 2 | 73 | 99.14% | 95.10% | 12.70% |
| Norm both | 76.06% | 78.96% | 6 | 122 | 99.12% | 94.93% | 12.26% |
| Direction input | 0.71% | 0.92% | 0 | 4064 | 10.86% | 10.05% | 0.00% |
| Direction output | 8.91% | 9.43% | 0 | 3634 | 63.27% | 52.15% | 0.00% |
| Direction both | 3.95% | 4.29% | 1 | 3895 | 45.59% | 19.10% | 0.00% |

No input, output or combined substitute read even one of the 19
space-prefixed Kate or three plain Kate occurrences at the leaf.
There is no general rescue here. A length change can cross a decision
boundary, but the much larger damage from changing directions
suggests reliance on the current interface. We cannot locate where
each lost word was forgotten from these interventions alone. A
separate [prevention study](../00296-subword-prevention/README.md)
protects the table throughout learning or changes the training mix.

## Reproduce

Use [Makefile](Makefile) with F257, F259, F263 and F292 on a 3090
with PyTorch 2.10.0+cu128 and NumPy 2.4.2. No new training.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00283-subword-rowrepair.json).
The unchanged report choices agreed with the original 4090 leaf
and root at 99.94% and 99.74% for Mean, 99.95% and 99.38% for
Vector. Within-card F292 markers matched exactly.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Four tests, both shared suites, fresh replay, permutation and
packet controls and CPU recount passed. The closed exam stayed sealed.
