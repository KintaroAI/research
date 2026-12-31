# F529 · A learned parent kept 41 more clues in the tree

**Residual passed. Weight missed.** [Plan](../tasks/00517-recsa-branch.md) ·
[Checks](../tasks/00517-recsa-branch.json) ·
[Merge](../dev/recsa_merger.py) · [Runner](../dev/recsa_branch.py) ·
[Tests](../dev/test_recsa_branch.py) · [CPU audit](../dev/audit529.py) ·
[Verified scores](/home/user/data/research/llm-fundamentals/exp_00529/001_branch/verified.json)
· Source `9f25e20f` · Tag `exp/00529`

**Keep the same leaves, tree, query, beam width and final comparison.
Change only the vector a parent sends up the tree.** A shared correction
raised retrieval among eight finalists from 199 to 240 of 384. The
best single result improved from 126 to 143. Merely learning how much
to weight the two children gained five shortlist hits and broke even
on first choices.

## What changed inside the tree?

[F520](../00520-recsa-mining/README.md)'s Hard locator represents each
eligible name by 128 values from the 24 subwords before and 24 after it.
Identifying names are masked. Each question uses the last 32 visible IDs.
Group splits keys at the median along a direction between two distant
examples. At each level the query scores at most 16 children and keeps
eight. A discarded branch can contain an excellent match.

For child messages X and Y with unit directions u and v, assign X
the sigmoid of a learned linear score on u − v plus the log ratio
of child counts. Combine X and Y with that weight and its complement
to get M. **Weight** sends M. **Residual** also reads the unit direction
of M and the absolute difference between u and v, scaled by 11 and 8.
A 256 → 128 → 128 network with GELU returns a correction, multiplied
by 0.1 times the length of M before adding it to M. Both start at
the count-weighted mean. All internal levels share one model.
Normalize when scoring and retain original leaf vectors exactly.

Train on 1,024 banks of 128 matched mentions and 384 distractors
from open training text. Use the query to predict which branch contains
its earlier mention at each of eight levels. Both arms see the same
4,096 minibatches of four banks. Cross entropy on 32 reserved banks
in natural logarithms follows.

| Merger | Initial | 512 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|
| Weight, 128 parameters | 1.9392 | 1.9240 | 1.9184 | 1.9173 |
| Residual, 49,536 parameters | 1.9392 | 1.7102 | 1.6842 | 1.6792 |

## Which clues survived?

Use all 384 previously opened 16K interrupted stories from F520.
A hit requires the same aligned group of eight as the earlier name.
Exact counts the precise earlier position. Scan leaf counts the
exhaustive cosine winner surviving among the tree's eight finalists.

| Parent | Among eight | First | Exact | Scan leaf | Vector scores |
|---|---:|---:|---:|---:|---:|
| Mean | 199 | 126 | 107 | 262 | 46,157 |
| Weight | 204 | 126 | 108 | 265 | 46,183 |
| Residual | **240** | **143** | **124** | **298** | **46,149** |
| Residual swapped between siblings | 48 | 34 | 25 | 51 | 45,984 |
| Full scan, F520 | 267 | 157 | — | 384 | 245,130 |

Residual gained 49 shortlists and lost eight, giving **+41 [27, 56]**
against Mean. It gained 21 first choices and lost four, or **+17
[8, 27]**. Weight's changes were +5 [−3, 13] and zero [−6, 6].
Intervals resample 384 stories together 5,000 times, seed 5292.
Exchanging the internal vectors between siblings, keeping leaf scores
intact, destroyed most of the benefit.

Of the 143 first choices, 113 also had a correct answer in the earlier
supplied-address reader test, compared with 98 for Mean. This overlap
does not measure actual reader accuracy.

## Costs, limits and reproduction

Residual used 18.83% of full-scan comparisons. That ratio excludes
training, key creation and building the tree. The 3090 took 57.3
and 88.1 seconds for Weight and Residual fitting. On one CPU
thread the existing implementation took 3.32 seconds to construct
partitions and mean vectors across all 384 banks. Computing the
additional messages from these trees took 1.36 and 2.60 seconds.
Both representations use the same number of slots, including
391,936 internal rows across the separate banks. Stored as FP64,
those rows total 382.75 MiB. The code constructs one tree at a time.
These single measurements with other work running give no latency
or streaming guarantee. The locator and panel were reused. There
was one training seed and no closed evaluation.

With F257, F441 and F520 present and a fresh OUT, run
`make test preflight`, then `make run verify` after admission.
All original mean paths, search costs and full-scan lists matched.
All 32 planted self queries passed. Initial averaging on complete
and ragged trees, exchanged child order, immutable leaves, a real
gradient step and the frozen locator checks passed. A fresh process
replayed the six checkpoints and all comparisons. A separate CPU
implementation reconstructed the messages, searches, training
membership, intervals and outcomes. Both development suites passed.
