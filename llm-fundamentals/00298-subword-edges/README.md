# F298 · What happens when every node uses the same 96-byte code?

**Complete · Missed fidelity and retention targets**
· [Plan](../tasks/00286-subword-edges.md)
· [Model](../dev/edge_tree.py) · [Training](../dev/subword_edges.py)
· [Tests](../dev/test_subword_edges.py) · [Audit](../dev/audit298.py)
· Source `5bc077dc` · `exp/00298`
· [Results](/home/user/data/research/llm-fundamentals/exp_00298/001_edges/verified.json)

**Keep high precision between levels if the goal is to recover
the words.** At the same stored root size, using short messages
on the way up cost 14.96 points. Using them on the way down too
cost another 10.29. All 2,048 final codes were different in every
condition. A diverse vocabulary can still lose detail.

## Three paths, one stored record

Use [F280 Hybrid](../00280-subword-trits/README.md)'s fixed
alternation of one bit and two bits over 512 coordinates. Start
Up and Both independently from [F263 Mean](../00263-subword-recursion/README.md),
matching F280's 40,000 updates on 32 blocks of 64 subwords and
its 4090. Use straight-through gradients. Test the archived F280
weights with and without extra rounding before fitting. At
evaluation, throw away the source and all lower levels. Only
the 96-byte root reaches the decoder. A 14-bit copy costs 112 bytes.

| Path | Existing F280 weights | Trained for this path | Bits per ID ↓ | Exact groups of 8 | Exact / 2,048 |
|---|---:|---:|---:|---:|---:|
| Root only | 85.45% | 85.45% | 0.880 | 37.82% | 6 |
| Up, all four writes | 28.56% | 70.49% | 1.814 | 14.95% | 0 |
| Both, plus three expansions | 12.12% | 60.20% | 2.556 | 7.47% | 0 |

Both gained 48.07 points from training for its own channel.
Relative to Root it lost 25.25 points, 95% interval [24.93, 25.57].
Relative to Up it lost 10.29 [9.98, 10.59]. Use 5,000 paired
resamples of passages. These comparisons involve one training
seed per path. The frozen interventions isolate the immediate
change in format. The trained paths also change what is learned.

## Where the cost appears

Open the true stored message at the indicated size. For the
last column, instead start from one 64-ID root and compare
its predicted child bytes against the true writes at that level.

| Subwords | Up read | Both read | Both bit errors from 64 |
|---:|---:|---:|---:|
| 8 | 98.84% | 98.47% | 33.64% |
| 16 | 98.25% | 96.76% | 29.14% |
| 32 | 92.37% | 85.23% | 21.95% |
| 64 | 70.49% | 60.20% | — |

Both reproduced zero complete child packets at each lower level.
Switching one of its two root slots to another passage left 30.64%
or 30.79% token accuracy, switching both left 1.52%.
The donor and diversity gates passed. The 80% accuracy target
and five-point tolerance against Root failed. Using 96-byte
intermediate packets reduces message traffic. Keeping all 15
messages would cost 1,440 bytes per passage before metadata.

## Reproduce

Use [listed inputs](Makefile). Five tests, frozen path replay,
physical serialization and gradient checks, checkpoint replay,
independent CPU recount and both shared suites passed. The closed
exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00286-subword-edges.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
