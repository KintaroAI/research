# F300 · Can opening the root rescue a relation in the wrong place?

**Complete · Position transfer improved, overall screen failed**
· [Plan](../tasks/00288-subword-unfold.md)
· [Scores](../dev/unfold_role.py) · [Study](../dev/subword_unfold.py)
· [Tests](../dev/test_subword_unfold.py) · [Audit](../dev/audit300.py)
· Sources `3b28d895`, `33658343` · `exp/00300`
· [Results](/home/user/data/research/llm-fundamentals/exp_00300/001_unfold/verified.json)

**Opening one F263 root raised accuracy at the two unfamiliar
locations from 50.23% to 68.49%. Accuracy at the two familiar
locations fell from about 88% to 68%.** The overall result was
almost unchanged. Four real child packets did much better at a
higher storage cost.

## Where did the event happen?

Reuse [F297](../00297-subword-roleprobe/README.md)'s supervised
comparison on held-out actors. No further examples or changes to
the Transformer. Each 16-ID query and 64-ID passage describes a
transfer. Rank the correct event against the same words with the
giver and receiver exchanged, in both directions. Direct used
full passages in fitting, with the event only in locations 1 and 3.
All other methods use the existing readout fitted on isolated events.

From **one** 1,024-byte root, expand two levels, score all four
16-ID children and average. Expanded receives neither the original
child nor its position. Retyped decodes all the way to text, then
encodes the four predicted spans. Located uses the true position
of the predicted child. Stored keeps the four original messages
for 4,096 bytes. Isolated supplies the actual event message.
Transfer applies the local readout directly to a full root.

| Comparison | Both ways | Query to story | Story to query | Location 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 68.97 | 73.78 | 64.16 | 87.34 | 49.80 | 88.09 | 50.65 |
| Transfer | 50.40 | 50.72 | 50.08 | 50.16 | 50.39 | 50.94 | 50.10 |
| Expanded | 68.46 | 79.82 | 57.10 | 68.26 | 68.36 | 68.59 | 68.62 |
| Retyped | 74.58 | 89.14 | 60.03 | 73.67 | 73.63 | 75.65 | 75.39 |
| Located | 73.61 | 79.88 | 67.33 | 73.44 | 74.02 | 73.67 | 73.31 |
| Stored | 86.04 | 97.40 | 74.67 | 85.74 | 86.13 | 86.13 | 86.13 |
| Isolated | 97.00 | 97.40 | 96.60 | 96.97 | 97.01 | 97.01 | 97.01 |

All entries are percentages. Chance is 50%. The 95% composition
interval for Expanded minus Direct was −10.39 to +9.46 points
overall and +5.65 to +30.68 at held locations. The mean advantage
of Retyped over Expanded was inconclusive. Expanded missed the
80% primary criterion. Both directions beat chance and it passed
the narrower held-position check.

## Why there are two directions

The same three background sentences accompany every alternative.
When a single query scores the four stored child sets, the
background contributions cancel. With a fixed story and competing
queries, each query can react differently to the very same
background. The true event alone reached 96.60% in that direction.
Adding three real background messages cut that to 74.67%.

The predicted event child averaged **0.936 cosine** with its real
counterpart. Only 3.74% of complete events and 85.06% of event
tokens survived text decoding. Small differences in a latent can
matter for a relation. This is a supervised synthetic test on
familiar grammar with twelve lexical rows and eight actor pairs.
Do not extrapolate the 12,288 dependent decisions to natural stories.

## Reproduce

Use [archived inputs](Makefile) and the 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00288-subword-unfold.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The first preflight used 128 children in the 64-ID call.
All 12,288 packet rows differed from the standalone 32-row call,
despite cosine of at least 0.999988. Restoring the original 16-ID
batch geometry reproduced the F285 keys exactly. The primary
64-ID packet path was unchanged. Three tests, replay of every
fit, independent CPU scoring and both shared suites passed.
