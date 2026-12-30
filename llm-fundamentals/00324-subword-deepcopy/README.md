# F324 · Does unpredictable text help after five merges?

**Complete · Negative at 256** · [Plan](../tasks/00312-subword-deepcopy.md)
· [Model](../dev/subword_depth.py) · [Study](../dev/subword_deepcopy.py)
· [Tests](../dev/test_subword_deepcopy.py) · [Audit](../dev/audit324.py)
· Source `d466b40f` · `exp/00324`
· [Results](/home/user/data/research/llm-fundamentals/exp_00324/001_deepcopy/verified.json)

**Keeping unpredictable symbols in training protected short
messages and hurt long ones.** For 64 subwords, Random recovered
89.99% of spans intact against 51.76% for Plain. At 256, Plain
recovered 68.97% of tokens and Random 64.45%. Neither
recovered a single whole passage from a root.

## What one saved message buys

Start with [F314 Eight](../00314-subword-dose/README.md), already trained
to copy eight uniform substitutions per 64 subwords. Add two depth
embeddings initialized from the highest one. **Plain** continues on
natural text. **Random** continues the substitution practice in each
quarter of a 256-ID passage. It must reproduce the altered IDs exactly.
Both read the same 512 clean passages at test time.

An eight-ID leaf uses two 256-wide FP16 vectors. The same four-layer
Transformer repeatedly merges two messages into another of the same size.
A row saves **only** the indicated level, then generates every child it
needs. At 64 this means four messages per passage. At 256 it means just
one, still 1,024 bytes against 448 bytes for the packed original.
An exact span requires all IDs from one saved message to match.

| IDs | Start | Plain | Random | Random − Plain, points [95%] | Exact Start | Exact Plain | Exact Random | Spans |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 100.00% | 99.03% | 100.00% | +0.97 [+0.88, +1.07] | 16,383 | 15,257 | 16,382 | 16,384 |
| 16 | 100.00% | 99.02% | 100.00% | +0.97 [+0.88, +1.07] | 8,192 | 7,143 | 8,190 | 8,192 |
| 32 | 100.00% | 98.98% | 100.00% | +1.02 [+0.93, +1.11] | 4,094 | 3,170 | 4,091 | 4,096 |
| 64 | 99.80% | 98.50% | 99.80% | +1.30 [+1.20, +1.40] | 1,839 | 1,060 | 1,843 | 2,048 |
| 128 | 0.50% | 91.84% | 90.43% | −1.41 [−1.55, −1.28] | 0 | 2 | 0 | 1,024 |
| 256 | 0.38% | 68.97% | 64.45% | −4.52 [−4.71, −4.31] | 0 | 0 | 0 | 512 |

Intervals resample the 512 complete passages together 5,000 times.
At 64 Random fixed 800 of Plain’s broken spans and lost 17,
a gain of 38.23 points [35.79, 40.62]. At 256 it fixed 6,122
of Plain’s wrong IDs but lost 12,043. The primary requirement
was a two-point gain with a positive lower bound. Both the
95% retention check at 64 and the 30-point advantage over unrelated
messages at every level passed. Neither arm reached the separate
[F279](../00279-subword-depth/README.md) 90% root criterion.
F279 got 71.24% from a different initial checkpoint on the 3090.
Only Plain versus Random is a matched comparison.

### What if we save the children?

Count a passage only if **all 256** IDs match across its saved
messages. These are direct counts from the same 512 passages.

| Saved level | Bytes | Start | Plain | Random |
|---|---:|---:|---:|---:|
| One × 256 | 1,024 | 0 | 0 | 0 |
| Two × 128 | 2,048 | 0 | 0 | 0 |
| Four × 64 | 4,096 | 346 | 57 | **351** |
| Eight × 32 | 8,192 | 510 | 112 | **507** |

The two 128s recovered over 90% of tokens but never both halves
of one passage. For a reader needing the exact wording, the first
large improvement came from keeping four messages. The packed
literal text remains far smaller.

## Which details survive

The top 100 training IDs occupy 85,317 positions. The remaining
45,755 include both common and unusual words. For an additional
descriptive check, give each of the 3,930 distinct report IDs one
vote at its first occurrence. The denominator is smaller than the
one in F314 because the panels cover different text.

| IDs | Reader | Top 100 | Remaining | One vote | Both replaced | First replaced | Second replaced | Exact leaves | Whole | Bits per ID |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | Plain | 99.99% | 97.22% | 3,137 | 1.49% | 49.66% | 50.26% | 93.12% | 22.85% | 0.140 |
| 8 | Random | 100.00% | 100.00% | 3,930 | 1.48% | 50.61% | 50.74% | 99.99% | 99.61% | 0.004 |
| 64 | Plain | 99.99% | 95.73% | 2,899 | 1.48% | 50.02% | 49.97% | 89.75% | 11.13% | 0.216 |
| 64 | Random | 100.00% | 99.44% | 3,832 | 1.48% | 50.67% | 50.61% | 98.56% | 68.55% | 0.056 |
| 128 | Plain | 98.92% | 78.63% | 1,606 | 1.49% | 46.64% | 46.71% | 54.64% | 0.00% | 0.655 |
| 128 | Random | 98.74% | 74.93% | 1,483 | 1.50% | 45.91% | 46.01% | 47.85% | 0.00% | 0.703 |
| 256 | Plain | 84.38% | 40.23% | 571 | 1.61% | 35.28% | 35.32% | 11.61% | 0.00% | 2.170 |
| 256 | Random | 81.26% | 33.10% | 426 | 1.74% | 33.01% | 33.16% | 7.84% | 0.00% | 2.562 |

At 64 the starting reader got 3,850 first occurrences correct. Plain
gained 31 but lost 982. Random gained 59 and lost 77. At 256 Random
got only 426. Replacing both slots means using the unrelated message
half a panel away. Single replacements use its corresponding slot.
An exact leaf is an eight-ID block. Bits measure decoder uncertainty.
No correction file was sent. Displayed percentages round to two
places. Random still missed two positions at eight IDs.

## Controls and limits

Both fits used [F279's schedule](../tasks/00267-subword-depth.md).
Each update included eight full passages at 128 and 256 and two
different rows for each shorter read. Both optimized six text losses
and a penalty for mismatched immediate child packets. Random alters
exposure to less frequent IDs, context and predictability together.
At every post-update validation checkpoint Plain led at 256 while
Random led at 64. The same open examples and a single start limit
generalization.

All 512 roots were distinct in both fits. The strongest single-packet
shortcut retained one 128 half and filled the rest with the most
common training ID, averaging over which half was saved. Plain beat
this by 19.51 points [19.16, 19.86] and Random by 15.70 [15.36, 16.03].
Quarter averages covered 68.84–69.06% for Plain and 64.12–64.90%
for Random. Individual positions varied from 33.79% to 90.82%
and from 29.30% to 91.80%.

| Generated from 256 | 128 | 64 | 32 | 16 | 8 |
|---|---:|---:|---:|---:|---:|
| Plain cosine with original | .956 | .867 | .600 | .363 | .445 |
| Random cosine with original | .953 | .872 | .674 | .445 | .425 |

At the last step the generated leaf was closer to its own packet
than its sibling 99.63% and 99.47% of the time. Random had *higher*
similarity in the middle despite poorer text recovery. A useful next
check is to [train the longer paths](../tasks/00323-subword-multistep.md)
and keep actual text recovery as the decision.

## Reproduce

Use the [Makefile](Makefile) with [F257](../00257-subword-corpus/README.md),
F279 and F314 on the RTX 4090. The setup records NumPy 2.4.2 and
PyTorch 2.10.0+cu128. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00312-subword-deepcopy.json). Before
training, replay on the 512 overlapping F314 spans reproduced every
packet and choice at 64, scoring 32,718 of 32,768 correct against a
99% floor. Source erasure, subtree isolation, sibling order, wrong
messages, FP16 edges, gradients and optimizer reset passed. The first
unit-test pass exposed a difference in NumPy's bounded uint16 samples
when drawn in chunks. The auditor now draws them in one call. An
independent reconstruction matched all 480,000 passage starts,
15,360,000 replacement draws and 15,358,437 actual changes.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Random and Plain completed 60,000 updates in 1,301 and 1,336
seconds respectively. Other work overlapped. Five tests, the initial
shared suite, replay of both final validation endpoints, independent CPU recount and
paired intervals passed. Fresh inference reproduced all packet bytes
and choices. The two bits reductions differed by at most 1.43 × 10⁻¹⁴.
