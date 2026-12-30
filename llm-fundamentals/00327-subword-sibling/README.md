# F327 · Predicting a hidden branch while copying

**Complete · Local prediction succeeded, cross-word search failed** · [Plan](../tasks/00315-subword-sibling.md) · [Requirements](../tasks/00315-subword-sibling.json) · [Runner](../dev/subword_sibling.py) · [Objective](../dev/sibling_tree.py) · [Probes](../dev/sibling_probe.py) · [Tests](../dev/test_subword_sibling.py) · [Independent CPU recount](../dev/audit327.py)

**The tree found the missing sibling among eight choices 39.49% of the
time.** A displaced target gave 12.59%. It restored 94.14% of complete
64-subword passages from new messages. Yet its search key picked a
related word just 12.63% of the time, against 12.5% at chance.

## Two jobs on the same tree

Continue [F314 Eight](../00314-subword-dose/README.md). Each update
takes 32 blocks of 64 TinyStories subwords. Replace eight random IDs
per block and reconstruct that altered text at four depths. In a second,
clean view encode each span of 16 independently. Predict each sibling
from its mate's key and a direction flag. Left predicts right and vice
versa. Neither the missing child nor the parent enters the visible path.
Following [I-JEPA](https://arxiv.org/pdf/2301.08243), predict a
representation. Here the target encoder sees just the missing text. It
moves 0.004 of the remaining distance toward the live tree after each
update. Standardize targets across the batch, normalize each row and
train with one minus cosine plus reconstruction.

Use the same starting weights, 8,192 updates, learning rates and
16,777,216 source IDs. Copy gives the predictive term zero weight.
Shift uses a target from another 64-ID record in the batch. Sibling
uses the real mate. Training took about 381, 392 and 392 seconds
respectively on a shared 3090 including validation.

| Model | Find mate in eight | Related word in eight | After noun edit | Raw packet lookup | Key effective dimension |
|---|---:|---:|---:|---:|---:|
| Start | 12.48% | 12.50% | 13.02% | 12.24% | 25.0 |
| Copy | 12.46% | 12.50% | 13.02% | 11.33% | 24.2 |
| Shift | 12.59% | 11.46% | 11.46% | 11.33% | 15.7 |
| Sibling | **39.49%** | 12.63% | 12.76% | 12.50% | 6.9 |

Sibling gained 26.90 points [25.73, 28.06] over Shift on the
held-out forecast. This uses standardized teacher targets grouped
by position. Recognizing a plausible continuation could exploit
syntax or punctuation. In [F313](../00313-subword-filtered/README.md)
the 128-coordinate search key from a saved 16-ID message gained just
0.13 points [−3.26, 3.39] over Copy. Requiring exact return gave the
same scores. All 768 Sibling keys were unique, but variation concentrated
in few directions by the participation ratio of the covariance eigenvalues.
The earlier [word counts](../00315-subword-countwords/README.md) gave
27.86% using a different training sample.

## Fresh and old messages

| Reader | Fresh token | Fresh whole passage | Old token | Old whole passage |
|---|---:|---:|---:|---:|
| Start | 99.78% | 89.36% | 99.80% | 90.19% |
| Copy | 99.92% | **95.70%** | 24.32% | 0% |
| Shift | 99.91% | 95.36% | 25.02% | 0% |
| Sibling | 99.89% | 94.14% | 28.37% | 0% |

On 2,048 passages Sibling cost 1.56 points [0.78, 2.34] against
Copy, within the five-point allowance. Each root stores two vectors of
256 FP16 values (1,024 bytes), larger than the original 64 IDs.
Old means the same text stored by F314 on the 4090. Copy alone also
lost compatibility. Swapping unrelated packets gave 1.38% matching IDs.
See [F289](../00289-subword-preserve/README.md) for old-format practice.

Paired 95% intervals use 5,000 resamples by passage, forecast group or
whole gallery within orientation. One starting model, repeated open
categories and a single corpus. [F332](../00332-subword-align/README.md)
compares alternative neighbors directly and isolates the contribution
of adding teacher prediction.

## Reproduction

Code `a8190cbb` · tag `exp/00327` · [Scores](/home/user/data/research/llm-fundamentals/exp_00327/001_sibling/verified.json).
Use the existing Python environment, F257/F313/F314 archives and a 3090.
The live tree and teacher have 6,768,384 parameters each, with 14,031,232
total including the projection and predictor.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json against the requirements and admit before fitting.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Preflight checked target isolation and optimizer state. The full suites
passed. Saved models reproduced the archived arrays exactly. The CPU
audit separately reconstructed training data, recalled neighbors,
retrieval choices, retention and paired intervals. The closed exam stayed sealed.
