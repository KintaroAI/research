# F393 · Is a hidden target worth adding during text repair?

**Negative · Latent stopped early** · [Plan](../tasks/00381-subword-repairloss.md)
· [Gates](../tasks/00381-subword-repairloss.json)
· [Objectives](../dev/repairloss_terms.py)
· [Study](../dev/subword_repairloss.py) · [Tests](../dev/test_subword_repairloss.py)
· [CPU audit](../dev/audit393.py) · Source `fb1c7e6f` · `exp/00393`

**Text alone returned the most complete answers.** Blend added
a hidden target and lost 505 of 65,536 joint wins on net. Even
a wrong hidden target got nearly the same whole-answer score as
the true one. The latent-only checkpoint aligned best to the
original hidden answer but returned only 102 complete answers.
It stopped at 4,000 updates. The other fits completed 16,384.

## Exact words

One-path reads found the right location for 63,862 of 65,536
queries in every condition. At these checkpoints all whole answers
came from the correct location, so the joint and whole counts
coincide. Fixed and Lost compare complete answers against the
unchanged decoder with the same address information.

| Chosen address | Answer IDs | Whole answers | Joint | Fixed | Lost |
|---|---:|---:|---:|---:|---:|
| Unchanged | 71.449% | 8,022 | 12.241% | — | — |
| Text | 73.458% | 9,553 | 14.577% | 2,851 | 1,320 |
| Blend | 72.870% | 9,048 | 13.806% | 2,771 | 1,745 |
| Wrong | 72.799% | 9,013 | 13.753% | 2,781 | 1,790 |
| Latent, stopped | 43.168% | 102 | 0.156% | 22 | 7,942 |

| Given address | Answer IDs | Whole answers | Joint | Fixed | Lost |
|---|---:|---:|---:|---:|---:|
| Unchanged | 73.217% | 8,212 | 12.531% | — | — |
| Text | 75.278% | 9,784 | 14.929% | 2,927 | 1,355 |
| Blend | 74.677% | 9,265 | 14.137% | 2,842 | 1,789 |
| Wrong | 74.607% | 9,227 | 14.079% | 2,853 | 1,838 |
| Latent, stopped | 44.226% | 102 | 0.156% | 22 | 8,132 |

## Does the auxiliary objective help?

Paired gains in percentage points subtract the second condition
from Blend. Intervals resample 5,000 sets of whole stories at
fixed checkpoints. These are the chosen-address results.

| Comparison | Joint [95% interval] | Answer IDs [95% interval] |
|---|---:|---:|
| Blend minus Text | −0.771 [−0.934, −0.603] | −0.588 [−0.642, −0.532] |
| Blend minus Wrong | +0.053 [−0.090, 0.191] | +0.071 [0.021, 0.121] |
| Blend minus stopped Latent | +13.651 [13.348, 13.953] | +29.702 [29.549, 29.857] |

Blend missed both lower bounds over Text, +0.25 joint points
and +0.10 subword points. It beat Wrong reliably on subwords
but missed the positive lower bound on complete answers.
These findings apply to the fixed loss weight, correction
architecture and one initialization on a reused panel.

## A closer hidden vector can lose words

At the true address, compare each corrected vector with the
original hidden answer and with the sibling encoding the quote.
Average cosine over both slots and all answers. Margin subtracts
the sibling score from the answer score. The final column is a
post hoc diagnostic from the recorded squared lengths.

| Read | Answer cosine | Sibling cosine | Margin | Mean slot length |
|---|---:|---:|---:|---:|
| Unchanged | .50696 | .25557 | .25139 | 1.000 |
| Text | .49213 | .24480 | .24734 | 1.050 |
| Blend | .83652 | .58093 | .25559 | 1.292 |
| Wrong | .81515 | .62040 | .19475 | 1.934 |
| Latent, stopped | .97246 | .71748 | .25499 | 19.302 |

The improvement in cosine also extends to the other child,
as in [F335](../00335-subword-multistep/README.md). For Latent,
the difference between the two cosines changed by only .00360
against Unchanged. Its mean slot length grew nineteenfold.
Cosine ignores length. This result alone cannot say whether
the decoder failed because of scale, direction or both.

## What each target teaches

An exact quote of eight subword IDs identifies one passage within
a 128-ID story excerpt. Return the eight IDs that follow it.
The [F357](../00357-subword-bitdepth/README.md) root, [F381](../00381-subword-traverse/README.md)
lookup and [F387](../00387-subword-sidecue/README.md) correction
network design stay fixed. Each correction sees the generated
16-ID parent, its two generated eight-ID leaves and the frozen
encoding of the supplied quote. The corrected second leaf goes
to the original text decoder.

| Condition | Objective for the correction |
|---|---|
| Unchanged | Read the generated leaf without correction |
| Text | Cross-entropy over the eight answer IDs |
| Latent | Cosine loss to the answer's original hidden message |
| Wrong | Text loss plus half the cosine loss to another record's answer |
| Blend | Text loss plus half the cosine loss to the true answer |

For Wrong, rotate the training records by half the set and
preserve the passage index within each record. Only the hidden
target changes. The two vectors in each message receive equal
weight. Blend is the F387 Side checkpoint. Its original training
archive, batch order, normalization, starting parameters, learning
rates and AdamW settings are shared with the three new fits.
Training uses the known address. The router and the entire tree
remain frozen. The hidden target is the encoding of text that was
already present when the root was written. This measures repair.
It does not test prediction of future events or a moving teacher.

Score all 65,536 questions in the [F348](../00348-subword-gap/README.md)
open panel. One-path reads choose addresses from the supplied
quote and stored root alone. Known-address reads use the correct
location even if the router misses. Repeated quotes remain in the
panel. Each method uses the same 192-byte storage. A deployed head
adds the same 21,000,853 bytes as F387. F381's exact six-ID
prefix store returned 99.97% of complete answers at this price.
Lossless Huffman coding kept all IDs for 141.54 bytes per record
on average, including lengths and a shared codebook.

## Durations and early stop

Pilot exact answers at supplied addresses, out of 4,096.

| Step | Text | Blend | Wrong | Latent |
|---|---:|---:|---:|---:|
| 0 | 511 | 511 | 511 | 511 |
| 500 | 484 | 438 | 441 | 1 |
| 2,000 | 484 | 442 | 441 | 6 |
| 4,000 | 500 | 471 | 473 | 6 |
| 8,000 | 554 | 521 | 499 | — |
| 16,384 | 625 | 597 | 598 | — |

Latent dropped from 73.66% pilot ID accuracy to 43.30% at
2k and 44.81% at 4k. Both losses exceeded the 20-point stop
rule. Its one pass took 7.2 seconds. Text and Wrong completed
four passes in 69.3 and 59.9 seconds. Blend completed four
passes in 52.8 seconds in F387. Feature extraction here took
265 seconds. Hardware was shared, so durations are descriptive.
The Latent result cannot tell us what another three passes
would have done. The primary comparisons all completed.

## Checks before training

The pilot reproduced 511 exact answers at the correct address
before correction and 597 after Blend, among 4,096 queries.
The output of the original Blend update matched exactly.
Changing the excluded hidden target in Text or the excluded text
label in Latent left their corresponding updates identical.
Rotating the supervised hidden target changed the update. The
independent text and cosine terms agreed, gradients were finite,
and every frozen component was unchanged.

## Reproduce

Use the [Makefile](Makefile) with F257, F348, F357, F381
and F387 on the RTX 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check `$OUT/setup.json` and the [registered thresholds](../tasks/00381-subword-repairloss.json)
before admission.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Six unit tests and both shared suites passed. Both training
feature reconstructions matched the original F387 archive byte
for byte. Fresh replay and a separate CPU audit checked the
schedules, donor mapping, decisions, answer changes, latent
cosine summaries, intervals and outcome. The score files match
byte for byte. See the [verified results](/home/user/data/research/llm-fundamentals/exp_00393/001_repairloss/verified.json).
