# F387 · Can a known quote repair its missing continuation?

**Negative on the one-point improvement over Self** · [Plan](../tasks/00375-subword-sidecue.md)
· [Gates](../tasks/00375-subword-sidecue.json) · [Repair](../dev/sidecue_repair.py)
· [Study](../dev/subword_sidecue.py) · [Tests](../dev/test_subword_sidecue.py)
· [CPU audit](../dev/audit387.py) · Source `349d6ccc` · `exp/00387`

**A clean quote helped, but the gain over matched denoising missed
the threshold.** Side returned all eight following IDs at the right
location in **13.81%** of queries. Self reached 12.94%. Their
difference was +0.865 percentage points [0.702, 1.025]. The
registered lower bound was one point. Supplying an unrelated
quote at the correct address nearly halved the exact answer rate.

In report story 11, passage 5, the quote ends “Lily, you have to
soak your”. The original decoder continued “hair in the water so
it cleaned clean”. Self returned “hair in the water so it gets her”.
Side recovered “hair in the water so it gets clean”. This example
illustrates a repair. Both heads also damaged many correct answers.

## Where the 1,026 extra answers came from

All three routed reads found the same 63,862 of 65,536 passages
(97.45%). In this test each exact answer was at the intended
address, so whole-answer and joint counts coincide. Fixed and
Lost compare to the unchanged read at the same address.

| Address | Read | Answer IDs right | Exact answers | Joint | Fixed | Lost |
|---|---|---:|---:|---:|---:|---:|
| Chosen | Unchanged | 71.449% | 8,022 | 12.241% | — | — |
| Chosen | Self | 72.155% | 8,481 | 12.941% | 2,178 | 1,719 |
| Chosen | Side | 72.870% | 9,048 | 13.806% | 2,771 | 1,745 |
| Given | Unchanged | 73.217% | 8,212 | 12.531% | — | — |
| Given | Self | 73.941% | 8,688 | 13.257% | 2,236 | 1,760 |
| Given | Side | 74.677% | 9,265 | 14.137% | 2,842 | 1,789 |
| Given | Side, wrong quote | 67.775% | 4,709 | 7.185% | 1,228 | 4,731 |
| Given | Side, wrong root | 1.647% | 0 | 0% | 0 | 8,212 |

Against Self directly, Side recovered 1,753 routed answers that
Self missed and lost 1,186 that Self got. Its **net gain of 567**
is smaller than its gain of 1,026 over the original. The wrong-quote
and wrong-root interventions exchange only the requested component
after giving the correct position. The original answer remains
the target. The rotation by half a panel left 20 identical quotes
in the report set. All were retained.

## Paired tests

Each entry subtracts the second rate from the first in percentage
points. Resample whole stories 5,000 times, seed 3871. These
intervals capture story variation at fixed checkpoints.

| Test | Gain | 95% interval | Lower bound needed |
|---|---:|---:|---:|
| Joint, Side minus Self | +0.865 | [0.702, 1.025] | ≥1.00 |
| Joint, Side minus Unchanged | +1.566 | [1.360, 1.764] | ≥1.00 |
| IDs, Side minus Self | +0.715 | [0.658, 0.773] | >0 |
| Given, Side minus wrong quote | +6.952 | [6.709, 7.195] | >0 |
| Given, Side minus wrong root | +14.137 | [13.829, 14.450] | >0 |

The quote supplies useful information during correction. A donor
root erased every exact answer despite the clean quote. These
controls leave open whether the hidden target improves on
text-only training. They also leave open performance after an
approximate query.

## What changes after the turn

[F381](../00381-subword-traverse/README.md) found 97.45% of exact
quotes in a single 128-ID root. Only 12.24% of queries returned
all eight following subwords at the correct location. Supplying
the address recovered just 190 additional exact answers in
65,536 questions. Here the writer, message, three routing choices,
expander and decoder stay fixed. The question is whether the
known quote can restore lost information from its neighbor.

The [F357](../00357-subword-bitdepth/README.md) root has 512
three-bit values. Under F381's greedy reader, reaching the answer
reveals a 16-ID parent and two eight-ID leaves. The left leaf
represents the quoted text. The right represents the desired answer.

* Unchanged decodes the right leaf as before.
* Self trains a correction from the parent and both recovered
  leaves, repeating the left leaf as a fourth input.
* Side replaces that fourth input with the known quote encoded
  by the frozen leaf writer. The router already computed that
  encoding to pick the branch.

The correction modifies the second leaf before the same frozen
decoder. One 2,048-unit hidden layer with GELU maps four
standardized 512-value inputs to a residual of 512 values. Add
one sixteenth of that residual to the second leaf and round to
FP16. The final layer starts at zero.

## What the heads learn

Take the same 131,072 F257 training records as F381. Expand each
saved root to all eight possible positions. Fit with addresses
known. For each answer, minimize cross-entropy over the true eight
IDs plus half the cosine loss against their original encoding.
This second target uses the frozen writer. Each answer and its
original encoding serve only as training targets. Both heads
start with identical parameters and receive the same four shuffled
passes over 1,048,576 pairs, 256 pairs per update.

Keep every question in the [F348](../00348-subword-gap/README.md)
panel. Use 512 pilot stories and 8,192 separate open stories with
eight questions each. The panel has been reused. The closed exam
stays sealed.

## Pilot learning curves

Validate with the address supplied. Accuracy counts individual
answer IDs. Whole counts exact answers out of 4,096.

| Update | Side accuracy | Side whole | Self accuracy | Self whole |
|---|---:|---:|---:|---:|
| 0 | 73.66% | 511 | 73.66% | 511 |
| 500 | 72.34% | 438 | 72.08% | 440 |
| 2,000 | 72.38% | 442 | 71.98% | 433 |
| 4,000 | 72.99% | 471 | 72.60% | 453 |
| 8,000 | 73.91% | 521 | 73.33% | 502 |
| 16,384 | 75.34% | 597 | 74.63% | 561 |

Both initially hurt the original answer. Neither lost five points
at both 2k and 4k. Both finished all four passes. Preparing
the input archive took 264 seconds, then each head fit took
about 53 seconds.

## What is stored

The root remains 192 bytes and the quote comes with the request.
Each correction head has 5,245,440 parameters and a 21,000,853-byte
checkpoint. Add the 27,088,177-byte frozen writer with decoder
and the 13,150,701-byte router once per installation.

[F381](../00381-subword-traverse/README.md) stored the first
six quote IDs and all eight answer IDs per passage in the same
192 bytes, reaching 99.97% joint accuracy. Its lossless Huffman
stream kept every ID for 141.54 bytes per story on average,
including lengths and a shared codebook. A direct literal store
has a large advantage for this exact, aligned lookup.

## Qualification

The first preflight assumed that switching stories always changed
the quote. Two of 4,096 pilot cases swapped “upon a time, there
was a little” with the identical phrase in another story. Keep
the original half-panel rotation and every query. The corrected
check requires Side inputs to change exactly when the quoted IDs
differ. Self's inputs remain the same on every swap. The failed
log is preserved alongside the successful qualification.

The original router's pilot choices matched. Both heads initially
gave the same answers as the frozen decoder, including 511 exact
answers at supplied addresses and 501 after one-path routing.
The selected parent and leaves matched the full expansion.
The donor test matched actual re-encoding and opening of the other
record. Gradient checks and frozen-state checks passed for both heads.

## Reproduce

Use F257, F348, F357 and F381 on the RTX 4090 with the
[Makefile](Makefile).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Inspect `$OUT/setup.json` against the [requirements](../tasks/00375-subword-sidecue.json)
before admission.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Seven unit tests and both shared suites passed. A fresh process
regenerated the training inputs and replayed the final checkpoints,
routes, interventions and answers. A separate CPU audit verified
the schedules, pilot histories, per-input fingerprints, controls,
literal baselines, counts, intervals and decision. The two score
files match byte for byte. See the [verified results](/home/user/data/research/llm-fundamentals/exp_00387/001_sidecue/verified.json).
