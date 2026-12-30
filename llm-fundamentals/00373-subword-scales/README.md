# F373 · One pair of forecasts can work at two resolutions

**Both passed. Parent alone missed the child target.**
[Plan](../tasks/00361-subword-scales.md) · [Gates](../tasks/00361-subword-scales.json)
· [Training](../dev/subword_scales.py) · [Losses](../dev/scale_heads.py)
· [Tests](../dev/test_subword_scales.py) · [Recount](../dev/audit373.py)

**Training at both levels raised exact ordering of four 32-subword
fragments from 5.19% to 49.01%.** Accuracy on four 16-subword
fragments fell from 68.64% to 62.83%. The single set of heads
can read either level directly. The changed tree lost the ability
to read whole records written before these updates.

## Change what the two predictions see

[F371](../00371-subword-longpieces/README.md) found the 16-ID
forecaster worked poorly on a 32-ID parent. Continue the student
and slowly changing teacher from [F354 Split](../00354-subword-relative/README.md).
Use 196,608 TinyStories windows of 128 subwords each. Train them
in the same order for 12,288 updates per condition. Each 64-ID
half has eight positions replaced by random IDs for the copy loss.
Reconstruct those altered inputs.

A second pass on the clean text trains the same student to predict
the preceding and following fragments' teacher representations,
distinguish directions and match neighboring messages. Compute
this loss for both 16-ID children and 32-ID parents. **Child**
uses only the former, **Parent** the latter, **Both** their mean.
The writer has depth embeddings. The forecast heads and search
projection have shared weights and get no explicit level input.
There are half as many parents as children per batch, changing the
pool for the contrastive term.

## Recover the order of four shuffled passages

Use just the frozen student, all 24 possible orders and the same
shuffles across conditions. A message gives one predicted key in
each direction. The chosen order maximizes the scores across its
three joins. Each length uses 8,192 open stories. Gaps remove 16
subwords at every join. Chance is 4.17%. Direct reads never open
a parent to inspect the individual children.

| Training | Touching 16 | Touching 32 | Gap 16, short | Gap 16, long | Sentence openings, short |
|---|---:|---:|---:|---:|---:|
| Start | 56.63% | 5.21% | 6.18% | 5.37% | 8.77% |
| Child | **68.64%** | 5.19% | 7.54% | 5.48% | 10.01% |
| Both | 62.83% | **49.01%** | 7.23% | 11.67% | 8.81% |
| Parent | 16.87% | 41.20% | 6.59% | 10.55% | 8.47% |

Both gained 43.82 percentage points [42.70, 44.98] over Child
on the 32-ID pieces and lost 5.81 [5.05, 6.56] on 16-ID pieces.
It also beat Parent by 7.81 [6.95, 8.64] at 32 and by 45.96
[44.84, 47.12] at 16. Parent alone lost 51.77 points at 16
versus Child. Intervals use 5,000 paired draws by story. The
sentence test uses the 6,291 eligible windows in F359.

## Other ways of reading the same 32-ID fragments

| Training | Direct | Original children | Expand to children | Decode and encode again | Displaced forecast | Intact fragment |
|---|---:|---:|---:|---:|---:|---:|
| Start | 5.21% | 56.23% | 34.30% | 56.23% | 5.02% | 99.84% |
| Child | 5.19% | 68.33% | 34.38% | 68.35% | 4.49% | 99.88% |
| Both | 49.01% | 60.39% | 35.50% | 60.39% | 4.70% | 99.87% |
| Parent | 41.20% | 14.65% | 10.45% | 14.66% | 5.03% | 99.84% |

On touching joins, Both still benefits from access to the original
children. With gaps its direct parent score reached 11.67% versus
7.47% using the boundary children. This motivates testing the
combination on unknown groupings. Recovering the child states by
expansion alone remained weaker than reading the text and
re-encoding it.

## Recovery and side effects

| Training | New IDs | Whole new 64 | IDs from Split | IDs from F314 | F313 noun | F328 noun |
|---|---:|---:|---:|---:|---:|---:|
| Start | 99.84% | 91.31% | 99.84% | 30.08% | 15.89% | 19.01% |
| Child | 99.87% | 92.77% | 16.21% | 5.63% | 20.31% | 23.18% |
| Both | 99.85% | 91.85% | 25.00% | 10.13% | 17.06% | 21.74% |
| Parent | 99.84% | 91.26% | 23.49% | 11.08% | 17.19% | 21.48% |

Each continuation got **zero complete 64-ID messages** on
2,048 earlier Split writes and on the F314 writes. Both uses
the same texts when measuring fresh and old messages. New writes
are readable, so losing the original archive matters separately
from the ability to copy the text. No term in this training
encouraged compatibility.

The noun columns ask for related words among eight choices on
reused panels. There is no strong evidence here for a semantic
hierarchy. This is one training order with a particular starting
checkpoint. A 1,024-byte parent costs half of two child messages,
but the actual 32 IDs need only 56 bytes at 14 bits each.

## Repeat

Use `f55c5058`, GPU 0, archived DATA and a fresh OUT. Run
`make test preflight`, check setup and admit, then `make run verify`.
The independent audit reconstructed copy rates, noun probes, log
identities, path choices and paired intervals. Checkpoint replay
matched every array and both dev suites passed. See
`~/data/research/llm-fundamentals/exp_00373/001_scales/`.
