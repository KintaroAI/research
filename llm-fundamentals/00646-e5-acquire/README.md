# F646 · Four slots learned the red boxes late and missed the other colors

[Explore the learning curve](/home/user/data/research/llm-fundamentals/exp_00646/001_acquire/index.html) · [Plan](../tasks/00634-e5-acquire.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The final checkpoint passed on the repeated examples. The stability
test failed.** At 768 updates the reader got 47/64, one below the
threshold. At 1,024 it got 60/64. Keeping the same people and actions
but changing the box color reduced accuracy from 93.75% to 39.96%.
The final model solved **zero of 56** complete panels in those colors.

## What the student sees

One E5-base-v2 event vector goes through a learned four-slot projection
before either question is appended. Frozen Qwen2.5-3B-Instruct reads
the result and answers who gave or received the box. The training target
is the full next-token distribution when Qwen sees the real sentence.
No answer token, name list or evaluation wording enters the student.
A tie is wrong. A panel needs both questions right for both actor
orders with both verbs. Collapsing the two orders solved zero panels.

This diagnostic repeats 32 events. Eight name pairs, two orders, two
verbs, **red only**. Alternate the training question as in
[F643](../00643-e5-continue/README.md). Every checkpoint tests all 64
red requests and 448 requests with the other seven colors. The input
normalization uses the original training bank, which includes all colors.
These are familiar people and a familiar sentence form.

| Updates | Red answers /64 | Red panels /8 | Red KL | Other answers /448 | Other panels /56 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 12.265 | 0 | 0 |
| 128 | 34 | 2 | 3.053 | 147 | 0 |
| 256 | 34 | 2 | 3.059 | 108 | 0 |
| 512 | 46 | 4 | 1.202 | 158 | 1 |
| 768 | 47 | 4 | 0.348 | 148 | 0 |
| 1,024 | 60 | 6 | 0.126 | 179 | 0 |

Each of the last two red checkpoints had to match at least 48 answers,
reach 9/16 per verb × role, beat the initial KL, and solve at least
one panel above the collapsed control. At 768 all four groups passed
with 13, 12, 12 and 10, but four tied answers counted as errors. At
1,024 the groups scored 16, 15, 15 and 14 with zero ties. Only this
last observation passed. We cannot tell when the threshold was first
crossed between measurements.

| Final color | Blue | Green | Yellow | White | Black | Orange | Pink |
|---|---:|---:|---:|---:|---:|---:|---:|
| Answers /64 | 21 | 29 | 30 | 29 | 28 | 22 | 20 |

The lower training loss can coexist with strong dependence on an
irrelevant detail. A single red trajectory cannot tell us whether
varied examples, a different initialization or a different loss would
transfer. No full distillation fit, new pair or alternate question test
followed. The closed exam stayed sealed.

## Verification and reproduction

All nine admission checks passed. Both initial and 128-step decisions,
losses and subgroup counts reproduced F643. Full teacher logits matched
direct inference on the red examples. Reversed addresses scored zero.
We restored the same model and AdamW state, checking all 19 tensors and
the 128-step readout before resuming. Final replay matched all 512
requests. The [audit](../dev/e5_memory/acquire_audit.py) recounted all
3,072 observations and checked both checkpoints and 10,752 earlier
teacher logits. The stored student top two cannot independently
reconstruct full KL. The viewer passed all 64 display combinations
across desktop and mobile.

One seed, one RTX 3090. The updates used 851,968 student positions,
303.9 seconds of optimization and 9.40 GB peak allocation in the
continuation process. Scoring, replay, admission and teacher preparation
cost extra. See [trajectory and controls](../dev/e5_memory/acquire.py)
and [artifacts](/home/user/data/research/llm-fundamentals/exp_00646/001_acquire/).
Use the pinned F627, F630 and F643 outputs and the same Qwen revision.

```sh
cd llm-fundamentals/00646-e5-acquire
out=$(mktemp -d)
make setup check OUT="$out"
make train replay audit page OUT="$out"
```
