# F00043 · Is keeping two predictors worth it?

**Complete · 2026-12-27** · [Plan](../tasks/00030-one-or-two.md) · [Implementation](../dev/one_or_two.py) · [Makefile](Makefile)

**Partial success.** Keeping a second model helped consistently after sequential
pretraining. A single model that could alternate texts throughout pretraining
came close enough to defeat the stronger claim. The pair met the criterion in
only one of two orders against that model.

[Compare the curves](/home/user/data/research/llm-fundamentals/exp_00043/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00043/summary.json)

## A fairer price for memory

All three methods learned the same per-source material over 4,096 initial
updates of 16 excerpts. S means normalized Shakespeare, G means GPT-4
TinyStories. SG starts with S and GS starts with G. **Blocked** continues
the single [F00034](../00034-blocks/README.md) learner that saw
2,048 batches from each source in long blocks. **Pair** starts with that
same learner and the saved parameter average from near the first switch.
It combines probabilities using earlier errors and gives one update to the
model with the higher likelihood on the completed excerpt. **Joint** continues
the same [F00033](../00033-matched-writing/README.md) alternating checkpoint
in both orders. This control requires access to both texts during pretraining.

AdamW state continues for the live learners. Each method makes one update at
a maximum rate of 0.0001 per 128 fresh targets. All see the same 32 visits
of 64 excerpts in each order. The single models use 562,176 parameters and one
optimizer each. The pair uses 1,124,352 parameters, two optimizers and two
forward passes. The experiment compares systems with different storage costs.
The pair already had both skills at the start.

## Results

Lower bits per byte are better. Early averages the first eight updates of each
visit. All online scores use predictions made before the corresponding update.

| Order | Predictor | S | G | Early | Overall |
|---|---|---:|---:|---:|---:|
| SG | Blocked | 2.4125 | 1.5818 | 2.0844 | 1.9971 |
| SG | Joint | 2.0892 | 1.6346 | 1.9020 | 1.8619 |
| SG | Pair | 2.1511 | 1.5173 | 1.8292 | 1.8342 |
| GS | Blocked | 2.0489 | 1.9644 | 2.0535 | 2.0066 |
| GS | Joint | 2.0903 | 1.6333 | 1.9059 | 1.8618 |
| GS | Pair | 1.9791 | 1.6461 | 1.8146 | 1.8126 |

The pair saved 0.1630 and 0.1940 overall against Blocked. Against Joint it
saved 0.0277 and 0.0492. SG missed the 0.03 minimum and cost 0.0619 on
Shakespeare, over the 0.03 limit. GS cost 0.0129 on stories and passed.
The pair improved all four final test scores against both controls.

An exploratory visit count localizes the difference. Joint won 16 of 16 S
visits in SG and 13 of 16 G visits in GS. These are the first-trained skills,
represented by the stored average. Pair won all 32 visits to the skill that
came second and all 64 visits against Blocked. It also carries a running
probability across excerpts, which the single models lack.

| Order | Predictor | Original S | Original G | Later S | Later G |
|---|---|---:|---:|---:|---:|
| SG | Blocked | 2.7262 | 1.5840 | 2.7162 | 1.5019 |
| SG | Joint | 2.5048 | 1.6366 | 2.4506 | 1.5599 |
| SG | Pair | 2.4869 | 1.5518 | 2.4381 | 1.4638 |
| GS | Blocked | 2.4584 | 1.9301 | 2.3732 | 1.8855 |
| GS | Joint | 2.4461 | 1.7098 | 2.3874 | 1.6385 |
| GS | Pair | 2.4113 | 1.6786 | 2.3303 | 1.5988 |

The older skill started much weaker in Blocked than in Pair. For instance
before any new visits the original S test in SG scored 3.2768 for Blocked,
2.5053 for Pair and 2.5631 for Joint. Much of the pair's advantage already
existed then. The comparison leaves open how to start a second learner when
the new text first appears. Two orders share data and a seed. All tests are
open development probes.

## Verification

Run `make test run verify page OUT=/tmp/one-or-two` with the archived sources.
All ten tests passed. Neither control hit the 512-update stop.
Verification repeats all 8,192 control updates, checks checkpoint hashes,
optimizer clocks, starting losses, final states and per-excerpt predictions,
and rechecks [F00041](../00041-small-steps/README.md) scores from its archived
arrays. F00041 already verified the paired trajectory by retraining.
