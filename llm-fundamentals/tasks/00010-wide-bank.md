# 00010 · Does a tenfold larger bank preserve more Shakespeare?

**2026-12-27** · [Experiment 00023](../00023-wide-bank/README.md)

The three routed variants in [00022](../00022-tiny-experts/README.md) all reached the acquisition
gate, but each lost more than 1.6 bits per byte (BPB) on Shakespeare while learning TinyStories.
Does reducing the fraction of candidates used per byte from 10% to 1% help?

## Commitments before training

Repeat the three routed variants with 20,000 total hidden units. Use exactly the same byte sequences,
split, starting shared weights, candidate initialization scale, grouping and top-k rule, batch shape,
optimizer schedule and validation points as [the small screen](00009-tiny-experts.md). Compare
200 groups of 100, 2,000 groups of ten and 20,000 individual units selecting 2, 20 and 200 groups
respectively. Only the middle feedforward bank grows. Keep the same software, GPU and seed 2701.
Reuse the old dense baseline. Verify the selected indices, gradient and causal tests before starting.
Every projection still runs densely. Measure actual throughput and allocated memory.

Score forgetting as the increase in Shakespeare BPB since the switch. Record both final scores as
well as the increase, since a worse starting model can appear to forget less. For a given grouping,
prefer the larger bank if final Shakespeare and the forgetting increase both improve by at least
0.05 BPB while final TinyStories costs at most 0.02 extra BPB. Retain the smaller experiment's
comparison between groupings. Compare actual selection and the pre-switch selection forced on the
same 8,192 Shakespeare targets as a diagnostic. Also check the effect on the entire fixed
65,536-target probe afterward if the subset suggests a gain of at least 0.1 BPB. Replay an
original choice only at evaluation.

Stop each arm on the same acquisition or nonfinite gates. A hardware failure is a blocked run.
Do not shrink a struggling model while counting it as the same experiment. One seed is exploratory.
