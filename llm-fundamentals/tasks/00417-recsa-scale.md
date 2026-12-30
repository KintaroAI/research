# F429 · At what length does the fused tree overtake dense prefill?

[F423](../00423-recsa-kernel/README.md) found Fused took about 7%
longer than Dense at 32,768 positions on the 3090. Test the
unmodified implementation at longer lengths. Keep the same F415
reader to isolate elapsed time. No learning or quality claims.

Use 32,768, 65,536, 131,072 and 262,144. Take contiguous F257 open
report subwords. Preserve all F423 settings, including CUDA events
around batch-one eager calls through the final hidden states, BF16
projections, FP32 residuals, 10,000-base rotations, causal
FlashAttention, tree construction and eight-way pooled selection.
The separate vocabulary head cost in F423 still applies per tile.
For feasibility give each arm three warmups, then eight single-call
blocks in alternating order, reversing the initial order in a fresh
process. Use median times. Include all positions. Keep one GPU free
of other workloads during measurement. Report temporary peak CUDA
allocation above baseline, warmup policy and logical score counts.

Use the previous 1.10× prefill criterion. Require both passes to
reach 1.10× at 131,072 and 262,144. Report the lowest tested length
at which that margin holds in both passes and through the longer
lengths. Mixed decisions are inconclusive. Stop on failed checks,
OOM, changed states, invalid outputs or deadline. A failed anchor
at 32K (over 25% change in either method versus the F423 mean on
either pass) makes direct comparison inconclusive.

Before timing, recheck the F423 scoring archives, source identity,
the model's dense-prefix equivalence and the fused decision
tolerances on the original panel. At each new length verify trace
coverage, ranking and forward output of a sampled set of at least
32 real queries including the final one against a separate gathered
read. Require omitted scores to stay within .0001 of the cutoff,
finite outputs, and absolute differences from the same gathered
path below .0001 in FP32. Check all actual timing positions are
provided. Confirm timer counts and boundary decisions. Repeat on
a fresh process. Independently recount raw timing blocks on CPU.
