# F181 · Does causal tile sharing make prompt processing faster?

**29 December 2026** · [F180](../00180-search-tiled/README.md)

F180 was faster with sharing than with independent selection.
Keep the full model at batch one, frozen F157 Dense start 1461.
Measure resident bytes to logits, including input copy, graph
execution, selection, building the hierarchy and readout. Exclude
model loading, graph preparation and loss scoring. BF16 autocast,
no grad and CUDA graphs on one RTX 4090. Measure prompt computation
only. No training or closed exam.

Compare native Full to F180 Tree32, Time32 and the fixed recency
TimeRecent32. Use 2048, 8192 and 32768 bytes. The last size tests
scaling beyond the training length. Quality only at the original
8192 on 16 new open rows 64–79. Use timing inputs from row 80
onward. At each length run 12 balanced rounds with three distinct
prompts per arm each round. Use the same inputs for every arm.
Report synchronized wall and CUDA events, wall ratios paired by
round, eager peak and graph memory. Preserve raw records and
replay changed inputs to rule out stale capture.

Verify F180 evidence, input and weight identities, all shifted
targets, validation row-zero Full loss below 1 bit/byte and per-arm
mean probability TV below 0.05 between FP32 and BF16. Require
agreement within 0.0001 of eager logits when changing capture inputs
and sensitivity above 0.001. Check scoring in independent FP64.
Stop on failed admission, nonfinite results or 15 minutes of compute.

For either query-directed arm to qualify require a 32768 wall
ratio below 1 in at least ten of twelve rounds with median below
1, and 8192 loss within 0.05 bits/byte of Full. If only speed passes,
call it inconclusive. If neither beats Full on speed, negative.
Report shorter lengths and recency separately. One model and one
GPU cannot establish universal crossover or cached decoding speed.
