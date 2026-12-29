# F165 · Can generalized crossing accelerate full-attention updates?

**29 December 2026** · [Previous pilot](../00143-crossed/README.md) · [Step benchmark](../00159-normalized-cost/README.md)

Keep **ordinary full causal attention** throughout this campaign. The
old Exact arm grouped channels in halves and kept full attention.
F143 only measured wider widths on isolated projection products.
Test the complete Transformer, including regrouping, backward pass,
Adam state updates and normalization. Width D and sequence length T
are separate dimensions. Keep T fixed. No Tree, pooled keys, local
history, truncated attention or data-dependent routing.

## Design

Use four pre-norm blocks, 64-wide heads, normalized Q/K as in F151,
sinusoidal positions, 4× GeLU feed-forward, tied 256-byte readout.
Compare D = 256, 512, 1024, 2048 at 4 × 512 real-shaped random
bytes per step. Use a single RTX 4090. Compare four implementations.

* Dense uses the four unrestricted maps from F156 per layer.
* Butterfly factors **each** map into S = log₂(D/64) packed stages.
  Number 64-channel bundles starting from zero. Stage j joins
  bundle i with i XOR 2ʲ, for j from zero to S−1. Use the same
  bundle labels through every stage. The final stage handles QKV
  or feed-forward expansion. The first handles contraction. All
  inner states are D-wide. Inner square factors preserve expected
  variance (uniform with variance 1/fan-in). Each map has exactly
  one ordinary F143-scale factor (variance 1/(3 fan-in)), at its
  outside change of width or the last stage for a square map.
  There is no extra activation or residual within a projection.
* Cycle spends one stage per map. Advance the pairing bit modulo S
  through the QKV, output, expansion and contraction maps across
  all four layers. Group contiguous sets of four hidden subunits
  per feature in the expanded representation. Every S successive
  projection stages provide full structural reach for channel mixing.
  This weaker promise differs from all-input reach in every map.
* Fixed keeps the same shapes, scales and weights as Cycle and
  uses bit zero in every stage. LayerNorm and tied vocabulary
  remain shared. Its direct channel routes are deliberately incomplete.

Every packed stage uses **fixed 128-wide input pairs** at model
width, with the appropriate expansion or contraction. Put outputs
back in canonical bundle order before residuals. Charge actual
rearrangements and optimizers. Use identical embedding starts and
the same random bytes and rates across arms per width and round.
Count active products and parameters. Do not infer speed from MACs.

## Before admission

Require independent wiring checks for each of 16 width and arm
configurations. Check packed projections against the specified
bundle pairs, including all dependencies on basis paths, the
closed form count, and final FP64 logits on a short prefix against
a separate implementation with direct softmax. Logit discrepancy
must be below 1e-7. Check input and parameter gradients independently
on small cases. The reference must detect a wrong permutation.
Check Dense against F156 at width 256. Verify identical Cycle and
Fixed initial states. Check first and last positions and a long
link beyond 256 with the causal softmax and a perturbation, then
suffix edits at 127, 128 and 256 on native inputs with prefix error
at most 1e-5. Require the F151 query and key transform and unchanged
values, plus an effective plain control. Check the complete graph
against eager for eight updates per cell including a zero-rate
fourth update, no stale bytes or rates, no movement at zero rate,
movement otherwise, correct counters, finite values, cross entropy
gap at most .01 nats and weight disagreement within 2% of eager
displacement as in F159. No timing on failed checks. Requalify
after a change to the tested implementation or shape.

## Measurement and decision

Use F144's BF16 Flash step with FP32 weights and loss, fused
AdamW (.9, .95, .05 decay), clipping at one, and the first F156
ramp rates. Rotate all four arm orders in four rounds, seeds
1461–1464, bytes from independent CPU seeds 1591–1594. Time five
synchronized batches of 16 updates per job after eight warmups.
Count device input and rate copies. Exclude disk, initialization
and capture. Report peak allocation and startup separately. Use
fresh moments and weights in each job and discard them. Rebuild
medians, paired ratios, counts and inputs from saved records.

Primary question at width **2048** where F143 isolated products
appeared fast. Require Dense time divided by Butterfly time at
least **1.25 on all four rounds** (same threshold as F159). Below
on every round is negative. Mixed rounds are inconclusive. Apply
the same threshold separately to Cycle as a planned alternative.
Report all widths. Timing answers no accuracy question. Stop on
nonfinite updates, OOM or twelve minutes of combined setup and
timing after launch excluding lab admission and topic tests.
Only a subsequent matched TinyStories study can establish learning.
