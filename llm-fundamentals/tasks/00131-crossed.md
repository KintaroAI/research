# F00143 · Can crossed blocks replace two quadratic operations?

**28 December 2026 · [Report](../00143-crossed/README.md)**

At fixed width seek at most T log T work in sequence length T.
At fixed context replace D² projections with groups of 128 channels.
First read AB and CD. Then reshape and transpose to pair AC and BD.
Keep token order, residuals and full-vector LayerNorm. Vary context
and width separately. No claims about full attention equivalence.

## One comparison at a time

Four pre-norm layers, tied 256-byte input/output table, fixed sinusoidal
positions, head width 64, GeLU with 4x expansion. Use real submatrices
for QKV, attention output and both feedforward maps.

| Name | Attention | Projections |
|---|---|---|
| Dense | fused causal | dense 256 |
| Small | fused causal | dense 192 for a similar parameter budget |
| Tree | local and pooled | dense 256 |
| Fixed | local and pooled | two fixed groups |
| Cross | local and pooled | alternate AB/CD with AC/BD |
| Random | local and pooled | alternate with a fixed random permutation |
| Local | local only | same as Cross |

Local reads its previous 128-byte block and causal current block.
Beyond the previous block pool disjoint groups of 1, 2, 4, ... older
blocks, clipping the oldest group. Append one mean K/V pair per scale.
Use zeros in unavailable slots and for the Local ablation. Keep the
summary count fixed for the length of each forward call. Check causality
within that context. Disclose any dependence on padded length. Charge
extra slots and pooling. No quadratic mask in the candidate.

## Checks before training

Use open TinyStories UTF-8 bytes as in F22, data02 for training,
data00 for testing. Verify hashes, byte round trip, shifted targets
and exact 2,048-byte train/evaluation window disjointness. Confirm
that the fixed cue task has a perfect raw-input oracle and a balanced
12.5% ceiling from the shared suffix. Compare grouped projection
outputs and gradients with dense block diagonal maps and the pooled
attention with an explicit CPU reference. Change a future suffix and
check all preceding logits, including boundaries, on the actual GPU.
If a prerequisite fails, fix the setup and recheck.

## Training and evaluation

Use identical nonoverlapping target windows per arm, 8 × 2,048 bytes
per update, 1,200 AdamW updates per fit, BF16 autocast on the 4090.
Use seeds 1431 and 1432. Peak learning rate 0.002, 60-step warmup,
cosine decay to 10%, clip gradient norm to 1. Score 256 fixed held
windows at initialization and updates 100, 400 and 1,200. Compare
bits per byte and first 16 positions after block boundaries. Report
a smoothed training-only byte bigram. On final Cross also silence
the remote summaries at evaluation. Do not infer use of long-range
context from overall loss. Stop an arm on nonfinite updates or less
than 0.5 bits improvement by update 400. A failed Dense control blocks
the quality claim.

Independently train a controlled capacity probe from scratch with
Dense, Local and Cross, same four layers. Hold filler and query fixed
within each set of eight balanced alternatives. Fill one of blocks
0, 4 or 8 with the chosen digit. Predict that digit at the end of
block 15 using the eight digit logits. Use fresh fillers for testing,
64 held sets per distance, at most 240 updates of eight examples.
Randomize class training order and vary fillers across sets. Score all
three distances, repeat with remote means erased. This deliberately
strong repeated cue cannot demonstrate single-token retrieval.

Measure synchronized forward and update times including loss,
backward and optimizer for updates, and peak allocated memory. Time
after warmup on device-resident batches with fused dense SDPA. Use
five replicates per length from 512 through 32,768, same batch at
each length across arms, separate projection benchmark at widths
256–2,048. Report any short-length slowdown.

## Decision

Cross should beat the bigram on both seeds and stay within +0.20
bits per byte of Dense at the final checkpoint. Require at least 90%
on each delayed cue distance on both seeds with Dense capable and
Local at chance. Require 1.2× median update speed at 16,384 relative
to Dense for a practical long-context win. Give credit to crossed
wiring itself only if it beats Fixed and Random on both seeds. Treat
these as pilot thresholds. A short-context speedup requires its own
timing. Verify held scores from checkpoints and independent checks.
Stop after demonstrating a working model or at 05:32 Chicago, whichever
comes first. Keep the closed exam sealed.
