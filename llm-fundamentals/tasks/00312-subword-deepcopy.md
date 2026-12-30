# F324 · Does copying unpredictable IDs help a deeper tree?

[F279](../00279-subword-depth/README.md) recovered 71.24% of
256 subwords from one root and no whole passages. [F314](../00314-subword-dose/README.md)
improved exact readback at 64 from 49.95% to 89.99% by making one
eighth of each training block arbitrary. Does **continuing** those
substitutions during two further merges help on clean open text?
They may preserve individual words yet overwhelm a fixed-size root.

## Matched continuation

Start both arms from F314 Eight. Use F279 Deep, with two extra level
rows initialized from the third. Keep the architecture, FP16 edges,
sampled losses, schedule and clean validation/report panels unchanged.
The same four-layer Transformer writes and reads all levels. A 1,024-byte
root holds two 256-wide vectors. Original 14-bit text uses 448 bytes.

* Plain continues on clean text.
* Random chooses eight different positions uniformly in **each**
  64-ID quarter and writes a uniform 0–9,999 ID at each, even if unchanged.
  Seed 3241 draws positions, 3242 draws values. Use the modified passage
  both as input and target. No contamination in validation or report.

Use F257's open streams. Train Random then Plain on the 4090.
Both use the same 60,000 batches of eight natural starts from F279,
seed 2791. Use fresh AdamW state, 1,000 steps of warmup, peak 0.00015,
cosine decay to one tenth and norm clip one. Use BF16 Flash attention.
Score mean text cross-entropy over six read depths and half the mean
child cosine loss with detached targets. The 128 and 256 losses use
all eight rows. At each shorter depth use a separate pair as F279 did.
Save timings, every step's metrics and terminal weights for both arms.
One training start. Same data and number of optimizer steps. Uniform
substitutions change ID frequency, context and predictability together.

Validate before updates, at 500, 2k, 5k, 10k and every 10k through 60k,
on 64 blocks at stride 1,536. Use F279's failure rules independently.
Stop at 10k if both 5k and 10k fall under 80% from 64, or if both
have less than ten points of 128-ID advantage over swapped roots.
Stop at 30k if both 20k and 30k have under ten points at 256.
Stop for nonfinite values. A wall-clock interruption, mismatched budgets
or failed replay is inconclusive. Allow up to 4,200 seconds per fit,
with the lab ledger governing the total. Keep the closed exam sealed.

## Qualify first

Bind F257 splits, F279 history and F314 Eight. Check F279 schedule
identity, the clean source and altered-target generation. Require 512
distinct report passages at stride 3,072. Both top-100 training IDs and
the remainder must supply at least 30,000 positions. No held targets
in training. On 512 overlapping report rows, starting 64-ID messages
and predicted IDs must agree with archived Eight. Require at least 99%
correct IDs. Verify shorter outputs and two copied rows against the
unchanged F314 model, sibling order oracles, earlier subtree independence,
source erasure, FP16 round trips at all depths and answer rotation under
wrong roots. Confirm the loss layout, deepest gradients through every
edge, exact initial weights, reset moments, zero-rate and positive steps.
Stop before training on any failure. Repeat if model, schedule, readout,
data or device changes.

## Decision and audit

Decode all depths of the same 512 clean 256-ID passages separately.
Each read sees only the corresponding stored packets, depth and model.
Report F279's all-ID, exact passage, quarter, frequent versus remaining,
damaged-packet and child similarity measures. Include the saved F279
Trained predictions as a historical comparison. It had a different start
and ran on the 3090, so use only Plain versus Random for causal claims.
Estimate differences using 5,000 paired resamples of entire 256-ID
passages (seed 2791), including exact 128 spans nested inside each passage.

Primary success requires at least a **two-point gain** in clean token
accuracy at 256 over Plain, with positive lower 95% bound, at least
95% correct at 64 and 30 points over unrelated messages at every depth.
Two points would remove about 7% of F279's remaining errors. Preserve
F279's separate 90% root benchmark. Report success at that target only
if the full F279 criteria also pass, with the actual Eight start.
A complete pair failing the main criteria is negative. Also report
exact-span effects and loss of vocabulary detail even if negative.

Reload weights in a fresh process. Reproduce all packets, predictions
and validation endpoints. Bound the independent bits reduction by 1e-5.
Run a separate CPU recount on saved schedules, interventions, controls,
decisions and intervals. This tests detail reconstruction only.
