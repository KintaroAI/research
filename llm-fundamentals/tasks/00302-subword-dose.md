# F314 · How much practice copying arbitrary subwords helps?

[F296](../00296-subword-prevention/README.md) reduced primary
vocabulary losses from 813 to 274 by substituting one random
subword in every 64. It also raised exact passage recovery from
49.95% to 57.08%. More substitutions could protect the neglected
tail, or damage ordinary passage reading. Do not change the model,
initialization or learning rates.

## Nested substitutions

Take the exact F296 Uniform schedule, initial F259 Mean weights
and F263 Mean training code on the same 4090. Change only the
number of distinct positions per block from one to **four**
(primary) or **eight** (secondary). The source and target contain
the same substitutions. Do not denoise. Draw seven more uniform
positions without replacement within each row, excluding the F296
position, with NumPy default_rng seed 3141. Redraw only collisions,
in row order, one column at a time. Then draw seven more IDs in
0–9,999 with replacement in row-major order. Four uses the first
three extra columns. Keep accidental matches. No feedback from
validation or report words enters these draws.

To reuse F296 training, build an independent copy of each sampled
block in schedule order, with the extra positions already filled
in. Use consecutive row indices. F296 writes the original one
substitution into these copies, then takes the same gradient
steps. Record hashes before and after, independent token exposure
counts, schedule, updates and model parameters. Use all 30,000
updates on 32 rows each. Run the F296 evaluations and its 10,000
step stop, independently for both arms. No checkpoint selection.

## Frozen comparison and decision

Apply the original F296 screens against F263 Mean. Count losses
among the same 5,281 frequent IDs, excluding designated actor
names. Each must previously have passed at least 24 of 32
insertions with the original F259 leaf and now pass zero.
Keep the reported 5,239 natural primary occurrences, 7,808
all-ID first occurrences, 22 separate Kate occurrences and
all 2,048 F263 passages. Include legacy F259 leaf packets,
whole-message and single-slot donors, per-depth fidelity,
and losses and gains relative to F296 Uniform.

* Require a completed schedule and at most 162 primary losses.
* Require at least 95% of natural primary markers correct from eight.
* For 64-ID passages require at most one percentage point less
  token accuracy and at most ten points less exact recovery than
  F263. Require a 30-point advantage over donors at every depth.
* Also report a stricter comparison to one replacement. Require
  fewer losses, more correct natural primary markers and at most
  one point less token and five points less exact passage accuracy
  than Uniform. Classify the absolute and relative screens separately.

Primary success means four clears all absolute gates. A positive
choice over Uniform requires both screens. Show all results for
eight without letting it rescue four. These screens apply to one
start and repeated open probes. Exposure, frequency and artificial
context vary together. No claim of old-format readability from
reading freshly encoded text. Keep the closed exam sealed.

## Qualification

Require verified F257, F259, F263, F292 and F296 records.
Reproduce the original F296 draws and all clean starting scores,
archived F259 leaf packet hash, F263 report and one-replacement
F296 marker choices. Compare the first altered batches to a
direct reference. Check gradients, fresh moments, zero and positive
learning rates on disposable copies. Verify the wire and F296
thresholds, plus the relative screen on known examples. Require
a same-card replay from the saved roots and checkpoints and
an independent CPU audit of exposure, substitutions, transcripts
and both decisions. Block on prerequisite failure, changed inputs,
nonfinite values, replay disagreement or a command exceeding 90
minutes. Report elapsed time for each fit. Other jobs may overlap.
