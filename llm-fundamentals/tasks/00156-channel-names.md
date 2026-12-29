# F168 · Can the crossed readers use an earlier name?

**29 December 2026** · [Original name intervention](../00158-normalized-name/README.md) · [Full width](../00166-channel-stories/README.md) · [Similar size](../00167-channel-budget/README.md)

## Design

All the current readers have full causal attention and a training
context of 512 bytes. Equal access need not mean equal use. Freeze
both starts of each of the 16 wide F166 and ten compact F167 fits.
Use the original fitting GPU. Checkpoint selection is fixed at
20,000 updates. No tuning or feedback to the fits. The F166 first
Cycle scores were available at registration, and Dense was still
training. No current checkpoint had been scored on names.

Use the [F152](00140-story-name.md) protocol and F158 open examples
from TinyStories data01. Keep each story whose entire prefix and
whole candidate name fit in 512 bytes. This leaves 127, 127 and
116 cases in the 0–127, 128–255 and 256–511 groups. Drop the 640+
group. Keep all 32 independent near pilots. Use every qualifying
case with no cropping. Distances count intervening bytes.

For both possible first mentions, teacher force both possible
second names. Use only the logits immediately before the bytes
of that name. Sum the base-two conditional log probabilities of
its bytes. Count a story as a success only when the matching name
wins **strictly in both versions**. Also give balanced accuracy,
crediting ties by half, original-only accuracy, and median influence
in bits from F158. This two-candidate score cannot measure spontaneous
generation.

## Admission and decision

Verify F158 cases and split exclusion by rebuilding with the original
independent selector. Require the frozen models to have completed
training and independent scoring. Verify hashes on disk. Check a
prior-only scorer, exact copier and swapped copier. Run the 32 pilot
stories on each model. Verify a future edit cannot affect pre-name
logits and independently rescore the complete candidate bytes. Require
both same-width Dense starts at each width to reach 75% balanced
accuracy nearby. The other readers are under test. If the baseline
fails, publish pilot outcomes and stop. If a model is unavailable
do not substitute a checkpoint.

The primary comparison is **Cycle 2048 versus Dense 2048** on the
116 longest qualifying gaps. Require at least half the cases both
correct for Dense on both starts to support a retention claim. Use
5,000 paired story resamples with replacement per group (seed 168).
Keep both training starts separate. Require the 95% percentile
interval for Cycle minus Dense to lie at or above −10 percentage
points on each start for useful retention, with Cycle itself
solving at least half the cases. An interval entirely below the
margin on both starts is a clear deficit. Report other outcomes as
uncertain. Inspect the nearer groups, 1,024 widths, Fixed, Butterfly
and narrower Dense readers as secondary comparisons. Intervals
describe variation across these stories. Two starts do not quantify
training variability reliably.

Use full BF16 causal Flash attention, FP32 parameters, and double
precision score reductions. Re-evaluate with independently assembled
examples and NumPy log sums, requiring agreement within 1e-7 bits.
Budget ten minutes for both devices in parallel after the inputs,
checkpoints and controls are ready. No optimizer, closed exam or
extra training.
