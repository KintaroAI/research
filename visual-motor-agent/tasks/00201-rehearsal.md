# Task 00201 — Rehearse the first world after switching to the second

[vm-00187](../00187-rehearsal/README.md) asks how much replay of an
earlier world helps retention and what it costs on the new world. Repeat
the comparison in both directions with seeds 1 and 2.

## One switch per order and seed

Use the unmasked Eight model and settings of [vm-00170](00184-two-worlds.md).
The two worlds are the scripted Breakout court and renewing discs. Each
supplies 120,000 online ticks. The model only watches. It uses 24 observed
frames to forecast eight jointly. No training window crosses the switch.

Train one prefix per seed and first world. **Court** sees the court
first and switches to discs. **Discs** sees discs first and switches
to the court. At 120k freeze a copy of the first world's observed images
for replay. Save the weights, both AdamW states and random generator
states. Restore that exact checkpoint separately for each continuation.
The second world starts fresh. Test zero rehearsal against continuous
training on CPU, including the optimizer states, and compare the restored
random states across branches. CUDA arithmetic can still differ.

## Four continuations at matched update counts

Each world supplies 119,969 updates after filling its 32-frame window.
Always train on the newest window in the current world. In the second
half, replace **0%, 1%, 5% or 10%** of the seven replay slots per update
with uniformly sampled complete windows from the first world. These
percentages refer to the 839,783 replay slots and exclude the newest
window. Round down once per run. There are 0, 8,397, 41,989 and 83,978
replacements. The model sees the same number of images and takes the
same number of optimizer steps at every rate.

Pair the second-world replay draws even on replaced slots. Draw one
random permutation of all replay slots and an independent uniform
first-world window for each selected slot. Use the first part of this
permutation at each rate so smaller rates are nested in larger ones
with the same old windows. Use independent generators for selection,
old-window starts and current replay. Verify source images, base replay
draws, selected slots and the exact number replaced in every continuation.

## Reading set before training

Save every 10k. Read each first world at the 120k switch. Read both
worlds at 140k, 160k, 180k, 200k, 220k and 240k total ticks, corresponding
to 20k through 120k ticks in the second world. Keep 240k visible on its
own. Use the same four open recordings, 256 starts per recording, clean
inference and reader as [task 00200](00200-shared-mask.md). The final
exam stays closed. Score food and whole active balls within two pixels
at +8, +16, +32, +64 and +100. Count missing detections as misses.
Include the centre reader for food, secondary objects, misses and pixel RMSE.

For each order and rate, compare the first-world position scores with
the fixed pre-switch score. Compare each positive rate with 0% on both
worlds separately. The primary horizon is +16, with +8 and +32 as additional checks.
Average six paired post-switch saves per seed and exam. A lead requires
at least three percentage points on both seeds on the same three or more
exams. Reverse for a deficit, otherwise unresolved. Leave each paired
save out in turn, keeping the pre-switch reference fixed.

Report the smallest tested rate that leads zero on the first world
without a measured deficit on the second, separately for each order.
An unresolved difference cannot establish equal performance. Compare
with the pre-switch reading before describing how much was retained.
Only describe a rate as working in both directions if it satisfies the
same rule in both orders. Two seeds give an exploratory comparison.

Store source, checkpoints, switch state, logs, scores and matched movies
in `exp_00187`. Independently verify the branch point and training
schedule, recount the decisions and review the report before sharing.
