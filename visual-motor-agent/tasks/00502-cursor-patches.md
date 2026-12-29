# Task 00502 · Can direct visual patches preserve both events at the same budget?

[vm486](../00486-cursor-memory/README.md) failed its **uncompressed**
vision check whenever a cursor reached the goal and immediately
moved away. Neither alignment recovered a single overlap pair.
The canonical raw board had both objects. This leaves the
memory allocation question open. Replace the learned visual
representation by an exact patch code on the original recordings.
Keep the same physical output test. This isolates the temporal
compression policy on readable pixels. It cannot establish that a
learned encoder, Transformer or moving-world predictor will work.

## Matched inputs and controls

Use [task 00501](00501-cursor-memory.md) in full except for the
representation and admission changes below. Verify the archived
source.npz hash recorded by vm486. Use its original 288 held mazes,
two swapped event orders and temporal packings. Read exactly frames
8 to 63 inclusive in both. Keep all 143 mazes with an overlap
and all 145 without one. Do not discard the failed cases.
Check the input images again against simulator motion, independent
rendering, command decoding and all tile identities. No training,
new layouts, GPU, resets or closed exam.

Keep Full (16 groups), Mean (two), Time, Random, Fixed and Adaptive
(six each). The signal for the last two is the squared distance
from a four-frame group's pixels to its own half's mean pixels,
with time-order tie breaking. Compute this exactly by multiplying
the centered residual by eight first, then summing squares in
64-bit arithmetic. A pixel constant within the half contributes
zero. Score every pixel including command speckle. A group of four
64 by 64 grayscale images is one observation. Preserve the chronology
inside each slot. Average only over the unselected groups, round
once to the nearest integer with ties to even and store bytes.
No command labels, task-specific filters, mode indicators, event
timestamps or future frames enter the selector.

## What the stored message costs

Use the same 16 indices and 4,096 allocated bytes per slot as
vm486, including metadata and padding. The deployment payload
must be exactly 65,552 bytes for Full, 8,208 for Mean and 24,592
for each six-slot arm. The latter compares with 262,144 bytes of
raw input. The entire active record is available at read time.
The reader cannot consult anything outside it except fixed code
and its declared length. No reuse across histories.

Store each record's first **retained** frame as 4,096 literal bytes.
Tile each remaining stored frame into 256 nonoverlapping 4 by 4
patches. Encode one 32-byte bit mask saying which patches differ
from that retained frame. Include the 16 literal bytes of each
changed patch in scan order. Pack the actual bytes and pad the
unused space with zeros. The reference comes exclusively from a
stored slot, including a rounded mean for policies that use one.
A direct read must recover every raw pixel. Means intentionally
lose information, but must round-trip their stored bytes unchanged.
Stop on capacity overflow. Report both the padded and used costs.
The bounded changing area in this game may make the format
impractical for scenes with widespread motion. It is a lossless
transport for these stored slots, with no universal size guarantee.

## Checks and decision

Run the previous lab vision regression. Preserve all task 00501
gates, including its 99% checks separately by alignment, action,
phase and overlap and its idle-copy and wrong-order failures.
Additionally require exact direct restoration of **every** input
pixel including speckle and padding frames, correct address and
byte accounting, and rejection of malformed packets. Check both
command and board on all scored frames with two independent
readouts. Re-read every slot and mask with an independent parser.
Stop on failed admission, changed source or checks, capacity error,
nonfinite results or 30 CPU minutes for the study. No downstream
scores before admission.

The primary metric and thresholds are unchanged. Require exact
boards and lamps for both orders in both packings across all 56
requested frames. Adaptive qualifies at 116/144 or above per
stratum, 29 more crowded mazes than the strongest six-slot control,
and at most seven behind on spread cases. A tie or loss against a
crowded control below 116, or below 72 on either stratum, is
negative. Other shortfalls are inconclusive. Also report counts
by overlap status, idle errors, per-packing event retention and
observed encoding, routing and readout cost.

In crowded shifted histories, four groups touch events in one half.
Fixed-slot controls can represent only three distinct four-frame
groups there. A crowded win alone cannot isolate the quality of
event detection. Report this structural limitation, the absolute
adaptive score and spread results. Direction lamps may identify
bursts by themselves. A follow-up would need changing but irrelevant
lights and genuinely moving histories before claiming selective
tracking of visual content.
