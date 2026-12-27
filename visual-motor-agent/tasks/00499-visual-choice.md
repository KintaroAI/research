# Task 00499 · Can the last four frames choose compatible vision?

In [vm483](../00483-slow-vision/README.md), slowing both visual modules failed to
retain the original forecasts and learn sharp cursor layouts together. Keep two
existing, frozen encoder and decoder pairs in memory. Test whether a local choice
of pair works without seeing the world name. This experiment only selects vision.
It leaves the downstream task and prediction horizon fixed by each probe.

## One decision before forecasting

Compare [vm222](../00222-duration/README.md) at 80,000 updates (Original) with
[vm437 Clean](../00437-board-vision/README.md) at 3,000 updates (Standard).
Use the sole frozen [vm241](../00241-discs/README.md) predictor at 960,000 ticks.
No training, replay, fitted thresholds, additional snapshots or closed exam.

Pool 896 A histories and 1,024 Discs histories from the open recordings 1001,
3001, 3002 and 3003 with all 1,224 clean vm437 cursor clips. Take exactly the
last four observed 64 × 64 grayscale frames from each history or clip. The
cursor frames are static and are themselves the observed input to reconstruct.
Pass only the resulting equally shaped pixel clips through a fixed permutation
using NumPy default_rng(48401). Neither labels, task, history length, recording
index, move metadata nor future frames enter the decision.

Reconstruct each four-frame clip once through each intact pair. Quantize by
rounding and clipping to the same gray bytes as vm483. Sum the absolute pixel
differences from the observed input over all 16,384 values. Choose Standard
only when its error is strictly smaller. Otherwise use Original. Save both
errors, the permutation, choices and tie count before scoring. Lock the
chosen pair across the full 24 observed frames and the eight decoded future
frames of each forecast. A cursor reconstruction simply uses that pair's
observed four-frame output.

## Controls

Compare the rule to always using Original, always using Standard, and using
the same choices shifted by one position around that fixed random permutation
before restoring row order. This last control preserves the number of uses of
each pair while reassigning every decision to another clip. It is an offline
comparison only. Add a labeled reference after choices are locked, Original on
both old worlds and Standard on cursor clips. It shows what correct source
identification can recover. It need not maximize every individual forecast.

Use the fixed pair outputs from vm483 after checking input and checkpoint
digests and matching the reconstructed observed pixels to the available
controls. Independently replay selected cases through the chosen modules,
including all displayed cases. Check scores against raw endpoints. Halt on
a source, case order or control mismatch. Allow one gray level of rounding
difference for the independent CPU replay. No choosing examples by outcome.

## Decision

Require both of the [vm483 gates](00498-slow-vision.md) on the same rule.

- Each forecast must lose strictly less than ten percentage points against
  Original. Score 14,336 A glyphs at +7 and 2,048 solid Discs centers within
  two pixels at +8. Report individual paired changes and per-recording counts.
- Require at least 1,163 of 1,224 clean cursor clips exact on all four frames,
  at least 75% of Standard's improvement over Original in board-edge mean
  absolute error, and at least 75% in occupied-tile mean absolute error.
  Using those frozen references the error limits are approximately 47.242 and
  18.081, respectively. Compare the unrounded values.

Before interpreting the rule, check Standard independently on the original
vm437 sharpness criteria too. These require at least 99% exact cursor clips,
board-edge error at most 10 and at least 99% correct lit commands. Standard
already recorded 1,224 exact clips, 9.404 edge error, 6.020 occupied-tile
error and 612 of 612 lit commands in vm483. It passes both acquisition tests.
The labeled reference must satisfy both primary gates. Report the independent
sharpness criteria for every control and the rule. If the shuffled choices
also pass the primary gates, treat evidence for selective routing as inconclusive.

Report the frequency of each choice by source, ties and error margins,
per-world reconstruction and held-last-frame controls, alternate food center,
missing and area checks, cursor groups, commands and costs. Show matched
examples from vm483 in the offline viewer and video. Two visual pairs and
two reconstruction passes cost memory and work. The static cursor domain
differs from the moving worlds in several visible ways. Even a clean pass
would establish compatibility only on these probes, leaving learning, new
worlds, source shifts and autonomous selection of the task open.
