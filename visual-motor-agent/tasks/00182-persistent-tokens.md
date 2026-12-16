# Task 00182 — A recurrent grid beside the observed clips

[vm-00168](../00168-persistent-tokens/README.md) tests whether an additional
16 tokens of 64 values each preserve information beyond the last 24 frames.
Use the same four-frame spatial encoder and image decoder as vm-00161 Eight
and one transformer predicting eight frames at a time. The experiment
adapts [section 16](../ARCHITECTURE.md) to a clip clock. A recurrent
update consumes a complete group of four frames. At arbitrary end times
align these groups backwards from the latest frame.

## Two matched lives

Each update takes the newest 72-frame window and seven replay windows.
Reconstruct all 72 real frames for the codec. From the first 64 frames
make 16 observed grids. Hide a suffix of 0, 0, 0, 0, 8, 16, 24 or 32
frames, drawing uniformly and independently per window. Replace each
hidden grid with zero and mark it as missing for the recurrent update.
Targets and the reconstruction loss stay clean. Neither the real future
nor the hidden observations reach the forecast through the model inputs.

Process each grid through a shared spatial convolution and a gated
recurrent unit per cell, with the same weights at every position. Use
one recurrent grid as another input to the transformer alongside the
most recent six observed or masked grids. Extend the time embedding by
one position, retaining the original time positions for those six grids
and the two forecast grids. Use the original forecast losses, passing
gradients through all recurrent updates from an empty initial state.
The encoder and decoder receive reconstruction and forecast pixel errors.
The transformer and memory receive the code and forecast pixel errors.

- **Carry** updates the state through the entire replay stretch.
- **Recent** learns from exactly the same windows and masks. Its state
  starts again immediately before the most recent 24 frames. The direct
  inputs to the transformer are otherwise identical.

Use seeds 1 and 2, 120k ticks, 10k saves. Keep the renewing disc stream,
batch, optimizer and other settings of vm-00161. During a forecast,
append the model's predicted grids as inputs without reading new pixels.
Carry advances a copy of the persistent state. Recent recomputes the state
from the current six grids. The live observation state must survive a
forecast unchanged. Verify input isolation, earlier gradients, paired
initialization and stream equivalence.

## Reading set before training

Use only the four open exams 1001 and 3001–3003. The final exam stays
closed. For each regular start observe 64 real frames. First measure
ordinary forecasts at +8, +16, +32, +64 and +100. Then provide no
observations for 8, 16, 32 or 64 frames and score eight frames beyond
the gap. Explicit missing inputs advance the recurrent state and replace
observed grids. Compare to Single from vm-00165, which rolls vm-00159
Four forward on its own predicted grids through the gap and beyond.

The primary test is Carry minus Recent after a 32-frame gap on food
positions within two pixels. Check the same comparison without a gap.
Average six checkpoints at 70k to 120k per seed and exam. A lead requires
three percentage points on both seeds on the same three or more exams.
Reverse for a deficit, else unresolved. Use unrounded scores, repeat with
the centre reader, drop each paired save in turn, and show pixel RMSE
and disappearance alongside the position reading. Compare Carry against
the window with predicted feedback as well.

After a 32- or 64-frame gap, the last 24 inputs are identical across
histories. At 120k, pair each start with the same tick in the world eight
copies away (modulo 16). Swap the carried states or reset them while
keeping all other inputs fixed. Test that swapping exchanges predictions
and resetting removes all differences between paired forecasts. Read
whether a forecast is closer in pixel error to its own future than to
its partner's, counting ties as half. Report position readings too.
This is a test of memory for a whole scene, with different discs in the
two histories. It cannot by itself establish that a particular hidden
disc continued along the right path.

Record results, source snapshots and matched movies in exp_00168.
Seek independent code and report review and recount with the project
reader before sharing any finding.
