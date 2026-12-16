# Task 00175 — How far to predict in one pass

The owner's overnight batch of 2026-12-15 includes a direct 16-frame forecast.
[vm-00161](../00161-forecast-length/README.md) varies the forecast length
while keeping six observed grids of four frames each. A larger block may
reduce compounding errors at the cost of short-range accuracy.

Use the joint vm-00159 model with 16 tokens per grid, wide attention, no
noise and no teacher feedback. On the renewing disc world, train seeds 1
(3090) and 2 (4090) for 60k ticks per method, sharing each GPU across methods.
Four, Eight and Sixteen predict one, two or four grids. Set window to 28,
32 or 40, respectively. Save every 5k. Eight is the standard model (named
Four for its clip size in vm-00159). Samples have different lengths, so the
replay starts, target count, first update and temporal embeddings can differ.

At each regular start in the open exams 1001 and 3001–3003, observe the
last 24 frames and roll out 100 frames from the model's own codes. Never
open the final exam. Primary comparison is Sixteen minus Eight at +16,
with +8 as the cost check. Also compare Four to Eight and report +32,
+64, +100. Use the project food position score within two pixels. Average
35k to 60k at 5k intervals per seed and exam. A lead requires at least
three percentage points for both seeds on the same three or more exams,
using unrounded differences. Reverse for a deficit, else unresolved.
Repeat with centre readings and omit one paired save at a time. Give the
series, endpoints, pixel error, missing discs, size, area, straight and
turning paths, signed progress, poison and the repainted last-frame control.
Check for collapse on early saves. Record training cost. Keep results and
the run sources under ~/data/research/visual-motor-agent/exp_00161/.
Check the readings independently, show matched scenes on video and seek
a second reading of the code and report before sharing conclusions.
