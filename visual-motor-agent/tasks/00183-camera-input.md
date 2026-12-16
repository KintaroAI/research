# Task 00183 — A second input for scripted camera motion

[vm-00169](../00169-camera-input/README.md) adapts the first stage of
[the moving eye proposal](00167-an-eye-that-moves.md) to the current
video model. Can an independent movement encoder change where the shared
transformer expects to see objects, given the same visual history?

## Controlled stream

Use vm-00161 Eight with the same renewing disc world on a 64 × 64 torus.
No decisions are made by the model. Hold each scripted command for a
uniform integer 4–16 frames. Rest with probability 1/4. Otherwise draw
one of the four cardinal or four diagonal unit-grid directions uniformly.
For cardinal motion choose a speed of one or two pixels with equal chance.
A diagonal command moves one pixel on each axis. Translate the entire
recorded image in the opposite direction to the cumulative eye displacement,
including dots and texture, with integer wrapping. This avoids interpolation
and keeps the entire scene in view. The command at frame t brings the eye
from frame t−1 to t. The first command is zero.

Add a shared two-layer movement encoder. Each clip receives four ordered
2-D commands and a channel-present bit. Add the resulting feature to all
16 transformer inputs of that clip, including the future positions. Only
the scripted commands may extend into the future. All 24 observed frames
and all eight targets use the same camera path as their commands.

- **Given** receives the motion channel. During training withhold that
  channel for one eighth of sampled windows on average, independently.
- **Silent** has the same architecture, initialization and pictures.
  Always withhold the channel, which contributes exactly zero when absent.

Use both training seeds, 120k ticks per model, the newest sample plus
seven replay windows per tick, 10k saves, joint learning, ordinary image
and code losses. Compare logged camera sequences, initial parameters,
input statistics and replay between methods.

## Reading set before training

Keep the final exam closed. Use all 256 regular starts of the four open
exams, seeds 1001 and 3001–3003. Give both models the same moving 24-frame
history. Keep the four world recordings unchanged and apply an independent
script to each copy. Inspect food within two pixels, missed detections,
centre readings and pixel RMSE at +1, +8, +16, +32, +64 and +100. Invert
the known integer shifts on the predicted images before using the
project reader. Test Given with commands, Given without the entire
channel, and Silent. Feed the forecast grids forward without real pixels.

Main comparison is Given minus Silent at +8, with +16 as a second check.
Test Given against itself with the channel missing as well. Average the
six 70k–120k saves separately per seed and exam. A lead requires three
percentage points on both seeds on the same three or more exams using
unrounded scores. Reverse for a deficit, otherwise unresolved. Repeat
with the centre reader and omit each paired checkpoint in turn.

From identical histories branch into eight leftward versus eight rightward
commands at one pixel per frame. At +1 and +8 compare each forecast in
camera coordinates to its own true image and the opposite branch's true
image. Score the closer branch with ties worth half. Look for at least
90% on both seeds using all four exams and six saves. Withholding all
commands must give exactly 50% across each pair. Report position
accuracy too. This tests conditioning on a known camera path, with no
claim about choosing actions or motion behind the edge of a viewport.

Store the run and source in exp_00169. Recount with the project reader
and obtain independent code and report review before sharing results.
