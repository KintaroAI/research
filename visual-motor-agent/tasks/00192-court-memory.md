# Task 00192 — Breakout — Persistent tokens

[vm-00178](../00178-court-memory/README.md) repeats the [disc experiment](../00168-persistent-tokens/README.md)
on the scripted court. Can a recurrent state remember a ball after the pictures disappear?

## What changes

Follow the [original training plan](00182-persistent-tokens.md) for model settings and losses.
Replace the disc stream with `configs/W1_breakout.json` without disc renewal.
The script controls the paddle with six ticks of delay. The model only
observes 64 × 64 grey frames. It receives no positions or game state.

Train Carry and Recent on the same 72-frame windows with the same
missing suffixes as vm-00168. Compare both to Single from vm-00175.
Carry reads 64 real frames, Recent uses the latest 24. Score eight frames
after gaps of 0, 8, 16, 32 and 64 frames. Single uses predicted feedback
during the gap. The primary comparison is Carry minus Recent after 32
missing frames. At 120k exchange or clear memory after gaps 32 and 64
between copies eight apart at the same tick. Verify exact swaps and
identical reset forecasts. Read whether each image is closer to its own
future or its partner’s with half credit for ties. Report ball and paddle
positions separately. Remembering a paddle can identify a scene without
locating the ball.

Use seeds 1 and 2 on the RTX 3090 and RTX 4090, respectively. Each new run
gets 120,000 world ticks and saves every 10k. Use the newest complete
window and seven replay windows per update. Compare at equal world
exposure. Concurrent jobs can affect runtime. Save the source, weights,
logs, raw measurements and movie under `~/data/research/visual-motor-agent/exp_00178/`.

## Reading set before training

Use the 256 regular starts on each of exams 1001 and 3001–3003. Leave the
final exam closed. Observe the latest 24 of 64 frames by default, and
roll out 100 frames on predicted codes. Report +8, +16, +32, +64 and +100.
Use the project reader within two pixels, ball first and paddle separately.
Exclude inactive and partly clipped balls from denominators. Count a missed
detection of an eligible ball as a miss. Report the eligible count, missing
detections and pixel RMSE. For the straight-line reference, also require a
whole visible ball on both initial frames. The last reconstruction held
still and the straight line are diagnostic controls for ordinary forecasts.
Camera motion uses its two channel controls instead.

Compare the named methods at +8 and +16 on ball accuracy. Average the six
saves from 70k through 120k separately per seed and exam. Require a
difference of at least three percentage points, without rounding, on both
seeds in the same three or more exams for a lead. Reverse for a deficit.
Otherwise report an unresolved comparison. Leave each paired save out
in turn. Show the endpoint and the effect of each intervention against
its own within-world reference. Compare these changes with those on food
discs, keeping the denominators and the two tasks distinct. Two seeds
support an exploratory comparison. Check the readings independently, show
matched forecasts and review the code and report before sharing results.
