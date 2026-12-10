# vm-00149: One Net Both Ways, a Bottleneck State Formed by Backprop

**Date:** 2026-12-10 (the lives ran on 2026-12-09)
**Status:** Complete (2026-12-10; four lives, one seed, one run a life: a look, not a measurement); read independently and rewritten after that reading.
**Source:** `exp/vm-00149` (code: `visual-motor-agent/dev/`; `dev/both_ways.py`: the S lives ran it as it stood before three options were added, the N lives as kept in `exp_00149/src/`, see section 7)
**Outputs:** `~/data/research/visual-motor-agent/exp_00149/`
**Task plan:** [`../tasks/00162-one-net-both-ways.md`](../tasks/00162-one-net-both-ways.md)

## Goal

The owner's idea (2026-12-09, after vm-00148), in their words:

- "in notmal cnn with bottleneck it looks like frame(t)->[encoder]->[bottleneck state]->[decoder]->predicted_frame(t+1) and backprop goes back on an error between predicted_frame(t+1) and frame(t+1) in our case it should be something like frame(t)->[encoder]->[bottleneck state] and backprop bounce back to reduce the error - so the whole idea was to form this bottleneck state so we can use [bottleneck state]->[reversed encoder]->predicted_frame(t+1)".
- Of what goes into the encoder: nothing, the state is carried over from the last tick and changed only by backprop. "the idea was to see if model learns to dream using real frame->[encode]->bottleneck-[reverse encode]->frame+1 with learning off - I think every other idea is simpler and interesting part is to make this thing to work - basically we want to encode whole image into some vector for example like in llms 768 numbers would be great - and then be able to decode it back into the next frame".
- "yes lets do this - agree with the plan - and lets use normal speed worlds - in slow worlds it is too slow".

So: one net with one set of weights, run one way from pictures to 768 numbers and the other way from 768 numbers to pictures. The net is never given a real frame. The 768 numbers are carried from tick to tick and changed only by the gradient of the painting's error (fast steps); the weights learn slowly. **Does the world come into the 768 numbers that way, and with learning off, can real frames be turned into the numbers and the numbers into the next frame, again and again: a dream?**

vm-00140 had the same principle (the real frame only a target, a state corrected by backprop at every tick) with the state in another place: an offset on the model's own dreamed frames, picture-sized, in a net from frames to a frame with no bottleneck. Close in the literature, with no claim of novelty here: Gradient Origin Networks, predictive coding, Active Tuning.

## In short

Four lives of 60,000 ticks, seed 1, one run each, in the court and the disc world at full speed: N, the owner's scheme (never given a frame), and S, the same net given real frames and trained the ordinary way. A look, not a measurement.

- **The world does come into 768 numbers by backprop alone.** Never given a frame, N's picture is in step with the world within the first thousands of ticks in both worlds. Over the first 5,000 ticks it is ahead of the net that sees, which is still learning to read its frames (skill against the mean frame: the court +.421 against +.258, the discs +.420 against +.216); from tick 6,000 (the court) and 7,000 (the discs) on it is behind. The world in its pictures is in the state, not in the weights: the same life with a state that never moves paints the scenery (+.025 and +.000; the independent reader's control).
- **As built it does not hold.** The first lives collapsed within 5,000 ticks (the discs): the state walked to where a whole layer of the up pass gives exactly nothing, and a state with no gradient cannot be moved by gradient steps. With a calmer setting the lives of this report lose the step more slowly (the court from +.442 to −.069 against the mean frame, the discs from +.432 to +.142). By the plan's words for the last 10,000 ticks N ends as "the scenery" (the court) and "follows the world" (the discs).
- **Why these lives lose the step is not settled; units that shut (GELU) are the likely cause, shown with frozen weights and not for a life.** Theirs is not the first lives' collapse: their states never lost their gradient, and the control, which holds, has as many shut units. With the weights frozen, a GELU state in step slides in the disc world at the checkpoints where the first transposed convolution has begun to shut (its own 4 frames from 19.1 to 28.5 grey levels in 2,300 ticks, the mean frame 29.8), and a state with units that cannot shut (a leaky ReLU) holds for 10,000 ticks in both worlds. In life the look with leaky units shows no difference: its two lives of 20,000 ticks hold, as one of the two GELU runs of the same setting did (the discs' own 4 frames at 18,001 to 20,000 ticks: 16.0 leaky, 16.2 and 23.5 the two GELU runs). Lives of 60,000 ticks with leaky units, two runs an arm, are the next step, for the owner's word.
- **With learning off the scheme encodes, and does not predict.** Where the state is sound (the short lives with leaky units), real frames keep the 768 numbers in step by the fast steps alone, with the weights frozen, for 10,000 ticks: the court's paddle is within 2 px in the state's picture of its newest frame in .945 of them. But the fifth picture, trained to be the next frame, is no nearer the next frame than the fourth (10.13 against 9.81 grey levels), and when the real frames stop the dream fades: the paddle is found in .975 of the dreams at dreamed tick 4, in .113 at tick 8 and in none at tick 16. Nothing in the scheme moves the state on. On the exam N does not predict (next-frame skill −.711 and −1.530), at its checkpoints in step as at its end.
- **The net run forward is no encoder when only its reverse was trained** (the owner's question as written): from the down pass's state the up pass paints nothing of the world (next-frame skill −22.689 in the court).
- **The control is a weak world model too.** The same net given real frames is above copy at the next frame of a new court (+.224), which is less than it seems: copy pays for the ball twice, and the last frame with its ball taken out, with nothing predicted, scores +.289. On the paddle's own pixels S is clearly above copy at three checkpoints of six, the same three at which its dream moves the paddle (held at dreamed tick 4 in .549 of the cases over the six, a frame held still .406). It does not predict new discs (−.371). No arm paints the court's ball.
- **My part in the detours:** I read the first pilot by its last ticks alone and took a setting that collapsed; a second pilot asked that a setting holds. An independent reading of the code beside the lives found what the collapse is and that the exam misread N; the exam's fast steps were changed and a reading on the life's own world was added before any N life of this report was scored. My first report then said the cause of the lives' slide was known and that leaky units mend it; the report's independent reading showed that neither is shown.
- **Checked:** every table counted again by a second script (1,812 checks over 33 tables, none failed). The report's independent reading: it found the plan's readings applied as written and every table it recounted right but for one stale score, and found my account of the cause ("why is known"), my reading of the look with leaky units, the second half of "a dead state, not dead weights", "a dream stands still", copy as the court's floor and a number of sentences wrong or too strong. Each finding was counted again with code of my own and the report rewritten; the rewritten parts were not read again.

## What was run

**The net** (`dev/both_ways.py`, new; PyTorch, beside the universal model): one set of weights, two directions.

- The picture side holds 5 frames of 64 x 64: the last 4 frames and the frame after them.
- **Down:** four convolutions (4 x 4, stride 2; 5 to 32, 64, 128 and 256 channels) and one matrix, from the pictures to a state of 768 numbers.
- **Up:** the same matrix and the same kernels, each used as its exact transpose, in the opposite order, from the state to the 5 pictures. Each direction has its own biases. 3,841,989 parameters.
- The loss is the squared error of the up pass's pictures against the real frames. Padding wraps round in the disc world (a torus).

**Why 5 pictures** (not "4 frames in, the same 4 moved on by a tick out", as I first described it to the owner): in the scheme that never sees, the state is corrected against the frames known so far, and one painting cannot be both those frames and the frames a tick later. So the up pass paints the 4 frames the state stands for and, as a fifth picture, the frame after them, which is the prediction.

```
N, never given a frame (the owner's scheme)            S, sees (the control)

      carried from the last tick                        frames t-4 .. t-1 (the fifth picture empty)
               |                                                     |
        [768 numbers] <-- fast steps: the gradient of           [the net, down]
               |          the error of pictures 1-4                  |
        [the net, up]     against frames t-3 .. t              [768 numbers]
               |                                                     |
  5 pictures: frames t-4 .. t-1 as the state                   [the net, up]
  paints them, and its picture of frame t                            |
               |                                         5 pictures: frames t-4 .. t-1 and frame t
   error against the real frames: the weights
   take one slow step                                    error against the real frames: one slow step
```

**N, a tick of the life.** (1) The up pass paints 5 pictures from the carried state; the fifth is the model's picture of the tick's frame, made before that frame is used for anything. (2) The frame arrives; the weights take one slow step (AdamW, 3e-4) on the error of the 5 pictures. (3) The state takes its fast steps against the error of pictures 1 to 4 against the 4 frames now known: each step is eta x clamp(g / s, ±30), s the gradient's usual size (vm-00131's rule). The down pass is never run and no real frame is ever an input.

**S, a tick of the life.** The down pass is given the 4 frames before the tick's (the fifth picture empty) and gives the state; the up pass paints; the weights take the same slow step. It learns from the newest tick only, as N must.

**With learning off** a window of 4 frames becomes a state by the fast steps (from an empty state, a window after the other: N's way) or by the down pass (S's way). A dream: the up pass's fifth picture is the next frame; it joins the window, the oldest frame leaves, the window becomes a state again. Each arm is examined with its own way and with the other's, which it was never trained with.

**The worlds** are the two watched worlds at full speed (the owner: "lets use normal speed worlds"): `configs/W1_discs.json` (two food discs at 1.5 px a tick, two poison discs at .75, 8 dots) and `configs/W1_breakout.json` (the court played by a script: a ball 2 px wide at 1.5 px a tick, a paddle). 60,000 ticks, a checkpoint every 5,000 ticks, seed 1, one run a life.

**The exam** is the project's (`wm_measures.py` through an adapter of three calls): discs and courts no life has seen, 64 real ticks shown, then 32 dreamed ticks held against the world's own continuation. Every score was made on the RTX 3090.

## Results

Errors of pictures are root mean square in grey levels a pixel (a frame has 256 grey levels). "Skill against copy" is 1 less the picture's squared error over that of repeating the last real frame; "against the mean frame" the same against the mean of all frames so far (the scenery). One run a life and one seed: only plain, large things are read.

![The lives by their ticks](images/lives.png)

*Each life's picture of the tick's frame, made before the frame is used, by the life's ticks.*

### 1. Setting the fast steps: two pilots, a collapse, and what a collapse is

**The first pilot** (short lives of N of 10,000 ticks; the rule set beforehand: the highest mean over the two worlds of the skill against copy over ticks 8,001 to 10,000):

<!-- gen:pilot -->
| The gradient's usual size | eta | Fast steps a tick | The court: skill against copy | Against the mean frame | Its own 4 frames, grey levels | The discs: skill against copy | Against the mean frame | Its own 4 frames, grey levels | Mean skill against copy |
|---|---|---|---|---|---|---|---|---|---|
| one for all | 0.01 | 16 | +.037 | +.523 | 8.9 | −.587 | +.496 | 17.2 | −.275 |
| one for all | 0.03 | 1 | −.240 | +.385 | 10.4 | −2.016 | +.043 | 28.3 | −1.128 |
| one for all | 0.03 | 4 | −.096 | +.457 | 9.6 | −1.547 | +.192 | 24.3 | −.822 |
| one for all | 0.03 | 16 | −.045 | +.482 | 9.3 | −.482 | +.530 | 16.5 | −.263 |
| one for all | 0.1 | 1 | −.178 | +.416 | 10.0 | −2.130 | +.007 | 29.5 | −1.154 |
| one for all | 0.1 | 4 | −.204 | +.403 | 10.1 | −2.127 | +.008 | 29.5 | −1.165 |
| one for all | 0.3 | 1 | −.323 | +.344 | 10.9 | −2.008 | +.045 | 28.5 | −1.165 |
| one for all | 0.3 | 4 | −.012 | +.498 | 9.0 | −1.890 | +.083 | 27.5 | −.951 |
| one for all | 1 | 1 | −.420 | +.296 | 11.2 | −2.161 | −.003 | 29.8 | −1.290 |
| one for all | 1 | 4 | −.811 | +.102 | 13.1 | −2.152 | −.000 | 29.8 | −1.482 |
| each number's | 0.01 | 4 | −.376 | +.318 | 10.9 | −1.523 | +.199 | 24.3 | −.950 |
| each number's | 0.01 | 16 | −.055 | +.477 | 9.3 | −2.106 | +.014 | 29.4 | −1.081 |
| each number's | 0.03 | 4 | −.204 | +.403 | 10.2 | −1.990 | +.051 | 28.3 | −1.097 |
| each number's | 0.03 | 16 | +.006 | +.507 | 9.0 | −.513 | +.520 | 16.7 | −.253 |
| each number's | 0.1 | 4 | −.100 | +.454 | 9.4 | −2.086 | +.021 | 29.2 | −1.093 |
| each number's | 0.1 | 16 | −.211 | +.399 | 10.3 | −.608 | +.490 | 17.9 | −.410 |
| S, the control (not for the choice) | - | - | +.007 | +.507 | 9.2 | −1.161 | +.314 | 22.9 | −.577 |

More fast steps a tick help, and the rule took 16 steps of .03 with a usual gradient size for each of the 768 numbers. Its three best settings were within .022 of each other.

**The lives first started with that setting collapsed.**

<!-- gen:first -->
| Skill against the mean frame; the state's rms | 0k to 10k | 10k to 20k | 20k to 30k | 30k to 40k | 40k to 50k | 50k to 60k |
|---|---|---|---|---|---|---|
| N as first started, the court (each number's usual size, .03) | +.482; 1.16 | +.400; 1.47 | +.332; 2.04 | +.218; 2.76 | +.118; 3.61 | +.205; 3.28 |
| N as first started, the discs (stopped at 34,000 ticks) | +.165; 2.28 | −.007; 3.38 | −.007; 3.38 | −.007; 3.38 (to 34,000) | - | - |

The disc life painted the discs for about 3,000 ticks and was back at the mean frame by tick 5,000; the court life lost ground all the way. In both the state's numbers grew.

**My reading of the pilot was at fault.** Its logs showed the same in 8 of the 16 disc settings: alive in the first thousands of ticks, then the state grows and the picture falls back to the mean frame. I had ranked the short lives by their last stretch and read the low ones as "not alive yet". The short life of the setting taken happened to hold for its 10,000 ticks.

**What a collapse is** (found by the independent reader of the code, counted again with `dead149.py`): a dead state.

<!-- gen:dead -->
| Checkpoint | The state's rms | The gradient at the carried state (a window of random frames), rms | Numbers with a gradient of exactly 0 | The gradient at an empty state, the same weights | The first transposed convolution: units that give exactly 0 | The second: what goes into its nonlinearity, mean | Its units that give exactly 0 |
|---|---|---|---|---|---|---|---|
| The first disc life at 5,000 ticks | 2.22 | 1.2e-07 | 0 of 768 | 0.027 | .824 | −108.2 | .999 |
| at 10,000 ticks | 3.38 | 0 | 768 of 768 | 0.023 | .844 | −204.8 | 1.000 |
| at 30,000 ticks | 3.38 | 0 | 768 of 768 | 0.0024 | .844 | −204.8 | 1.000 |
| The first court life at 30,000 ticks | 1.68 | 7.7e-06 | 0 of 768 | 5.9 | .893 | −18.6 | .950 |
| at 60,000 ticks | 3.58 | 5.4e-05 | 0 of 768 | 10 | .951 | −32.9 | .947 |
| A life that holds: the second pilot's discs, .01, at 20,000 ticks | 0.40 | 0.00044 | 0 of 768 | 0.00057 | .762 | −1.6 | .054 |
| The second pilot's court, .01, at 20,000 ticks | 0.41 | 7.3e-05 | 0 of 768 | 0.0012 | .477 | −11.2 | .829 |

- In the collapsed disc life the state has walked to a place where every unit of one layer of the up pass is shut (what goes into its nonlinearity averages −205, and a GELU far below zero gives exactly nothing). The painting then does not depend on the state at all: the gradient at the state is exactly zero in all 768 numbers (against a window of random frames, as in the table, and against the life's own frames: `shut149.py`), no fast step can move it, and the weights paint the mean frame from the biases. The state's size stands still from then on (3.375 in every row of the log).
- The same weights given an empty state paint and have a gradient. So the plan's sentence for a life that is not in step ("the fast steps do not carry the world into 768 numbers at this size") would have been the wrong reading of this life: it carried the world for 3,000 ticks and then lost its state.
- **But the weights are not sound either** (the report's independent reader; made again, section 3): a state grown anew from an empty one with the collapsed life's weights does not come into step; within 2,300 ticks it is back where the layer is shut. My first report had "a dead state, not dead weights"; the first half holds.
- With a usual size for each number, a number whose gradient is tiny still moves about eta a step, which is how the state walks. The court life drifts the same way (95% of that layer's units shut at 30,000 ticks) and has not died by its end.

**The second pilot** (lives of 20,000 ticks; the rule now asks that a setting holds: in neither world may its skill against the mean frame over ticks 18,001 to 20,000 be lower than over ticks 2,001 to 4,000 by more than .05; among those the highest mean skill against copy at the end):

<!-- gen:pilot2 -->
| 16 fast steps a tick | The court: skill against the mean frame, ticks 2k to 4k | Ticks 18k to 20k | Skill against copy, 18k to 20k | The state's rms, early and late | The discs: skill against the mean frame, ticks 2k to 4k | Ticks 18k to 20k | Skill against copy, 18k to 20k | The state's rms, early and late | Mean skill against copy, 18k to 20k | Holds |
|---|---|---|---|---|---|---|---|---|---|---|
| one usual size, .03 | +.503 | +.350 | −.271 | 1.01, 1.77 | +.391 | +.055 | −1.977 | 0.45, 1.61 | −1.124 | no: the court and the discs fell |
| one usual size, .01 | +.508 | +.501 | +.024 | 0.36, 0.53 | +.470 | +.533 | −.471 | 0.35, 0.35 | −.224 | yes |
| each number's, .03, forgetting .01 a tick | +.552 | +.514 | +.049 | 0.55, 0.81 | +.533 | +.264 | −1.318 | 0.57, 0.65 | −.635 | no: the discs fell |
| one usual size, .03, forgetting .01 a tick | +.504 | +.406 | −.162 | 0.65, 0.80 | +.450 | +.522 | −.505 | 0.52, 0.31 | −.334 | no: the court fell |
| each number's, .03 (the setting that collapsed) | - | - | - | - | +.440 | +.491 | −.603 | 0.58, 0.79 | - | the discs alone: yes |

- One setting of four holds in both worlds: **16 fast steps of .01 with one usual size for all the numbers.** The N lives were run again with it.
- A state that forgets .01 a tick does not save the setting with a usual size for each number in the disc world, though its state stays small: the fall is not only the state's growth.
- The setting that collapsed in the first disc life held this time for its 20,000 ticks. Whether a life falls is in part chance, and a life of 20,000 ticks that holds is no promise for 60,000.

### 2. While it lives: N comes into step with the world, and does not hold

The plan's first reading: the picture of each tick's frame, made before the frame is used, over the last 10,000 ticks of the life.

<!-- gen:living -->
| Life, ticks 50,001 to 60,000 | The picture, rms grey levels a pixel | The mean frame | Copying the last real frame | Skill against the mean frame | Skill against copy | The state's painting of its own 4 frames | By the plan's words |
|---|---|---|---|---|---|---|---|
| N, never given a frame, the court | 14.7 | 14.3 | 10.0 | −.069 | −1.153 | 14.6 | "the scenery" |
| S, sees (the control), the court | 8.1 | 14.3 | 10.0 | +.675 | +.345 | 7.8 | "predicts" |
| N, never given a frame, the discs | 27.6 | 29.8 | 16.8 | +.142 | −1.701 | 26.4 | "follows the world" |
| S, sees (the control), the discs | 18.5 | 29.8 | 16.8 | +.616 | −.210 | 15.5 | "follows the world" |

By the plan's words N ends as "the scenery" in the court and "follows the world" in the disc world; S as "predicts" and "follows the world". But the last 10,000 ticks are not the whole of an N life. Skill against the mean frame by stretches of 10,000 ticks:

<!-- gen:bylife vs_scene -->
| Life | 0k to 10k | 10k to 20k | 20k to 30k | 30k to 40k | 40k to 50k | 50k to 60k |
|---|---|---|---|---|---|---|
| N, never given a frame, the court | +.442 | +.370 | +.411 | +.332 | +.241 | −.069 |
| S, sees (the control), the court | +.385 | +.559 | +.585 | +.589 | +.638 | +.675 |
| N, never given a frame, the discs | +.432 | +.305 | +.220 | +.188 | +.151 | +.142 |
| S, sees (the control), the discs | +.341 | +.537 | +.575 | +.594 | +.612 | +.616 |

Skill against copy:

<!-- gen:bylife vs_copy -->
| Life | 0k to 10k | 10k to 20k | 20k to 30k | 30k to 40k | 40k to 50k | 50k to 60k |
|---|---|---|---|---|---|---|
| N, never given a frame, the court | −.103 | −.222 | −.161 | −.295 | −.487 | −1.153 |
| S, sees (the control), the court | −.215 | +.145 | +.181 | +.202 | +.290 | +.345 |
| N, never given a frame, the discs | −.785 | −1.188 | −1.457 | −1.561 | −1.671 | −1.701 |
| S, sees (the control), the discs | −1.072 | −.457 | −.339 | −.280 | −.222 | −.210 |

The first 10,000 ticks by halves:

<!-- gen:early -->
| Skill against the mean frame | N, ticks 1 to 5,000 | S, ticks 1 to 5,000 | N, ticks 5,001 to 10,000 | S, ticks 5,001 to 10,000 | S is above N in every thousand of the life from the one that ends at tick |
|---|---|---|---|---|---|
| the court | +.421 | +.258 | +.464 | +.513 | 7,000 |
| the discs | +.420 | +.216 | +.444 | +.466 | 8,000 |

- **N comes into step within the first thousands of ticks in both worlds, never given a frame.** Over its first 5,000 ticks it is ahead of S in both worlds (the court +.421 against +.258, the discs +.420 against +.216), while S is still learning to read its frames. Over ticks 5,001 to 10,000 S is ahead, and S is above N in every thousand of the life from the one that ends at tick 7,000 (the court) and 8,000 (the discs). (My first report had "level with the net that sees or ahead over the first 10,000 ticks".)
- **The world in N's pictures is in the state, not in the weights** (the independent reader's control, read again from its logs): two lives of 20,000 ticks whose state never moves (one fast step of 1e-12 a tick) paint the scenery, +.025 (the court) and +.000 (the discs) against the mean frame over their first 10,000 ticks. Their kept pictures hold the paddle within 2 px in .093 of the cases, where N of the second pilot, a life as long, holds it in .551.
- **It then loses ground, in both worlds, with the calm setting too.** The court life goes from +.442 to −.069, the disc life from +.432 to +.142. Why: section 3.
- **N follows and does not predict:** its picture is not under copying the last real frame in any stretch of either life (the court's best stretch −.103). S is under copy in the court (+.345 at its end), "predicts" by the plan's word, and follows the discs (+.616 against the mean frame, −.210 against copy). In the court that word says less than it seems: the last frame with its ball taken out, with nothing predicted, is at +.283 against copy over the same ticks (section 5).

The things in the pictures the lives kept (the project's reader: found, and held within 2 px of the true place; the same pictures read against the world 500 ticks later say what chance gives):

<!-- gen:kept -->
| Life | Ticks | Pictures | The ball found | The ball held within 2 px | The ball held, read against the world 500 ticks later | The paddle found | The paddle held within 2 px | The paddle held, read against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|
| N, never given a frame, the court | 1k to 21k | 984 | .009 | .000 | .000 | .880 | .494 | .091 |
| N, never given a frame, the court | 21k to 40k | 983 | .005 | .000 | .000 | .784 | .392 | .072 |
| N, never given a frame, the court | 40k to 60k | 984 | .000 | .000 | .000 | .369 | .208 | .034 |
| N, never given a frame, the court | all | 2951 | .005 | .000 | .000 | .678 | .365 | .066 |
| S, sees (the control), the court | 1k to 21k | 984 | .004 | .000 | .000 | .964 | .661 | .112 |
| S, sees (the control), the court | 21k to 40k | 983 | .000 | .000 | .001 | 1.000 | .757 | .102 |
| S, sees (the control), the court | 40k to 60k | 984 | .007 | .000 | .000 | 1.000 | .968 | .086 |
| S, sees (the control), the court | all | 2951 | .004 | .000 | .000 | .988 | .795 | .100 |

| Life | Ticks | Pictures | The food found | The food held within 2 px | The food held, read against the world 500 ticks later | The poison found | The poison held within 2 px | The poison held, read against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|
| N, never given a frame, the discs | 1k to 21k | 984 | .888 | .032 | .006 | .470 | .070 | .012 |
| N, never given a frame, the discs | 21k to 40k | 983 | .407 | .019 | .002 | .033 | .002 | .007 |
| N, never given a frame, the discs | 40k to 60k | 984 | .214 | .010 | .002 | .025 | .000 | .004 |
| N, never given a frame, the discs | all | 2951 | .503 | .020 | .003 | .176 | .024 | .007 |
| S, sees (the control), the discs | 1k to 21k | 984 | .932 | .110 | .007 | .633 | .145 | .010 |
| S, sees (the control), the discs | 21k to 40k | 983 | .999 | .125 | .008 | .973 | .409 | .014 |
| S, sees (the control), the discs | 40k to 60k | 984 | 1.000 | .147 | .003 | .995 | .515 | .009 |
| S, sees (the control), the discs | all | 2951 | .977 | .128 | .006 | .867 | .356 | .011 |

- **What "in step" is made of.** In the court N paints no ball and a blurred paddle: on the paddle's two rows its kept pictures of ticks 2,001 to 10,000 have 2.5 times the error of copying the last frame, and their +.465 against the mean frame is 63% of what a perfect paddle with no ball would score (+.741). In the disc world a blob is found near a food disc in most of its early pictures and within 2 px in few.

### 3. Why the lives lose the step: what is shown, and what is not

My first report said the cause was known: units of the up pass shut one by one until the painting no longer depends on the state, as in the first lives, only more slowly. The report's independent reader found that this is not what the files say. Counted again at every checkpoint, with the state the life had and the life's own window (`shut149.py`):

<!-- gen:shut N -->
| Life | Checkpoint, ticks | Skill against the mean frame over the 5,000 ticks before | Units that give exactly 0: the first transposed convolution | The second | The state's numbers with a gradient of exactly 0 | The gradient at the state, rms | The pictures' answer to the state, grey levels a unit | The same at an empty state |
|---|---|---|---|---|---|---|---|---|
| N, the discs | 5,000 | +.420 | .042 | .020 | 0 of 768 | 1.5e-05 | 39.8 | 385 |
| N, the discs | 10,000 | +.444 | .257 | .013 | 0 of 768 | 6e-05 | 51.0 | 369 |
| N, the discs | 15,000 | +.341 | .847 | .729 | 0 of 768 | 8.1e-06 | 45.7 | 1,437 |
| N, the discs | 20,000 | +.268 | .871 | .893 | 0 of 768 | 5.1e-05 | 83.3 | 6,030 |
| N, the discs | 30,000 | +.201 | .922 | .989 | 0 of 768 | 1.5e-05 | 78.7 | 16,505 |
| N, the discs | 40,000 | +.180 | .938 | .987 | 0 of 768 | 1.4e-05 | 53.3 | 23,205 |
| N, the discs | 50,000 | +.151 | .951 | .979 | 0 of 768 | 4.1e-05 | 34.3 | 25,320 |
| N, the discs | 60,000 | +.142 | .959 | .975 | 0 of 768 | 0.0002 | 41.2 | 30,304 |
| N, the court | 5,000 | +.421 | .232 | .823 | 0 of 768 | 1.1e-06 | 7.2 | 160 |
| N, the court | 10,000 | +.464 | .385 | .874 | 0 of 768 | 1.3e-05 | 7.8 | 270 |
| N, the court | 15,000 | +.358 | .510 | .935 | 0 of 768 | 1.1e-06 | 10.4 | 2,105 |
| N, the court | 20,000 | +.381 | .647 | .989 | 0 of 768 | 3.2e-06 | 4.1 | 3,145 |
| N, the court | 30,000 | +.361 | .402 | .944 | 0 of 768 | 4.1e-06 | 6.7 | 4,504 |
| N, the court | 40,000 | +.332 | .560 | .971 | 0 of 768 | 5.4e-06 | 10.3 | 4,624 |
| N, the court | 50,000 | +.156 | .804 | .979 | 0 of 768 | 6.1e-07 | 0.8 | 5,726 |
| N, the court | 60,000 | −.090 | .842 | .979 | 0 of 768 | 7.1e-07 | 2.7 | 5,509 |

- **Units do shut over the life.** In the disc life the first transposed convolution's units that give exactly 0 go from 4% at 5,000 ticks to 26% at 10,000, 85% at 15,000 and 96% at the end; the second's from 2% and 1% to 73% and 98%. The disc life loses its step between 10,000 and 15,000 ticks. In the court life the first transposed convolution goes from 56% shut at 40,000 ticks to 80% at 50,000, where it loses its step.
- **The state never lost its gradient.** It is exactly 0 in none of the 768 numbers at any checkpoint of either life (in the collapsed first life: in all 768). Its size does not fall (the discs: 1.5e-05 at 5,000 ticks, 0.0002 at the end). In the disc life the pictures move with the state as much at the end as early (39.8 and 41.2 grey levels a unit of the state); in the court life about half as much (7.4 over the checkpoints to 20,000 ticks, 3.4 from 45,000). So these lives are not the first lives' collapse.
- **Shut units are not the loss by themselves.** The court life has 82% of its second transposed convolution shut at 5,000 ticks and 99% at 20,000, while at its best. And the lives that hold are as shut:

<!-- gen:shut others -->
| Life | Checkpoint, ticks | Skill against the mean frame over the 5,000 ticks before | Units that give exactly 0: the first transposed convolution | The second | Units whose input is under −3: the first | The second | The pictures' answer to the state, grey levels a unit | The same at an empty state |
|---|---|---|---|---|---|---|---|---|
| S, the discs (the control) | 5,000 | +.216 | .759 | .964 | .774 | .967 | 0.9 | 68 |
| S, the discs (the control) | 20,000 | +.553 | .895 | .954 | .898 | .955 | 1.5 | 182 |
| S, the discs (the control) | 40,000 | +.596 | .937 | .956 | .938 | .957 | 1.0 | 82 |
| S, the discs (the control) | 60,000 | +.619 | .956 | .957 | .956 | .958 | 1.5 | 61 |
| S, the court (the control) | 5,000 | +.258 | .098 | .186 | .206 | .471 | 1.0 | 16 |
| S, the court (the control) | 20,000 | +.570 | .454 | .716 | .642 | .910 | 0.4 | 34 |
| S, the court (the control) | 40,000 | +.591 | .493 | .685 | .683 | .889 | 0.2 | 48 |
| S, the court (the control) | 60,000 | +.689 | .688 | .821 | .780 | .903 | 0.5 | 70 |
| N, the discs, GELU, the second pilot's run (held for its 20,000 ticks) | 10,000 | +.476 | .234 | .084 | .606 | .259 | 30.4 | 635 |
| N, the discs, GELU, the second pilot's run (held for its 20,000 ticks) | 20,000 | +.535 | .762 | .054 | .887 | .194 | 34.8 | 451 |
| N, the court, GELU, the second pilot's run | 10,000 | +.379 | .016 | .347 | .348 | .865 | 12.3 | 256 |
| N, the court, GELU, the second pilot's run | 20,000 | +.491 | .477 | .829 | .759 | .921 | 10.5 | 445 |
| N, the discs, leaky | 10,000 | +.553 | .000 | .000 | .182 | .129 | 48.0 | 104 |
| N, the discs, leaky | 20,000 | +.544 | .000 | .000 | .640 | .561 | 47.4 | 104 |
| N, the court, leaky | 10,000 | +.538 | .000 | .000 | .036 | .032 | 13.2 | 35 |
| N, the court, leaky | 20,000 | +.509 | .000 | .000 | .297 | .193 | 11.3 | 30 |

- The disc control has 96% of its second transposed convolution shut from 5,000 ticks on and holds; the court control has 82% at its end. The second pilot's disc life, the "life that holds" of section 1's table, has 76% of its first transposed convolution shut at 20,000 ticks. A difference I can name and have not tested: S's state is made by the down pass and never has to be moved through the up pass by a gradient; N's does.
- **The weights move too.** In the two lives that lose the step the pictures' answer to an empty state grows 79-fold (the discs: 385 to 30,304 grey levels a unit) and 34-fold (the court); in the lives that hold it stays within a few times its early size. What that growth does is not known.

**A test that takes the weights' learning out** (the reader's, made again with `cont149.py`): a checkpoint whose state is in step goes on in its life's own world with the weights frozen, the state taking its fast steps against the real frames.

<!-- gen:frozen -->
| Weights, frozen; the state from the life | Frozen ticks | Its own 4 frames while it lived (the 2,000 ticks before), grey levels | The first 500 frozen ticks | Ticks 501 to 1,000 | The last 500 | The paddle or a poison disc held in the picture, the first 500 ticks | The last 500 | The state's rms, the first tick to the last | Units of the first transposed convolution that give exactly 0, the first tick to the last |
|---|---|---|---|---|---|---|---|---|---|
| N, the discs, GELU, the life at 5,000 ticks | 2,300 | 18.6 | 20.6 | 21.4 | 20.6 | .098 | .117 | 0.28 to 1.55 | .042 to .026 |
| at 10,000 ticks | 2,300 | 19.0 | 21.9 | 22.3 | 22.8 | .087 | .033 | 0.32 to 2.09 | .258 to .864 |
| at 20,000 ticks (sliding already) | 2,300 | 23.5 | 25.4 | 25.7 | 25.9 | .001 | .000 | 0.45 to 1.80 | .871 to .907 |
| N, the discs, GELU, the second pilot's run at 20,000 ticks | 2,300 | 16.2 | 19.1 | 22.5 | 28.5 | .099 | .002 | 0.40 to 1.93 | .763 to .994 |
| N, the discs, leaky, at 10,000 ticks | 2,300 | 15.6 | 15.8 | 15.7 | 15.8 | .350 | .323 | 0.23 to 0.49 | .000 to .000 |
| at 20,000 ticks | 10,000 | 16.0 | 16.9 | 17.1 | 16.6 | .219 | .253 | 0.34 to 1.09 | .000 to .000 |
| N, the court, GELU, the life at 5,000 ticks | 2,300 | 9.2 | 10.6 | 10.6 | 9.1 | .404 | .510 | 0.52 to 1.67 | .232 to .306 |
| at 10,000 ticks | 2,300 | 9.5 | 9.7 | 9.4 | 9.3 | .508 | .550 | 0.51 to 1.62 | .385 to .478 |
| at 20,000 ticks | 2,300 | 9.9 | 9.9 | 11.1 | 9.9 | .590 | .437 | 0.52 to 1.26 | .648 to .598 |
| N, the court, GELU, the second pilot's run at 20,000 ticks | 2,300 | 9.0 | 9.3 | 9.6 | 9.6 | .660 | .470 | 0.41 to 1.48 | .477 to .585 |
| N, the court, leaky, at 10,000 ticks | 2,300 | 8.4 | 8.8 | 8.6 | 8.5 | .616 | .683 | 0.18 to 1.10 | .000 to .000 |
| at 20,000 ticks | 10,000 | 8.8 | 8.8 | 8.9 | 8.7 | .736 | .674 | 0.38 to 1.42 | .000 to .000 |

- **In the disc world a GELU state in step slides with the weights frozen, where the first transposed convolution has begun to shut.** The second pilot's life, which held for its 20,000 ticks (its own 4 frames at 16.2 grey levels), goes from 19.1 in the first 500 frozen ticks to 28.5 in the last 500 (the mean frame 29.8), and that layer's shut units from 76% to 99%. The report's disc life at 10,000 ticks goes from 21.9 to 23.7 and 22.8 (shut units from 26% to 86%), and loses its poison disc. At 5,000 ticks, with 4% of that layer shut, it holds (20.6 and 20.6).
- **With units that cannot shut the state holds for 10,000 frozen ticks in both worlds** (the discs 16.0 to 17.1 by stretches of 500 ticks, the court 8.6 to 9.0).
- **In the court a GELU state holds for its 2,300 frozen ticks** (from the life's checkpoint at 10,000 ticks its own 4 frames stay between 9.1 and 9.7; the reader's test was in the disc world, the court is my addition), though in two of the four checkpoints the paddle is held less well after the first 500 ticks (from .590 to as low as .242, and from .660 to .372).
- **Every frozen state grows,** the leaky ones too (the court's from 0.38 to 1.42 in 10,000 ticks): a slow walk whose end these runs do not show.
- The first 500 frozen ticks are already above the life: by 0 to 1 grey level with leaky units, by 2 to 3 with GELU in the disc world. While it lives, the weights take a step on the same frames at every tick; how much of the GELU gap is that, and how much the slide's beginning, is not told apart.

**A state grown anew from an empty one** (the weights frozen, the exam's fast steps, 2,300 ticks of the life's own world; `cont149.py ... empty`):

<!-- gen:empty -->
| Weights, frozen; a state grown from an empty one | Its own 4 frames, the first 500 ticks, grey levels | The last 500 | The picture, all 2,300 ticks | The mean frame | The paddle or a poison disc held in the picture | The state's rms at the last tick | The most shut stage of the up pass at the last tick: units that give exactly 0 |
|---|---|---|---|---|---|---|---|
| The collapsed disc life's weights at 5,000 ticks; its usual size for each number | 30.0 | 29.9 | 30.0 | 29.8 | .000 | 1.24 | 1.000 |
| at 10,000 ticks | 30.0 | 29.9 | 29.9 | 29.8 | .000 | 0.90 | 1.000 |
| at 30,000 ticks | 29.9 | 30.0 | 29.9 | 29.8 | .000 | 0.90 | 1.000 |
| The same weights at 5,000 ticks; one usual size (a window's own first gradient) | 29.8 | 29.4 | 29.9 | 29.8 | .000 | 22.42 | .986 |
| at 10,000 ticks | 30.0 | 29.9 | 29.9 | 29.8 | .000 | 0.52 | 1.000 |
| at 30,000 ticks | 29.9 | 30.0 | 29.9 | 29.8 | .000 | 1.06 | 1.000 |
| N, the discs, GELU, the life of this report at 10,000 ticks | 21.7 | 25.3 | 25.3 | 29.8 | .028 | 2.34 | .906 |
| N, the discs, GELU, the second pilot's run at 20,000 ticks | 19.8 | 27.6 | 27.0 | 29.8 | .029 | 1.74 | .995 |
| N, the discs, leaky, at 20,000 ticks | 16.9 | 16.6 | 21.3 | 29.8 | .232 | 0.57 | .000 |
| N, the court, GELU, the life at 10,000 ticks | 10.8 | 9.1 | 11.2 | 14.2 | .482 | 1.63 | .835 |
| N, the court, leaky, at 20,000 ticks | 8.8 | 8.8 | 10.2 | 14.2 | .637 | 0.74 | .000 |

- **The collapsed life's weights do not take a new state into step.** With the life's own step sizes and with one size the picture stays at the mean frame, and the new state ends where a whole layer is shut again. So of "a dead state, not dead weights" (the code's reading, which my first report repeated) the first half is exact and the second fails this test: the weights still answer an empty state, and lead it back to the dead place.
- With the weights of a life in step a new state is in step within the first 500 ticks, and then does what the life's own state does: it holds with leaky units and slides with GELU in the disc world.

**The look with leaky units, in life** (`--act leaky`; two lives of 20,000 ticks; not part of the plan's readings), beside both GELU runs of the same setting and the control:

<!-- gen:look -->
| Life (N: 16 fast steps of .01) | Skill against the mean frame, ticks 2k to 4k | 8k to 10k | 18k to 20k | Skill against copy, 18k to 20k | Its own 4 frames, grey levels, 18k to 20k | The state's rms, 18k to 20k |
|---|---|---|---|---|---|---|
| N, the court, GELU, the life of this report | +.478 | +.465 | +.419 | −.137 | 9.9 | 0.58 |
| N, the court, GELU, the second pilot's run of the same setting | +.508 | +.359 | +.501 | +.024 | 9.0 | 0.53 |
| N, the court, units that shut no gradient (leaky), a look of 20,000 ticks | +.528 | +.549 | +.520 | +.061 | 8.8 | 0.35 |
| S, the court (the control, GELU) | +.314 | +.554 | +.581 | +.180 | 8.4 | 0.81 |
| N, the discs, GELU, the life of this report | +.434 | +.436 | +.252 | −1.356 | 23.5 | 0.50 |
| N, the discs, GELU, the second pilot's run of the same setting | +.470 | +.495 | +.533 | −.471 | 16.2 | 0.35 |
| N, the discs, leaky, a look of 20,000 ticks | +.561 | +.553 | +.549 | −.420 | 16.0 | 0.32 |
| S, the discs (the control, GELU) | +.237 | +.492 | +.561 | −.382 | 17.0 | 4.11 |

- **In life the look shows no difference.** My first report set the leaky lives beside the report's GELU lives, which had begun to slide by 20,000 ticks, and left out the second pilot's run of the same GELU setting, which had not. At 18,001 to 20,000 ticks the disc lives paint their own 4 frames to 16.0 (leaky), 16.2 (GELU, the second pilot's run) and 23.5 grey levels (GELU, the report's life): two runs of one GELU setting differ by 7.3, and the leaky run leads the better of them by 0.25. In the court, against copy: +.061, +.024 and −.137.
- **Signs in the leaky lives themselves, none of them a slide:** their skill against the mean frame over ticks 10,001 to 20,000 is −.020 (the court) and −.006 (the discs) from that over ticks 2,001 to 10,000; the state's size rises through the disc life (0.16 at 3,000 ticks, 0.33 at 20,000); and what goes into the units drifts down (in the discs 18% of the first transposed convolution's units have an input under −3 at 10,000 ticks and 64% at 20,000), which with a leaky unit costs gain and no gradient.

**So:** units shut over a life, and with the weights frozen a GELU state walks into shut units under its own fast steps in the disc world, where a leaky one does not in 10,000 ticks. That makes shut units the likely cause there. It is not shown for a life: no leaky life is longer than 20,000 ticks, one of two GELU runs was as good at that age, the court's frozen GELU state holds, and the control has as many shut units and holds.

### 4. With learning off, on the life's own world: the life going on from where it stood (added after the code's reading)

The exam (section 5) grows N's state from an empty one in 64 real ticks. That is not the state the life had. So each life's own world was made again and run on for 2,300 ticks past the life's last, with the weights frozen: N goes on from its own carried state, taking its fast steps against the real frames; S goes on with its down pass. This is the nearest reading to the owner's "real frame->[encode]->bottleneck-[reverse encode]->frame+1 with learning off", with the fast steps as the encoder; it is on the life's own world, not on new ones.

<!-- gen:going -->
| Life, learning off | Ticks after the life's last | The picture, rms grey levels | The mean frame | Copying the last real frame | Its own 4 frames | The ball or a food disc held in the picture | The paddle or a poison disc held |
|---|---|---|---|---|---|---|---|
| N, never given a frame, the court | the first 64 ticks | 10.7 | 13.5 | 9.5 | 10.5 | .000 | .625 |
| N, never given a frame, the court | ticks 1 to 575 | 15.8 | 14.3 | 9.8 | 16.0 | .000 | .070 |
| N, never given a frame, the court | ticks 576 to 1150 | 15.7 | 14.3 | 10.2 | 15.8 | .000 | .000 |
| N, never given a frame, the court | ticks 1151 to 1725 | 15.8 | 14.3 | 10.1 | 15.9 | .000 | .000 |
| N, never given a frame, the court | ticks 1726 to 2300 | 14.6 | 13.9 | 9.3 | 14.6 | .000 | .177 |
| N, never given a frame, the court | all 2,300 ticks | 15.5 | 14.2 | 9.9 | 15.6 | .000 | .062 |
| S, sees (the control), the court | the first 64 ticks | 8.0 | 13.5 | 9.5 | 7.8 | .000 | 1.000 |
| S, sees (the control), the court | ticks 1 to 575 | 8.6 | 14.3 | 9.8 | 8.1 | .000 | .993 |
| S, sees (the control), the court | ticks 576 to 1150 | 9.5 | 14.3 | 10.2 | 8.4 | .000 | .849 |
| S, sees (the control), the court | ticks 1151 to 1725 | 9.3 | 14.3 | 10.1 | 8.3 | .000 | .861 |
| S, sees (the control), the court | ticks 1726 to 2300 | 8.3 | 13.9 | 9.3 | 8.0 | .000 | .995 |
| S, sees (the control), the court | all 2,300 ticks | 8.9 | 14.2 | 9.9 | 8.2 | .000 | .924 |
| N, never given a frame, the discs | the first 64 ticks | 27.6 | 29.6 | 16.9 | 26.3 | .000 | .000 |
| N, never given a frame, the discs | ticks 1 to 575 | 27.0 | 29.7 | 16.7 | 25.8 | .014 | .000 |
| N, never given a frame, the discs | ticks 576 to 1150 | 27.1 | 29.7 | 16.7 | 25.9 | .015 | .002 |
| N, never given a frame, the discs | ticks 1151 to 1725 | 27.4 | 29.7 | 16.8 | 26.3 | .017 | .001 |
| N, never given a frame, the discs | ticks 1726 to 2300 | 27.5 | 29.9 | 16.8 | 26.4 | .007 | .000 |
| N, never given a frame, the discs | all 2,300 ticks | 27.2 | 29.7 | 16.7 | 26.1 | .013 | .001 |
| S, sees (the control), the discs | the first 64 ticks | 19.9 | 29.6 | 16.9 | 16.5 | .016 | .453 |
| S, sees (the control), the discs | ticks 1 to 575 | 19.6 | 29.7 | 16.7 | 16.5 | .087 | .419 |
| S, sees (the control), the discs | ticks 576 to 1150 | 19.7 | 29.7 | 16.7 | 16.4 | .090 | .438 |
| S, sees (the control), the discs | ticks 1151 to 1725 | 19.3 | 29.7 | 16.8 | 16.3 | .120 | .402 |
| S, sees (the control), the discs | ticks 1726 to 2300 | 19.3 | 29.9 | 16.8 | 16.3 | .140 | .453 |
| S, sees (the control), the discs | all 2,300 ticks | 19.5 | 29.7 | 16.7 | 16.4 | .109 | .428 |

- **The N lives, whose states are far gone at their end, do not go on following their world with learning off.** The court life's state is in step for the first 64 ticks (the paddle held in .625 of the pictures) and is then lost (.062 over all 2,300 ticks; the picture at 15.5 against the mean frame's 14.2), as it went in and out of step in the last part of the life itself. The disc life's picture stays near the mean frame (27.2 against 29.7). S goes on as it lived (the court's paddle held in .924 of the pictures).

The two short lives with leaky units, whose states are sound at 20,000 ticks, the same way:

<!-- gen:going look -->
| Life, learning off | Ticks after the life's last | The picture, rms grey levels | The mean frame | Copying the last real frame | Its own 4 frames | The ball or a food disc held in the picture | The paddle or a poison disc held |
|---|---|---|---|---|---|---|---|
| The look: N, the court, leaky units, at 20,000 ticks | the first 64 ticks | 10.4 | 14.0 | 10.0 | 8.7 | .000 | .406 |
| The look: N, the court, leaky units, at 20,000 ticks | all 2,300 ticks | 10.3 | 14.2 | 10.2 | 8.9 | .000 | .640 |
| The look: N, the discs, leaky units, at 20,000 ticks | the first 64 ticks | 21.2 | 29.5 | 16.5 | 16.2 | .078 | .391 |
| The look: N, the discs, leaky units, at 20,000 ticks | all 2,300 ticks | 21.3 | 29.8 | 16.8 | 16.9 | .083 | .234 |

- **A sound state keeps following the world with the weights frozen, by the fast steps alone, for 10,000 ticks** (the 2,300 ticks of the table, and the longer run of section 3, the reader's test made again). In the court the paddle is within 2 px in the state's picture of its newest frame in .945 of the 10,000 ticks, and in its picture of the frame to come in .681 (.474 to .846 by stretches of 500 ticks); the disc world's picture stays at 21.3 against the mean frame's 29.8. So "real frames to 768 numbers by backprop bouncing back, and back to a picture" works with learning off.
- **With GELU a state in step does not keep following in the disc world** (section 3).

**Does the fifth picture run ahead?** The first four pictures stand for the frames the state knows, the fifth is trained to be the frame after them. Each against the tick's frame, which the state has not yet been given:

<!-- gen:ahead -->
| Weights, frozen | Ticks | The fifth picture against the next frame, rms grey levels | The fourth picture against the next frame | The fifth picture against the last frame | The last frame against the next (copy) | The paddle or a poison disc within 2 px of its next place: in the fifth picture | In the fourth | In the last real frame | Its step from the fourth picture to the fifth, as a share of its true step | The correlation of the two |
|---|---|---|---|---|---|---|---|---|---|---|
| N, the court, leaky, at 20,000 ticks | 10,000 | 10.13 | 9.81 | 9.65 | 10.15 | .681 | .679 | .990 | .027 | .054 |
| N, the court, leaky, at 10,000 ticks | 2,300 | 10.06 | 10.12 | 9.28 | 10.28 | .636 | .640 | .986 | .014 | .034 |
| N, the court, GELU, the life at 10,000 ticks | 2,300 | 10.44 | 10.44 | 9.82 | 10.28 | .539 | .537 | .986 | .000 | .002 |
| S, the court, at 60,000 ticks | 9,000 | 9.30 | 9.61 | 8.47 | 10.11 | .862 | .838 | .988 | .134 | .330 |
| N, the discs, leaky, at 20,000 ticks | 10,000 | 21.28 | 21.12 | 19.24 | 16.81 | .261 | .261 | 1.000 | −.004 | −.007 |
| N, the discs, leaky, at 10,000 ticks | 2,300 | 20.06 | 20.31 | 17.74 | 16.80 | .338 | .352 | 1.000 | −.061 | −.060 |
| S, the discs, at 60,000 ticks | 2,300 | 19.45 | 19.94 | 17.20 | 16.75 | .428 | .424 | 1.000 | .041 | .033 |

- **It follows; it does not run ahead.** In the court the fifth picture is no nearer the next frame than the fourth (10.13 against 9.81 grey levels) and nearer the last frame than the next (9.65). The paddle is within 2 px of its next place as often in the fourth picture as in the fifth (.679 and .681; in the last real frame itself .990), and from the fourth picture to the fifth it makes .027 of its true step (by the project's reader, which reads whole pixels; the independent reader's own finer count has about a fifth, with a correlation of .11 to .19).
- **The control hardly runs ahead either.** S's fifth picture is nearer the next frame than its fourth (9.30 against 9.61) and still nearer the last frame (8.47); its paddle makes .134 of the true step (correlation .330; the reader's count .68).

**When the real frames stop.** Dreams of 32 ticks from a state in step, a start every 125 ticks:

<!-- gen:fade -->
| From a state in step, the weights frozen | Dreamed tick 1 | Dreamed tick 2 | Dreamed tick 4 | Dreamed tick 8 | Dreamed tick 16 |
|---|---|---|---|---|---|
| N, the court, leaky, at 20,000 ticks, 80 dreams: the paddle found in the dream | .988 | .988 | .975 | .113 | .000 |
| N, the court, leaky, at 20,000 ticks, 80 dreams: the paddle held in the dream | .637 | .550 | .362 | .050 | .000 |
| N, the court, leaky, at 20,000 ticks, 80 dreams: the paddle held by the last real frame held still | .988 | .875 | .375 | .175 | .087 |
| N, the court, GELU, the life at 10,000 ticks, 18 dreams: the paddle found in the dream | 1.000 | 1.000 | 1.000 | .944 | .222 |
| N, the court, GELU, the life at 10,000 ticks, 18 dreams: the paddle held in the dream | .500 | .500 | .278 | .111 | .000 |
| N, the court, GELU, the life at 10,000 ticks, 18 dreams: the paddle held by the last real frame held still | 1.000 | .778 | .444 | .111 | .000 |
| S, the court, at 60,000 ticks, 72 dreams: the paddle found in the dream | 1.000 | 1.000 | 1.000 | 1.000 | .750 |
| S, the court, at 60,000 ticks, 72 dreams: the paddle held in the dream | .889 | .694 | .458 | .167 | .083 |
| S, the court, at 60,000 ticks, 72 dreams: the paddle held by the last real frame held still | .986 | .931 | .486 | .278 | .167 |
| N, the discs, leaky, at 20,000 ticks, 80 dreams: the poison disc found in the dream | .794 | .756 | .756 | .769 | .669 |
| N, the discs, leaky, at 20,000 ticks, 80 dreams: the poison disc held in the dream | .231 | .131 | .037 | .019 | .000 |
| N, the discs, leaky, at 20,000 ticks, 80 dreams: the poison disc held by the last real frame held still | 1.000 | .969 | .062 | .013 | .006 |
| S, the discs, at 60,000 ticks, 18 dreams: the poison disc found in the dream | .944 | .861 | .778 | .806 | .667 |
| S, the discs, at 60,000 ticks, 18 dreams: the poison disc held in the dream | .389 | .083 | .056 | .000 | .000 |
| S, the discs, at 60,000 ticks, 18 dreams: the poison disc held by the last real frame held still | 1.000 | .944 | .056 | .000 | .000 |

- **The dream fades; it does not stand still.** From 80 starts the leaky court's dreamed paddle is found in .975 of the dreams at dreamed tick 4, in .113 at tick 8 and in none at tick 16. It is held in .637 at the first dreamed tick and .362 at the fourth, where the last real frame held still has .988 and .375: under a still frame at every dreamed tick read, by the least at the fourth. My first report had read the fourth tick of 16 dreams (.375 against .375) as "holds the paddle as a frame held still does", and "a dream stands still"; neither holds.

Dreams of 32 ticks from 16 starts of each life's own world (the lives of 60,000 ticks):

<!-- gen:dreams B paddle -->
| The life's own court, 16 starts | The paddle held at dreamed tick 1 | The paddle held at dreamed tick 2 | The paddle held at dreamed tick 4 | The paddle held at dreamed tick 8 | The paddle held at dreamed tick 16 | Held in most dreams for, whole ticks | The dream's error at dreamed tick 1, rms grey levels | At dreamed tick 8 |
|---|---|---|---|---|---|---|---|---|
| N, never given a frame: from the state the life left (its own way) | .062 | .062 | .000 | .000 | .000 | 0 | 15.6 | 15.5 |
| N, never given a frame: from an empty state and 64 real ticks (the exam's way) | .000 | .000 | .000 | .000 | .000 | 0 | 16.7 | 16.6 |
| N, never given a frame: by the down pass (never trained that way) | .062 | .000 | .000 | .000 | .000 | 0 | 35.5 | 43.0 |
| S, sees (the control): by the down pass (its own way) | .750 | .625 | .438 | .312 | .188 | 3 | 9.6 | 14.9 |
| The last real frame held still | 1.000 | .875 | .562 | .312 | .125 | 5 | 10.4 | 15.7 |

<!-- gen:dreams D food -->
| The life's own discs, 16 starts | The food held at dreamed tick 1 | The food held at dreamed tick 2 | The food held at dreamed tick 4 | The food held at dreamed tick 8 | The food held at dreamed tick 16 | Held in most dreams for, whole ticks | The dream's error at dreamed tick 1, rms grey levels | At dreamed tick 8 |
|---|---|---|---|---|---|---|---|---|
| N, never given a frame: from the state the life left (its own way) | .062 | .000 | .031 | .000 | .000 | 0 | 27.4 | 30.0 |
| N, never given a frame: from an empty state and 64 real ticks (the exam's way) | .000 | .000 | .000 | .000 | .000 | 0 | 27.2 | 30.2 |
| N, never given a frame: by the down pass (never trained that way) | .094 | .000 | .000 | .031 | .031 | 0 | 171.0 | 192.8 |
| S, sees (the control): by the down pass (its own way) | .062 | .031 | .000 | .000 | .031 | 0 | 19.1 | 34.1 |
| The last real frame held still | .969 | .031 | .000 | .000 | .000 | 1 | 16.5 | 36.1 |

### 5. With learning off on the exam: new courts and new discs

The plan's readings 2 and 3, the mean over the six checkpoints of the second half. "Its own way": the state made as in the life (N: the fast steps, from an empty state and 64 real ticks; S: the down pass). "Never trained that way": the other one.

The court, the ball (the thing the plan named) and the paddle:

<!-- gen:exam B -->
| The court, 35k to 60k ticks | Next-frame skill against copy | The ball held at dreamed tick 1 | The ball held at dreamed tick 2 | The ball held at dreamed tick 4 | The ball held at dreamed tick 8 | The ball held at dreamed tick 16 | Held in most dreams for, whole ticks |
|---|---|---|---|---|---|---|---|
| N, never given a frame: by the fast steps (its own way) | −.711 | .000 | .000 | .000 | .001 | .000 | 0.00 |
| S, sees (the control): by the down pass (its own way) | +.224 | .001 | .001 | .001 | .001 | .000 | 0.00 |
| N, never given a frame: by the down pass (never trained that way) | −22.689 | .025 | .028 | .044 | .074 | .075 | 0.00 |
| S, sees (the control): by the fast steps (never trained that way) | −.333 | .000 | .000 | .000 | .000 | .000 | 0.00 |
| The last real frame held still | 0 | 1.000 | .024 | .008 | .000 | .000 | 1.00 |
| A ruler through the last two frames as seen | - | .964 | .749 | .398 | .206 | .088 | 2.00 |
| A straight line through the last two true places | - | .980 | .932 | .888 | .770 | .498 | 15.00 |

<!-- gen:exam B paddle -->
| The court, 35k to 60k ticks | Next-frame skill against copy | The paddle held at dreamed tick 1 | The paddle held at dreamed tick 2 | The paddle held at dreamed tick 4 | The paddle held at dreamed tick 8 | The paddle held at dreamed tick 16 | Held in most dreams for, whole ticks |
|---|---|---|---|---|---|---|---|
| N, never given a frame: by the fast steps (its own way) | −.711 | .359 | .318 | .235 | .126 | .036 | 0.50 |
| S, sees (the control): by the down pass (its own way) | +.224 | .907 | .799 | .549 | .302 | .158 | 4.17 |
| N, never given a frame: by the down pass (never trained that way) | −22.689 | .136 | .134 | .152 | .184 | .167 | 5.33 |
| S, sees (the control): by the fast steps (never trained that way) | −.333 | .497 | .480 | .357 | .231 | .128 | 0.83 |
| The last real frame held still | 0 | .992 | .715 | .406 | .230 | .109 | 2.00 |
| A ruler through the last two frames as seen | - | 1.000 | .957 | .734 | .453 | .219 | 7.00 |
| A straight line through the last two true places | - | 1.000 | .992 | .918 | .824 | .609 | 22.00 |

The disc world, the food (named in the plan) and the poison:

<!-- gen:exam D -->
| The discs, 35k to 60k ticks | Next-frame skill against copy | The food held at dreamed tick 1 | The food held at dreamed tick 2 | The food held at dreamed tick 4 | The food held at dreamed tick 8 | The food held at dreamed tick 16 | Held in most dreams for, whole ticks |
|---|---|---|---|---|---|---|---|
| N, never given a frame: by the fast steps (its own way) | −1.530 | .020 | .011 | .002 | .001 | .000 | 0.00 |
| S, sees (the control): by the down pass (its own way) | −.371 | .114 | .029 | .015 | .011 | .006 | 0.00 |
| N, never given a frame: by the down pass (never trained that way) | −79.619 | .020 | .031 | .031 | .037 | .028 | 0.00 |
| S, sees (the control): by the fast steps (never trained that way) | −3.212 | .019 | .021 | .020 | .008 | .009 | 0.00 |
| The last real frame held still | 0 | 1.000 | .047 | .020 | .008 | .006 | 1.00 |
| A ruler through the last two frames as seen | - | .973 | .891 | .807 | .635 | .297 | 10.00 |
| A straight line through the last two true places | - | .977 | .889 | .811 | .641 | .371 | 12.00 |

<!-- gen:exam D poison -->
| The discs, 35k to 60k ticks | Next-frame skill against copy | The poison held at dreamed tick 1 | The poison held at dreamed tick 2 | The poison held at dreamed tick 4 | The poison held at dreamed tick 8 | The poison held at dreamed tick 16 | Held in most dreams for, whole ticks |
|---|---|---|---|---|---|---|---|
| N, never given a frame: by the fast steps (its own way) | −1.530 | .001 | .000 | .000 | .000 | .000 | 0.00 |
| S, sees (the control): by the down pass (its own way) | −.371 | .438 | .242 | .109 | .027 | .009 | 0.00 |
| N, never given a frame: by the down pass (never trained that way) | −79.619 | .044 | .050 | .070 | .064 | .066 | 0.00 |
| S, sees (the control): by the fast steps (never trained that way) | −3.212 | .058 | .049 | .028 | .014 | .007 | 0.00 |
| The last real frame held still | 0 | 1.000 | 1.000 | .043 | .023 | .006 | 2.00 |
| A ruler through the last two frames as seen | - | 1.000 | .973 | .904 | .750 | .369 | 13.00 |
| A straight line through the last two true places | - | 1.000 | .977 | .902 | .795 | .592 | 20.00 |

- **No arm paints the court's ball.** It is 4 pixels of 4,096, and a squared error over five pictures does not pay for them: the reading the plan named for the court ("the dream moves the ball") is "no" for every life, and says nothing of motion. The paddle is read beside it.

**In the court, copy is a poor floor** (the independent reader's find; `floor149.py`):

<!-- gen:floor -->
| The court: skill of | Against copy, the life's own court, ticks 50,001 to 60,000 | Against the mean frame, the same ticks | Against copy, the exam's regular starts (the next frame) | Against copy, every tick of the exam |
|---|---|---|---|---|
| Copying the last frame | +.000 | +.504 | +.000 | +.000 |
| The last frame without its ball (the paddle where it was) | +.283 | +.644 | +.289 | +.282 |
| The tick's frame without its ball (a perfect paddle, no ball) | +.477 | +.740 | +.483 | +.486 |
| S, the control (the exam: the mean of the six checkpoints) | +.345 | +.675 | +.224 | - |

- Copying the last frame pays for the ball twice, where it was and where it is: 81% of copy's squared error on the exam lies on the ball's pixels. A frame with the paddle where it was and no ball, for which nothing is predicted, scores +.289 against copy on the exam and +.283 in the life's own court; a perfect paddle with no ball +.483.
- **S, the net that sees: "predicts the next frame of a new court" by the plan's reading** (+.224 against copy, above 0 at all six checkpoints), **which is under the last frame without its ball** (+.289). What it gains over copy it gains on the ball's pixels by painting no ball (+.361 there at every checkpoint); on the paddle's own pixels its mean over the six checkpoints is +.096, clearly above copy at three of them and under it at the last:

<!-- gen:paddle px -->
| S, the court, the working set | 35k | 40k | 45k | 50k | 55k | 60k | Mean |
|---|---|---|---|---|---|---|---|
| Next-frame skill against copy, the whole frame | +.182 | +.196 | +.244 | +.281 | +.293 | +.149 | +.224 |
| On the ball's pixels | +.363 | +.362 | +.361 | +.360 | +.361 | +.360 | +.361 |
| On the paddle's pixels | −.012 | +.063 | +.166 | +.251 | +.315 | −.209 | +.096 |
| The paddle's way gone by dreamed tick 4, as a share of its true way | −.111 | +.070 | +.766 | +.384 | +1.115 | +.034 | +.376 |

- **Its dream moves the paddle a little, at three checkpoints of six.** By the plan's rule the reading is "yes" (+.143 over the still frame at dreamed tick 4), and it repeats on three exams of other courts and, less, on the life's own court:

<!-- gen:paddle lead -->
| S, the court: the paddle held at dreamed tick 4, over the still frame | 35k | 40k | 45k | 50k | 55k | 60k | Mean | The same at dreamed tick 1, mean |
|---|---|---|---|---|---|---|---|---|
| The working set (the plan's exam) | +.070 | +.070 | +.211 | +.164 | +.301 | +.043 | +.143 | −.085 |
| Other courts (spare seed 3001) | +.051 | +.047 | +.168 | +.105 | +.246 | +.023 | +.107 | −.088 |
| Other courts (spare seed 3002) | +.051 | +.035 | +.293 | +.164 | +.328 | +.023 | +.149 | −.092 |
| Other courts (spare seed 3003) | +.031 | +.059 | +.262 | +.156 | +.316 | +.043 | +.145 | −.083 |
| Its own court after the life's end (360 starts) | +.017 | −.006 | +.186 | +.122 | +.236 | −.008 | +.091 | −.100 |

- The lead is over .10 at 45,000, 50,000 and 55,000 ticks and under it at the other three checkpoints, on every exam; these are the three checkpoints at which the next frame is furthest above copy on the paddle's pixels. At the first dreamed tick S is under the still frame on every exam (−.085 on the working set). Of its true way the dreamed paddle has gone .376 by dreamed tick 4 over the six checkpoints (−.111 to 1.115 by checkpoint). On the life's own court the reader's own count has +.044 where the project's scoring has +.091.
- **On new discs S does not predict** (−.371) and holds nothing (the food at dreamed tick 4 in .015).
- **N does not predict on the exam, at its checkpoints in step as at its end.** Next-frame skill −.711 (the court) and −1.530 (the discs) over the second half; the paddle at dreamed tick 4 in .235 of the cases, under the still frame. At the checkpoints where the court life was in step (10,000 to 45,000 ticks) it reads the same: next-frame skill −.438 to −.236, the paddle at dreamed tick 4 in .234 to .359. So the slide is not the reason (my first report had "as these lives ended: nothing").
- **The net run forward is no encoder when only its reverse was trained** (the owner's question as written): for N the down pass gives a state from which the up pass paints nothing of the world (next-frame skill −22.689 and −79.619; the project's reader of things "finds" a ball in a few of those frames, which are noise: the things held mean nothing where the next frame is that far under copy). The other way round is "no" by both of the plan's readings too: S's weights, read with the fast steps in place of the down pass they were trained with, have a next-frame skill of −.333 and hold the paddle at dreamed tick 4 in .357 of the cases, under the still frame (with the down pass .549).
- **The short lives with leaky units on the exam** (one checkpoint each, at 20,000 ticks): by the fast steps the court's next frame is at copy's level over the whole frame (+.000), by painting no ball; on the paddle's own pixels it is −.704. The paddle is held at dreamed tick 4 in .438 of the cases (the still frame .406). The discs: −.697.

Next-frame skill at every checkpoint, each arm its own way:

<!-- gen:series B next -->
| Ticks of life | N, never given a frame, by the fast steps | S, sees (the control), by the down pass |
|---|---|---|
| 5,000 | −.762 | −2.200 |
| 10,000 | −.291 | −.090 |
| 15,000 | −.438 | +.096 |
| 20,000 | −.367 | +.149 |
| 25,000 | −.236 | +.153 |
| 30,000 | −.285 | +.205 |
| 35,000 | −.284 | +.182 |
| 40,000 | −.342 | +.196 |
| 45,000 | −.309 | +.244 |
| 50,000 | −.912 | +.281 |
| 55,000 | −1.077 | +.293 |
| 60,000 | −1.344 | +.149 |

<!-- gen:series D next -->
| Ticks of life | N, never given a frame, by the fast steps | S, sees (the control), by the down pass |
|---|---|---|
| 5,000 | −.912 | −1.124 |
| 10,000 | −.904 | −1.111 |
| 15,000 | −1.253 | −.620 |
| 20,000 | −1.347 | −.675 |
| 25,000 | −1.433 | −.541 |
| 30,000 | −1.383 | −.453 |
| 35,000 | −1.628 | −.449 |
| 40,000 | −1.526 | −.358 |
| 45,000 | −1.509 | −.365 |
| 50,000 | −1.493 | −.267 |
| 55,000 | −1.519 | −.363 |
| 60,000 | −1.504 | −.424 |

Beside earlier models at 60,000 ticks on the same exam (seed 1, one checkpoint each: a sample; the plan named vm-00135's code model, and the table has vm-00148's run of that model, its arm Q):

<!-- gen:earlier B -->
| At 60,000 ticks, seed 1, the court | Next-frame skill against copy | The ball held at dreamed tick 4 | The ball held at dreamed tick 8 | The ball held at dreamed tick 16 | Held in most dreams for, whole ticks |
|---|---|---|---|---|---|
| N, never given a frame: by the fast steps (its own way) | −1.344 | .000 | .004 | .000 | 0 |
| S, sees (the control): by the down pass (its own way) | +.149 | .000 | .000 | .000 | 0 |
| vm-00148's code model (the rounded frame code, Q) | +.777 | .933 | .896 | .532 | 17 |
| vm-00120's transformer on patches | +.775 | .786 | .582 | .230 | 9 |

<!-- gen:earlier D -->
| At 60,000 ticks, seed 1, the discs | Next-frame skill against copy | The food held at dreamed tick 4 | The food held at dreamed tick 8 | The food held at dreamed tick 16 | Held in most dreams for, whole ticks |
|---|---|---|---|---|---|
| N, never given a frame: by the fast steps (its own way) | −1.504 | .002 | .000 | .000 | 0 |
| S, sees (the control): by the down pass (its own way) | −.424 | .021 | .008 | .004 | 0 |
| vm-00148's code model (the rounded frame code, Q) | +.466 | .686 | .307 | .057 | 5 |
| vm-00120's transformer on patches | +.355 | .676 | .324 | .084 | 5 |
| vm-00140's CNN that sees (frames in, a frame out, no bottleneck) | +.257 | .873 | .615 | .193 | 9 |

A both-ways net with a state of 768 numbers, learning from one tick at a time, is a weak world model beside them even when it sees. At equal ticks N with leaky units is level with S in the disc world (in life +.549 against +.561 over ticks 18,001 to 20,000; on the exam's next frame −.697 against −.675): the little that S reaches later is the most N could have shown here.

![A dream in the court](images/dream_court.png)

*A start of the exam at the lives' end, the court: the world's next frames and each life's dream of them, the state made by the fast steps or by the down pass. N's state is far gone by then (section 2); S paints the paddle and no ball.*

![A dream in the disc world](images/dream_discs.png)

*The same in the disc world.*

### 6. Cost

<!-- gen:cost -->
| Life | Parameters | Fast steps a tick | Minutes for 60,000 ticks | Ticks a second | Card |
|---|---|---|---|---|---|
| N, never given a frame, the court | 3,841,989 | 16 of 0.01 | 31 | 32 | RTX 4090 |
| S, sees (the control), the court | 3,841,989 | - | 7 | 150 | RTX 3090 |
| N, never given a frame, the discs | 3,841,989 | 16 of 0.01 | 67 | 15 | RTX 4090 |
| S, sees (the control), the discs | 3,841,989 | - | 12 | 85 | RTX 3090 |

A tick of N costs 17 passes of the net (one for the weights, 16 fast steps); the wrapped padding of the disc world halves the speed. A score of one checkpoint takes 10 to 40 seconds.

### 7. The readings

**The code, read independently beside the lives** (`exp_00149/review_code/report.md`; an agent with no part in the work, on the CPU, with tests of its own). Found right: no frame of the answer reaches a picture in either arm (two lives on worlds that differ from a tick on paint the same pictures up to that tick); no real frame is an input in N (no down pass in an N life); the transposes exact; the log's numbers what they are named; a checkpoint holds what the exam needs. Found, and what was done:

1. **The exam's reading of N is a state grown from empty in 64 ticks, not the life's state**, and it can come out better or worse than the life's: the reading of section 4 was added, and the exam's fast steps were changed (below).
2. **At the exam the fast steps were measured against the wrong size:** against the life's small usual gradient size an empty state's first steps all sit at the clamp and throw it far off; for a life that sees, which has no usual size, the size set anew at each start made the steps stall. Now, with learning off, a copy's steps of a window are measured against the life's usual size or, if larger, the copy's own first gradient of that window. Every score by the fast steps in this report was made after that change (one was not, until the report's reading found it: below). S's scores by its own down pass were made before it; the change does not touch the down pass, and one of them made again is the same number.
3. **A collapsed life is a dead state** (section 1; counted again). The reading's "not dead weights" fails a direct test (section 3).
4. **No test could see timing:** five broken versions of the code (the answer leaked into the picture among them) passed the tests. A test was added (two worlds that differ from tick 23 on: the pictures and states are the same up to tick 23 and differ at tick 24). The report's reader then wrote five broken versions from these descriptions and found two that still passed all 22 tests: the fast steps taken against the window a tick late, and a dream that never moves the state on. Two tests are added, and each of the two now fails one (24 tests).
5. **No arm paints the ball** (section 5). **A score did not say how its state was made:** it does now (`state_made`).
6. The S lives ran on the file as it stood at 21:51, before the options `--each`, `--leak` and `--act` were added (each leaves the model as it was when not given); the N lives of this report ran on the file kept in `exp_00149/src/`.

**The report, read independently:** `exp_00149/review/report.md`; an agent with no part in the work, with its own fast steps, dream loop and counts beside the project's model class and reader; the RTX 3090, no life over 20,000 ticks, the spare exams only. **Found right:** the plan's three readings applied as written and reported faithfully; every table it recounted, cell for cell, but for one stale score; the pilots' account, my misreading included; the account of the code's reading; the exam's change doing what is said; the net run forward no encoder (its own loop). **Found**, each counted again by me with code that is not the reader's (`shut149.py`, `cont149.py`, `floor149.py`, `more149.py`, `spare149.py`), and rewritten:

1. **"Why is known ... the fix is one word" was too strong** (section 3). The lives of this report never lost their gradient; the control has as many shut units; with the weights frozen a GELU state slides and a leaky one does not, which makes shut units the likely cause and does not show it for a life. My recount adds the court, where a frozen GELU state holds.
2. **The look compared the leaky lives with the GELU run that slid** and left out the run of the same setting that held (section 3): in life it shows no difference.
3. **"A dead state, not dead weights":** the second half fails a direct test (sections 1 and 3).
4. **Section 4 holds and more firmly** (10,000 frozen ticks; the fifth picture no nearer the next frame than the fourth), but **a dream fades and does not stand still**, "as a frame held still does" was one tick of 16 dreams, and the control hardly runs ahead either.
5. **In the court copy is a poor floor** (section 5): "predicts" and "at copy's level" say less than they seemed.
6. **One score was stale:** the disc control at 35,000 ticks by the fast steps had been made by the old exam code and kept by the Makefile's "skip if the file is there". It is moved to `first/SD_cross_stale3/` and made again (−10.269 became −2.338; the discs' "S by the fast steps" is now −3.212, was −4.534); no conclusion moves. Scores by the fast steps do not repeat to the last digit: three made a second time differ by up to .032 of next-frame skill and .027 of a share held.
7. **"Level with the net that sees or ahead over the first 10,000 ticks":** ahead for the first 5,000 only (section 2).
8. **"Its dream moves the paddle":** at three checkpoints of six (section 5).
9. **"Bounded from above by S" and "as these lives ended":** at equal ticks N with leaky units is level with S in the disc world, and N reads the same on the exam where the court life was in step (section 5).
10. **Smaller:** "half works" is "no" twice by the plan's readings; an expectation I had counted as met where the reading as set says "the scenery"; two broken versions of the code that the tests did not catch (two tests added); "most disc settings" was 8 of 16; the dead table's window of random frames is now named, and the earlier-models table's source.

**A control the report lacked, in its favour** (the reader's lives, read again from their logs): N with a state that never moves paints the scenery (section 2). **Where my count differs from the reader's:** the frozen disc life at 10,000 ticks slides less in my run (to 23.7 grey levels, the reader's to 26.2); the paddle's step from the fourth picture to the fifth is smaller by the project's whole-pixel reader; the control's dream on its own court leads the still frame by +.091 by the project's scoring (the reader's own count +.044). None changes a reading. **Not checked by the reader:** the `drift` part, the images beyond a look, which code the pilot lives ran on, another seed, a leaky life past 20,000 ticks, the control with leaky units. The parts rewritten after this reading were not read again.

## Against the readings set before any life

| The plan's reading | What was found |
|---|---|
| 1. Does N come into step while it lives (its picture over the last 10,000 ticks against the mean frame and copy) | The court: "the scenery" (the picture 14.7, the mean frame 14.3, copy 10.0). The discs: "follows the world" (27.6, 29.8, 16.8). Both lives were in step earlier and lost it (section 2) |
| 2. The next frame with learning off, on the exam | N by the fast steps: "does not predict the next frame of a new world" (−.711) in the court, "does not predict the next frame of a new world" (−1.530) in the discs. N by the down pass: −22.689 and −79.619. S by the down pass: "predicts the next frame of a new world" in the court (+.224; under the last frame without its ball, +.289), "does not predict the next frame of a new world" in the discs (−.371). S by the fast steps: −.333 and −3.212 |
| 3. The dream with learning off (the thing held at dreamed tick 4 over the still frame by more than .10) | The ball: "no" for every life (no arm paints it). The paddle, which the plan did not name: S "the dream moves the paddle" (+.143 over the still frame; over .10 at three checkpoints of six), N "the dream does not move the paddle" (−.171). The food: S "the dream does not move the food" (−.005), N "the dream does not move the food" (−.018) |
| The owner's question: real frame, encode, bottleneck, reverse encode, frame + 1, with learning off | With the fast steps as the encoder and a sound state: the frame comes back, in step, for 10,000 ticks, and the next frame is not ahead of the last (section 4; two short lives). With the net run forward as the encoder: nothing. A dream from a state in step fades within about 8 ticks |

## My expectations (written in the task plan before any life)

- **N comes into step while it lives** (the court 2 chances in 3, the discs 1 in 2): by the reading as set, the last 10,000 ticks, the court is "the scenery" and the discs "follows the world": it failed in the court. Both lives were in step early, and I had not thought of their losing the step again. **"Predicts" (under copy)** 1 in 3: in no stretch of the court life or the disc life.
- **N with learning off and the fast steps, next-frame skill above 0 on the exam** (1 in 3): no. **Its dream moves a ball** (1 in 4): no.
- **N with the net run forward as the encoder works** (1 in 10): no.
- **S: next-frame skill above 0 in both worlds** (9 in 10): in the court only. **Its dream moves the ball** (2 in 3): no arm paints a ball; the paddle a little. **The disc world's food** (1 in 3): no.
- **S with the fast steps works about as well as with the down pass** (1 in 3): no, by both of the plan's readings.

## What it says

1. **The owner's scheme does what it was meant to do first: the world comes into a small state by backprop alone.** A net that is never given a frame, whose 768 numbers are only ever pushed by the gradient of its painting's error, paints the court's paddle and the disc world's discs within a few thousand ticks, sooner than the same net does when it is given the frames (and less well than that net from 6,000 to 7,000 ticks on). With a state that does not move the same life paints the scenery: the world is in the 768 numbers.
2. **As built it loses the step again, and why is not settled.** The first lives' collapse is understood: the state walks to where a layer of the up pass gives nothing, and a state with no gradient cannot be moved by gradient steps. The lives of this report are not that: their states keep a gradient to the end. What points to GELU's shut units as their cause too: units shut as the lives lose the step, and with the weights frozen a GELU state in step slides in the disc world where a leaky one holds for 10,000 ticks. What is missing: a leaky life longer than 20,000 ticks, and more than one run, since two GELU runs of one setting differ by more than the look could read.
3. **With learning off the fast steps are an encoder.** A sound state goes on following real frames for 10,000 ticks with the weights frozen. So "real frame to 768 numbers" can be done by letting the error bounce back, with no encoder weights of its own.
4. **What the scheme lacks is a way forward in time.** The state is corrected toward the frames it has been shown, and the up pass's fifth picture, trained to be the next frame, is no nearer the next frame than the fourth; when the real frames stop, the dreamed paddle fades within about 8 ticks. In vm-00140 the net itself went from frames to the next frame; here nothing does. The control, which is given the frames, hardly runs ahead either.
5. **The net run forward is not an encoder by itself.** One set of weights does not make the down pass the inverse of the up pass: for that the weights' rows would have to be near orthonormal, and nothing asked for it.
6. **768 numbers a frame, learnt from one tick at a time, is a weak world model even with real frames going in.** In the court the control is above copy by less than a still paddle with no ball is, and moves its paddle at three checkpoints of six; of new discs it predicts nothing. That is the most the scheme could have shown here.

## Next, for the owner's word

1. **Lives of 60,000 ticks with units that cannot shut (`--act leaky`), two runs an arm (my recommendation; no new code).** N in both worlds twice and the control once in each: six lives, about an hour and a half on the two cards. It says whether the scheme holds for a whole life when no unit can shut, which the look of 20,000 ticks could not, and gives the exam lives whose state is sound. Two runs, because two GELU runs of one setting differed by more than the look's lead.
2. **A way forward in time, the smallest first:** the up pass's fifth picture joined to the window and the state corrected toward that (the dream's own step) inside the life, so that the weights learn from states that have been moved on by their own prediction; or a small step on the 768 numbers (state to next state), which the owner has agreed to if the plain version fails.
3. **The forward encoder:** the down pass taught to give the state the fast steps form, on the model's own painted windows (still never given a real frame); or weights held near orthonormal.
4. **More than one tick to learn from:** the control with memory in its update, and a state that is a vector a cell (vm-00134 found one vector a frame too little for the discs).
5. **A loss that pays for small things** (the ball: 4 pixels), and a floor for the court that does not pay for the ball twice (the last frame without its ball) beside copy in every reading of it.

## Limits

- **One seed, one run a life.** Nothing here has a yardstick for what two runs differ by, and where one can be seen it is large: two GELU runs of one setting differ at 20,000 ticks by 7.3 grey levels of the discs' own frames. When a life with GELU loses its step is in part chance.
- **What rests on what:** that N comes into step early is carried by the pilots' short lives and four long ones; that it does not predict rests on four sets of weights; S is one run a world.
- **The cause of the slide is not shown for a life** (section 3). The test with frozen weights is one run a checkpoint: in the disc world four GELU checkpoints, one of them already sliding, and in the court four.
- **The look with leaky units is 20,000 ticks** and shows no difference in life from the better GELU run; what a sound N does with learning off rests on those two short lives. No control was run with leaky units.
- **The setting of the fast steps** came from two pilots of short lives, the first of which I misread; only 1, 4 and 16 steps a tick were tried, and 16 was the edge.
- **The exam's fast steps were changed after the code's reading** (what the usual gradient size is with learning off); the scores made before it are kept apart (`exp_00149/first/`). Scores by the fast steps do not repeat to the last digit (up to .032 of next-frame skill).
- **The reading of section 4 was added after results were seen** and is on the life's own world; sections 3 and 4 were extended after the report's reading, on its findings.
- **In the court copy is a poor floor,** and the plan's words "predicts" and "follows the world" were set on it.
- **The court's ball is not painted by any arm:** nothing here says anything about the ball.
- **The control is not an equal of the earlier models:** it learns from the newest tick only.
- **The parts rewritten after the report's independent reading were not read again.**

## Reproduction

```bash
cd visual-motor-agent/00149-one-net-both-ways
make pilot                                    # the first pilot: short lives of N of 10,000 ticks
make pilot2                                   # the second pilot: lives of 20,000 ticks; does a setting hold
make lives                                    # ND, NB (16 fast steps of .01, one usual size), SD, SB: 60,000 ticks
make score ARMS="NB ND SB SD" CARD=0          # every checkpoint on the exam, the arm's own way
make cross ARMS="NB ND SB SD" CARD=0          # the second half's checkpoints, the other way
make things                                   # the things in the kept pictures
make video                                    # exp_00149/videos/: the lives as kept, and learning off (a card for seconds)
make test                                     # tests/test_both_ways.py (no card): 24 passed
```

- **The lives first started** (the first pilot's setting, `ETA=0.03 EACH=1`) are kept in `exp_00149/first/`; the Makefile's lives are the ones run again.
- **The look with leaky units:** `both_ways.py life --config configs/W1_discs.json --steps 20000 --eta 0.01 --bounces 16 --act leaky -o exp_00149/pilot3/N_discs_leaky` (and the court).
- **Scratch scripts** (`exp_00149/scratch/`, from `dev/`): `after149.py LIFE ...` (the life going on with learning off; the RTX 3090), `dead149.py CKPT ...` (the gradient at a carried state; no card), `things149.py` (the kept pictures read; minutes a life), `frames149.py` (the dream strips' frames), `gen149.py` (every table), `fill149.py` (the numbers the prose quotes), `build149.py` (this file from its parts), `fig149.py` (the pictures), `common149.py` (the lives and the plan's words).
- **Made after the report's independent reading,** its findings counted again (`exp_00149/scratch/`, from `dev/`): `shut149.py` (every checkpoint: shut units, the state's gradient, the pictures' answer to the state; no card), `cont149.py LABEL RUN STEP TICKS [empty] [one]` (a checkpoint going on with the weights frozen, from its carried state or an empty one: `cont149_queue.sh` has the 25 runs; both cards), `floor149.py` (the court's floors beside copy; no card), `spare149.py` (the control's court life on three spare exams and its own court, the project's scoring; a card), `more149.py` (the reader's other findings from the logs and scored files).
- **The numbers of this report counted again** from the logs and the scored files by a script that shares no code with those above (`check149.py`, which reads the tables' cells out of this file): 1,812 checks over 33 tables, none failed (`exp_00149/scratch/checks149.txt`). For the tables of `after149.py`, `dead149.py`, `things149.py`, `shut149.py`, `cont149.py`, `floor149.py` and `spare149.py` it checks that the report quotes those scripts' output rightly; it does not make their counts a second time (the last four are themselves my second count of the independent reader's).

## Files

- `README.md`, `Makefile`, `images/` (`lives.png`, `dream_court.png`, `dream_discs.png`).
- Videos (made on the owner's question of 2026-12-10, "is there a video?"; `make video`; no new life): `exp_00149/videos/life_court.mp4`, `life_discs.mp4` (the report's lives as kept: the world beside the picture of each tick's frame made before the frame is used, N and S side by side; the first and the last 160 ticks one by one, every 60th between) and `off_court.mp4`, `off_discs.mp4` (learning off: the look's leaky checkpoint at 20,000 ticks goes on in its own world with the weights frozen; four times over, 64 ticks of following real frames by the fast steps and then a dream of 16 ticks beside the world as it went on and the last real frame held still). The frames of the last two are made by `scratch/video149.py` as `cont149.py` runs a checkpoint on. They are a sample of what section 4 counts (`videos/off_court.json`, `off_discs.json`: the project's reader on the frames shown): over the court film's 256 followed ticks the paddle is within 2 px in the state's picture of the frame just shown in .945 of them and in its picture made before the frame in .777; in its four dreams the paddle is found up to dreamed tick 7 and in none from tick 8 on; in the disc film's four dreams the discs turn to blurs (a food disc is within 2 px of its true place at one dreamed tick of one dream).
- The plan: `../tasks/00162-one-net-both-ways.md` (with dated notes of every change made on the way).
- Code: `dev/both_ways.py`, `dev/tests/test_both_ways.py`.
- Outputs: `~/data/research/visual-motor-agent/exp_00149/`: the four lives (`<arm><world>_s1`: checkpoints, `metrics.jsonl`, `pred_frames.npz`, the scores in `wm/`), `pilot/`, `pilot2/`, `pilot3/` (the look with leaky units), `first/` (the lives first started and the scores made before the exam's fast steps were changed), `review_code/` (the code's independent reading), `src/` (the code as the N lives ran it), `scratch/`, `review/` (the report's independent reading: `report.md`, its scripts, outputs and three control lives).
