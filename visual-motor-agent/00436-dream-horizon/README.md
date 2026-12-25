# vm-00436 · How far can Ramp imagine the cursor game?

**Complete · 2026-12-25.** Source `exp/vm-00436` · [Plan](../tasks/00451-dream-horizon.md) · [Reproduce](Makefile)

**Four useful commands, one reliable cursor position with the scenery supplied, zero reliable whole boards.** Those horizons hold on open boards and familiar clear routes at a 90% cutoff. With a mandatory detour, all three fall to zero. The frozen student often reaches its target even as the decoded scene falls apart.

[Watch the comparison](/home/user/data/research/visual-motor-agent/exp_00436/videos/forecast.mp4) · [Board and click counts](/home/user/data/research/visual-motor-agent/exp_00436/summary.json) · [Actions and movement](/home/user/data/research/visual-motor-agent/exp_00436/motion.json)

## Can the forecast replace a real observation?

We froze the [12-block Ramp student after one million demonstrations](../00435-grown-practice/README.md) and its shared vision. Each game starts with 24 copies of the initial image. The student predicts two latent codes together, four frames of command squares and four of the resulting board. We append both codes to its six-code history, discard the two oldest and repeat for 12 decisions. The first 24 frames are the only observations. Nothing trains.

Separately, we execute the brightest predicted command in the simulator. We score the resulting cursor, target and obstacle up to but excluding a successful click. After that click a random target could appear. Incorrect clicks, collisions and repeated actions still count. The model chooses its own actions, so this test cannot tell us what it would predict for an alternative action chosen by a planner.

## Whole boards lose accuracy quickly

The planned reliability rule requires at least 90% of eligible games to have no mistake from step one through the current step, with at least 30 games at every step. Each entry below counts uninterrupted matches. The last column counts first targets actually clicked within 12 decisions, regardless of image accuracy.

| Initial scene | Exact at 1 | Exact through 2 | Exact through 3 | Target clicked |
|---|---:|---:|---:|---:|
| Open board | 128/180 (71.1%) | 5/161 (3.1%) | 0/126 | 143/180 (79.4%) |
| Familiar clear route | 438/672 (65.2%) | 16/571 (2.8%) | 0/433 | 591/672 (87.9%) |
| Forced detour | 43/144 (29.9%) | 1/144 (0.7%) | 0/144 | 0/144 |

We averaged each set of four board frames and matched each 7×7 tile to the closest of five templates by squared error. An exact board requires the correct unique cursor, target, obstacle or absence thereof, and a readable command. There were no command ties before a successful click. **Sharp reference templates failed even on real boards passed through vision alone** (0/996). A blurred ring can resemble a solid obstacle. Before running, we added a second reader with references from isolated tiles passed through frozen vision at each position. This reader recovered 987/996 reconstructed starting boards (180, 668 and 139 respectively). It supplies the table above. Neither reader was fitted to rollout outcomes.

![Exact and uninterrupted accuracy by decision for the sharp and vision-calibrated reference tiles](images/accuracy.png)

The calibrated reader got 609/996 whole boards correct on step one and 31/876 on step two, including nine recoveries. It found no exact boards from step three onward. Of 734 successful clicks, only 76 followed a completely correct sequence of decoded boards (16 open, 60 familiar). On the 144 detours, the cursor never reached the target. Of 1,728 commands, 285 moved it, 395 hit an obstacle or boundary, and 1,048 clicked in the wrong location. None of the stationary outcomes matched the entire decoded board.

## What survives when the image deteriorates?

Two exploratory checks use the same saved forecasts. They help separate a useful sequence of moves from faithful simulation.

**Supply the static scene.** Keep the initially observed target and obstacle fixed, assume exactly one cursor and choose the legal cursor cell that best fits the forecast. This uses no simulator updates. Even a poor picture gets a guess unless there is a tie. On open boards the cursor was right in 180/180 games at step one and 58/161 through step two. Familiar routes gave 671/672 and 224/571. Detours gave 57/144 and 5/144. Only the first step on the two easier sets cleared 90%.

**Check the commands directly.** A move must shorten the remaining legal route by one. A click must happen when due. At each step include all starts whose shortest solution including the click is at least that long. This denominator is fixed by the starting layout, so an early mistake cannot remove a difficult example. Every preceding command must also pass.

| Optimal commands through step | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Open board | 180/180 | 180/180 | 161/161 | 116/126 | 73/98 |
| Familiar clear route | 672/672 | 672/672 | 570/571 | 422/432 | 252/289 |
| Forced detour | 85/144 | 35/144 | 14/144 | 1/144 | 0/144 |

The student's commands can stay useful for four decisions (32 frames) on the easier routes. In the original open-board probe with real feedback it clicked the first target on all 180 starts. Removing feedback cost 37 successes here. Detours already failed with real feedback. The examples in the video show the first longest pre-click trajectory in each group, deliberately emphasizing long failures.

## Scope and verification

The open boards use the first targets from 180 held pairs. Familiar routes use the first demonstrated starting layout for each of 672 eligible cursor–goal pairs. Forced detours use the 144 reserved straight-line obstructions. These are fixed probes of one checkpoint. The groups differ in difficulty and overlap with practice. No closed exam was opened. The coarse visual readout can miss information still present in hidden states.

An independent verifier regenerated starts, commands and simulator paths, checked both tile readers and all 5,395 scored boards, and matched all 324 comparable opening command patches byte for byte against vm-00435. An independent shortest-path count and cursor fit matched the exploratory tables.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00436/tag-verification.log) passed 84 tests, the simulator and board audits and all 324 archived opening comparisons. It regenerated all forecasts, scores, graphics and video byte for byte.

## Next

First compare a fresh real observation after every move with feeding back predicted codes, on the same starts and actions. Then test explicit action conditioning so we can ask what happens after two different moves from one board. A collision test should check whether the predicted cursor stays put when commanded into an obstacle.
