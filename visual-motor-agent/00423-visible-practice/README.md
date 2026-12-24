# vm-00423 · Does a familiar obstacle make detours easier to learn?

**Complete · 2026-12-24.** Source `exp/vm-00423` · [Plan](../tasks/00438-visible-practice.md) · [Previous comparison](../00422-cursor-obstacles/README.md) · [Makefile](Makefile)

**Seeing the obstacle during demonstrations largely removed its distracting effect. Explorer learned a few stable detours and became more successful after horizontal collisions. Both models lost much of the original game.** At the end, unassisted Explorer solved 114 of 360 obstacle layouts, compared with 1 in vm-00422, and 31 of 144 forced detours. It kept 45 of 180 empty-board pairs. Ordinary solved no forced detours at any checkpoint.

[Explore the games](/home/user/data/research/visual-motor-agent/exp_00423/comparison.html) · [Watch the comparison](/home/user/data/research/visual-motor-agent/exp_00423/videos/forecast.mp4) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00423/summary.json)

![Visible practice, paired obstacle tests and empty-board retention](images/accuracy.png)

## The one change during teaching

The previous study introduced the gray square when autonomous play began. The new study included it from the first demonstration. We used the exact [vm-00411 Ordinary](../00411-cursor-squares/README.md) starting weights, empty Adam moments, sequence of 100,000 demonstrated decisions, cursor and target positions, resets and noisy command lights. Each frame differed only in the 49 pixels of a 7 × 7 gray tile. The task generator drew an obstacle away from the entire horizontal-first route. It stayed fixed until a click changed the target or a new demonstration started. All 22,798 clicks produced a replacement tile. **The teacher never demonstrated a collision or a detour.**

All 72 reserved target–block combinations were excluded from teaching and live play, including the outcome immediately following each click. The original vision model was frozen. The demonstration rate was 0.00003. We branched the resulting predictor and its Adam state into the same two autonomous conditions as vm-00422, each with 100,000 decisions and a learning rate of 0.000003.

## Does the gray square still disrupt a clear route?

On 180 original held starts we put a reserved obstacle next to the goal, leaving the usual route open. Each first target gets 12 decisions with identical command-light noise on the empty board and the board with the off-route tile. These games measure whether a visible tile interferes with a known route. We ran exactly the same new test on archived vm-00422 weights. Learning and familiarity were disabled throughout testing.

**Before autonomous play, successful first clicks went from 21 to 179 of 180.** Visible practice gained 158 successes and lost none. It passed both planned cutoffs of 144 successes and 18 additional successes. The first command matched the teacher on all 180 boards. Both initial models completed both empty-board targets on all 180 starts.

Empty counts the first target with the block absent. Clear counts it with the block off the path. Shortest means completion without extra moves. Changed counts first commands differing from the same model on the empty board. Early click counts Click as the first command when the cursor is away from the target.

| Study | Model | Decisions | Empty | Clear | Shortest | Changed | Early click |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 422 | Initial | 0 | 180 | 21 | 17 | 138 | 107 |
| 423 | Initial | 0 | 180 | 179 | 179 | 0 | 0 |
| 422 | Ordinary | 75k | 13 | 0 | 0 | 73 | 180 |
| 423 | Ordinary | 75k | 66 | 60 | 56 | 1 | 0 |
| 422 | Ordinary | 100k | 8 | 0 | 0 | 51 | 180 |
| 423 | Ordinary | 100k | 29 | 9 | 6 | 9 | 0 |
| 422 | Explorer | 75k | 117 | 30 | 13 | 72 | 0 |
| 423 | Explorer | 75k | 131 | 119 | 59 | 7 | 0 |
| 422 | Explorer | 100k | 39 | 13 | 2 | 22 | 0 |
| 423 | Explorer | 100k | 95 | 86 | 54 | 7 | 0 |

Start 1 in the control illustrates the difference. With the same cursor, target and harmless obstacle, the earlier model clicked in place 12 times. After visible practice the model moved right five times, down once and clicked. This check isolates behavior at the first checkpoint, before the two autonomous trajectories could diverge. The advantage diminished over time. Explorer finished at 86 of 180 with a clear path and Ordinary at nine.

## Can the model use the obstacle to choose a route?

The 360 single-target games include 324 in which the tile obstructs the old route and 36 where it does not. Of the obstructed starts, 144 force a two-step detour because the block lies directly between the cursor and goal. Clean detours finish without bumping into the block. In the 36 paired tests, switching the block to the opposite side changes which of two direct moves is available. **First** requires a correct direct opening on both layouts. **Three** requires a successful click in three decisions on both. Empty pairs count both targets out of the 180 original held games.

| Model | Turns | All / 360 | Obstructed / 324 | Detour / 144 | Clean detours | First / 36 | Three / 36 | Empty pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial | 0 | 46 | 10 | 0 | 0 | 0 | 0 | 180 |
| Ordinary | 500 | 48 | 12 | 0 | 0 | 0 | 0 | 180 |
| Ordinary | 3k | 52 | 16 | 0 | 0 | 0 | 0 | 180 |
| Ordinary | 6k | 52 | 16 | 0 | 0 | 0 | 0 | 180 |
| Ordinary | 12k | 48 | 12 | 0 | 0 | 0 | 0 | 180 |
| Ordinary | 25k | 49 | 13 | 0 | 0 | 2 | 0 | 180 |
| Ordinary | 50k | 56 | 20 | 0 | 0 | 4 | 0 | 180 |
| Ordinary | 75k | 17 | 8 | 0 | 0 | 0 | 0 | 18 |
| Ordinary | 100k | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| Explorer | 500 | 54 | 18 | 0 | 0 | 0 | 0 | 178 |
| Explorer | 3k | 80 | 44 | 7 | 1 | 0 | 0 | 161 |
| Explorer | 6k | 76 | 40 | 4 | 1 | 2 | 0 | 159 |
| Explorer | 12k | 80 | 44 | 9 | 8 | 10 | 5 | 159 |
| Explorer | 25k | 80 | 44 | 8 | 6 | 11 | 5 | 159 |
| Explorer | 50k | 131 | 97 | 51 | 32 | 7 | 1 | 124 |
| Explorer | 75k | 125 | 98 | 44 | 28 | 1 | 0 | 92 |
| Explorer | 100k | 114 | 93 | 31 | 15 | 1 | 0 | 45 |

**Neither model passed the planned anticipation or retention tests.** Each scored zero three-turn pairs at both late checks. Explorer did finish both layouts in 14 of the 36 pairs at 100k when allowed the full 12 decisions per game. In all 14 it hit the block in at least one layout. That distinction matters for separating recovery from advance planning.

The plan required at least 18 three-turn pairs with a gain of nine from the starting score at **both** 75k and 100k. Empty-board retention required 144 pairs at both checks. We also looked for at least four more three-turn pairs with Explorer than with Ordinary at both checks.

### Comparison with the earlier training

Each cell reads **vm-00422 → vm-00423**. Both studies used the same frozen test games, lighting and command reader. The columns count games with an obstacle, forced detours, paired three-turn successes and complete empty-board pairs, respectively.

| Model | Turns | All / 360 | Detour / 144 | Three / 36 | Empty pairs / 180 |
| --- | --- | --- | --- | --- | --- |
| Initial | 0 | 6 → 46 | 0 → 0 | 0 → 0 | 180 → 180 |
| Ordinary | 75k | 0 → 17 | 0 → 0 | 0 → 0 | 0 → 18 |
| Ordinary | 100k | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 5 |
| Explorer | 75k | 22 → 125 | 4 → 44 | 1 → 0 | 76 → 92 |
| Explorer | 100k | 1 → 114 | 0 → 31 | 0 → 0 | 6 → 45 |

### Which successes lasted?

The directions in **Three by direction** are upper left, upper right, lower left and lower right relative to the cursor, nine pairs each. Both by 12 counts pairs completed within the full per-game limit. Recovered counts successful games among those with a block collision. Empty first and Familiar pairs use the original empty-board tests.

| Model | Turns | Three by direction | Both by 12 | Recovered | Games with collision | Empty first | Familiar pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Initial | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 288 | 180 | 180 |
| Ordinary | 3k | 0 / 0 / 0 / 0 | 0 | 2 | 294 | 180 | 180 |
| Ordinary | 12k | 0 / 0 / 0 / 0 | 0 | 0 | 293 | 180 | 180 |
| Ordinary | 25k | 0 / 0 / 0 / 0 | 0 | 0 | 288 | 180 | 180 |
| Ordinary | 50k | 0 / 0 / 0 / 0 | 2 | 2 | 276 | 180 | 180 |
| Ordinary | 75k | 0 / 0 / 0 / 0 | 0 | 0 | 227 | 66 | 24 |
| Ordinary | 100k | 0 / 0 / 0 / 0 | 0 | 0 | 196 | 29 | 4 |
| Explorer | 3k | 0 / 0 / 0 / 0 | 5 | 13 | 254 | 171 | 173 |
| Explorer | 12k | 0 / 0 / 0 / 5 | 8 | 4 | 233 | 170 | 164 |
| Explorer | 25k | 0 / 0 / 0 / 5 | 10 | 5 | 222 | 170 | 164 |
| Explorer | 50k | 0 / 0 / 0 / 1 | 8 | 32 | 159 | 148 | 133 |
| Explorer | 75k | 0 / 0 / 0 / 0 | 9 | 32 | 163 | 131 | 87 |
| Explorer | 100k | 0 / 0 / 0 / 0 | 14 | 36 | 135 | 95 | 35 |

At 12k and 25k Explorer solved 80 obstacle games each time. Of those, 70 solutions persisted, ten were lost and ten appeared. All five paired three-turn successes at each check involved a goal down and to the right.

The following example was selected after reviewing the early results. In the viewer, choose **Straight route blocked** and start **47** (obstacle game 119). The cursor starts two cells directly above the target. The tile immediately below it blocks Down. Each letter is one executed command. C is Click. Both models use their own predictions without learning or help.

| Turns | Ordinary | Explorer |
| --- | --- | --- |
| 0 | DDDDDDDDDDDD | DDDDDDDDDDDD |
| 3k | DDDDDDDDDDDD | LDDRC |
| 6k | DDDDDDDDDDDD | LRDLRDLDDRC |
| 12k | DDDDDDDDDDDD | LRDLRDLDDRC |
| 25k | DDDDDDDDDDDD | LDLRDRC |
| 50k | DDDDDDDDDDDD | LCCCRDLCCCRD |
| 75k | LLRLRLRLRLRL | LCRDLCRDLCRD |
| 100k | LLRLRLRLRLRL | LCCRULCCCCCC |

Explorer initially kept trying Down. At 3k it stepped left before touching the block, then went down twice, right and clicked. This was the only one of its seven successful forced detours at 3k without hitting the block. The other six involved a collision.

Start **37** in the same test illustrates a more stable route. Explorer pushed Left 12 times through the 25k check. At 50k, 75k and 100k it chose Left, Up, Left, Left, Down, Click. This was one of 15 shortest successful detours common to those three checks, all toward goals on the left.

At 25k all eight detour successes had the goal below. At 50k all 51 were horizontal, 28 left and 23 right. None of the earlier eight remained. Of the 51, 37 remained at 75k and 20 at 100k. The final 31 were 20 left and 11 up. These counts use the same layouts at each checkpoint.

### Did the learned model change its response after a collision?

In a [supplementary comparison](../dev/cursorpractice_response.py) we selected existing frozen games where Explorer hit the obstacle on its first turn at both zero and 100k. The model saw the same initial history, chose the same command, received the same noisy confirmation and faced the same unchanged board. There were 76 such starts among 98 initial and 77 final opening collisions. Learning and familiarity were off.

| Checkpoint | Changed command on turn two | Moved on turn two | Clicked within 12 turns |
| --- | --- | --- | --- |
| Before autonomous play | 1/76 | 1/76 | 0/76 |
| After 100k turns | 63/76 | 53/76 | 25/76 |

**All 63 changes were to Up** after trying Left or Right. On the six matched vertical collisions the model still repeated its move. The change is in the learned predictor, but this comparison cannot distinguish a general response to collision from a directional habit. Choosing a different command was often insufficient to finish the game. The subset was selected after seeing the results and excludes starts where the later model no longer hit the block on turn one. It measures recovery on those matched starts only.

![Forced detours by direction and checkpoint](images/detours.png)

The [detour chart](../dev/cursorpractice_detours.py) follows each of the same test layouts across training. A colored cell means the target was clicked. The two colors distinguish recovery after a block collision from a successful route without one. The chart allows extra moves and visits to the walls.

## What happened during autonomous learning?

The two learners used the same 24-frame context, eight predicted frames and 64 × 64 observations. The first four predicted frames supplied five command scores. Ordinary took the brightest mean patch. Explorer subtracted 0.18 times the fading visit count of each previously observed destination, with a half-life of four decisions. Untried actions were unpenalized. This memory cleared with each new target. The world showed the selected command on the original board for four frames and the real outcome for four frames. Each decision produced one dense update. There was no reward, corrective teacher or replay.

The game chose between on-route and off-route obstacles with equal probability. Clicking successfully kept the cursor and recent history and changed both target and block. After 12 unsuccessful decisions the game reset. Seeds and random draw rules were shared, but different decisions led to different histories and subsequent games. The following live rates count hits out of attempts completed by a click or a timeout. A miss is a click in the wrong place. Wall and Block count attempts to leave the board and enter the obstacle.

| Model | Previous hits | New hits | Overrides | Misses | Wall | Block |
| --- | --- | --- | --- | --- | --- | --- |
| Ordinary | 19/8,345 (0.2%) | 4,042/10,741 (37.6%) | 0 | 0 | 6,008 | 51,268 |
| Explorer | 3,345/9,784 (34.2%) | 7,602/11,588 (65.6%) | 8,039 | 2,992 | 5,252 | 4,961 |

On route counts live hits when the obstacle lay along the usual path at the start. Recovered counts resolved attempts with a collision that ended successfully. Repeat counts original proposals to repeat a blocked command among turns immediately after a collision with time left. Redirected counts those repeats replaced by the controller. Moved next counts movements of the cursor on the following turn.

| Model | On route | Recovered | Repeat | Redirected | Moved next |
| --- | --- | --- | --- | --- | --- |
| Ordinary | 1/5,360 (0.0%) | 0/4,772 (0.0%) | 46,495/46,495 (100.0%) | 0 | 0/46,495 (0.0%) |
| Explorer | 3,105/5,786 (53.7%) | 1,896/3,947 (48.0%) | 2,111/4,862 (43.4%) | 2,111 | 4,052/4,862 (83.3%) |

Explorer proposed repeating the blocked action on 574 of 721 opportunities in the first 10k and 10 of 313 in the last 10k. The controller redirected all 2,111 proposed repeats over the run. Ordinary proposed a repeat on all 46,495 opportunities. Later play visited different positions, so the matched frozen check above is more informative about the learned response than the live trend alone.

Each row below covers the preceding 10,000 decisions. Hits and failures count in the interval when resolved.

| Through | Ordinary hits | Block | Misses | Overrides | Explorer hits | Block | Misses | Overrides |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10k | 580/1,175 | 6,278 | 0 | 0 | 927/1,245 | 731 | 182 | 1,310 |
| 20k | 610/1,192 | 6,227 | 0 | 0 | 973/1,268 | 684 | 109 | 1,010 |
| 30k | 624/1,200 | 6,144 | 0 | 0 | 996/1,265 | 670 | 113 | 915 |
| 40k | 600/1,189 | 6,234 | 0 | 0 | 979/1,258 | 632 | 105 | 805 |
| 50k | 591/1,182 | 6,300 | 0 | 0 | 844/1,178 | 516 | 56 | 404 |
| 60k | 595/1,182 | 6,038 | 0 | 0 | 686/1,129 | 432 | 217 | 602 |
| 70k | 150/927 | 3,718 | 0 | 0 | 634/1,091 | 339 | 439 | 614 |
| 80k | 149/927 | 3,744 | 0 | 0 | 646/1,087 | 328 | 329 | 558 |
| 90k | 74/885 | 3,337 | 0 | 0 | 471/1,036 | 309 | 574 | 908 |
| 100k | 69/882 | 3,248 | 0 | 0 | 446/1,031 | 320 | 868 | 913 |

### Predicting a stationary cursor

On frozen games, average the nine cross pixels at the old cursor position across the four forecast outcome frames. As in vm-00422, brightness above 102.5 counts as predicting the cursor will stay. The columns compare actual block collisions with actual cursor moves. A dash means no such decisions. A weak or blurred cross can fall below threshold. The model forecasts one joint action and outcome, and was never asked to simulate counterfactual actions.

| Model | Turns | Stay on collision | False stay on movement |
| --- | --- | --- | --- |
| Initial | 0 | 0/3,058 (0.0%) | 0/582 (0.0%) |
| Ordinary | 75k | 0/2,445 (0.0%) | 0/1,275 (0.0%) |
| Ordinary | 100k | 0/2,104 (0.0%) | 0/1,425 (0.0%) |
| Explorer | 75k | 0/988 (0.0%) | 0/1,497 (0.0%) |
| Explorer | 100k | 0/562 (0.0%) | 0/1,486 (0.0%) |

## Checks and scope

- [Teaching](../dev/cursorpractice_train.py) and [independent audit](../dev/cursorpractice_audit.py). The auditor reconstructed 100,000 demonstration histories, the 300,000 source clips, all tile placements and the exact initial state. It checked seven weight and optimizer snapshots and replayed updates 1, 6 and 100,000. The light seed was 42601 and tile seed 43801.
- [Live learning](../dev/cursorpractice_live.py) shares the [vm-00422 loop](../dev/cursorblock_train.py). Layout and lighting seeds were 43701 and 43702. [Verification](../dev/cursorpractice_verify.py) reconstructs actions and checks sampled predictions and boundary updates. [Frozen tests](../dev/cursorpractice_eval.py), [independent scoring](../dev/cursorpractice_check.py), [comparisons](../dev/cursorpractice_scores.py) and [viewer](../dev/cursorpractice_media.py) use the original byte-rounded reader during tests. Live decisions use unrounded predictions.
- One initialization, one practice sequence and one stream per condition. The two models share a common checkpoint at zero. Test layouts share positions and put the block near the target. Repeated evaluations use the same open games and noise. The closed exam stayed sealed. The paired counts and example histories describe this setting. They do not establish performance on a new map, another tile style or multiple obstacles.

From this folder use an empty output directory and the project CPU and GPU environments. The inputs are the vm-00222, vm-00411 and vm-00422 archives. DATA may point to a different archive root. Training uses the 4090 and evaluation the 3090 in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run
../dev/venv/bin/python -B ../dev/cursorpractice_detours.py --out "$OUT"
../dev/venv/bin/python -B ../dev/cursorpractice_response.py --out "$OUT"
~~~

A clean export of `exp/vm-00423` matched the source manifest and passed 147 tests. It verified the original initialization, the 100,000 demonstrated histories and sampled practice updates. It reconstructed the 200,000 autonomous actions from live predictions and checked sampled forecasts and Adam updates. It regenerated unassisted empty and blocked gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

First compare matched blocked and successful opening moves to see whether Up is specific to collisions. Then test whether the agent can retain all four directions by balancing the direction of the goal in the live stream. Keep the visible-practice checkpoint, Explorer, learning rate and obstacle rules fixed. Compare the exact detours kept across successive checks and the empty-board skill. Balanced positions will still allow unequal action frequencies, so report both.
