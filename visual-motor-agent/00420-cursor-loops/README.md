# vm-00420 · What makes a cursor keep pushing against a wall?

**Complete · 2026-12-24.** Source `exp/vm-00420` · [Plan](../tasks/00435-cursor-loops.md) · [Original self-play](../00419-self-play/README.md) · [Makefile](Makefile)

**Three outcomes came apart.** The ordinary model showed slightly lower pixel error on unchanged boards. An external rule could make it try a different move. Neither guaranteed a successful game. With the failed predictor frozen, temporarily blocking actions already tried on the current board increased cursor moves from 207 to 594 in the final 1,000 decisions. It still clicked just 17 of 94 resolved targets.

The best way we found to **preserve** the game in this short window was to reduce the learning rate tenfold. Starting from the 50k checkpoint, this continuation matched all 6,000 demonstration-policy moves without receiving any of them as labels. It finished both targets on all 180 fixed starts. Freezing the same checkpoint also worked. The experiment tests a known failure window, so we do not know how long the slower learner would stay effective.

[Inspect individual turns](/home/user/data/research/visual-motor-agent/exp_00420/comparison.html) · [Watch the comparison](/home/user/data/research/visual-motor-agent/exp_00420/videos/forecast.mp4)

![Behavior during play and unassisted fixed tests](images/accuracy.png)

## What changed

All eleven continuations used the same game and the same episode and lighting seeds. We restored the game at live turn 50,000 of vm-00419 Lit, including its current episode, 24-frame history and action memory reconstructed from that episode. There were 6,000 further decisions in each run. The game rendered the executed command with the original noisy square and supplied the real resulting board. The learner saw no teacher labels, reward or replay. It could predict the consequences of a move without having any preference for a particular outcome.

- **Normal** resumed the 50k weights and Adam state with learning rate 0.00003. **Frozen** made no further updates and **Slow** used 0.000003. **Mask** retained the latent loss but set the 1,280 direct command-pixel errors to zero, keeping the full pixel denominator.
- **Hold** stopped updating immediately before the update at 54,274. **Skip** omitted just that update, including moments and clocks. Both still executed the prediction on that turn. These are diagnostic interventions chosen with hindsight.
- **Try** remembered the commands executed on each distinct board during this episode. On returning to that board it chose the brightest untried command. After all five had been tried it cleared the list for that board. **Rest** skipped the entire update when the observed result matched a board already seen in the episode. **Both** applied both rules.
- **Stuck** loaded the already failed 100k Lit predictor with learning off. **Escape** used those identical frozen weights with the Try rule. We put both into the same 50k game situation as the other runs to test whether action selection alone could help.

Try and Rest compare the visible board pixels with the command strip off. A repeated Right on a succession of different boards is allowed. The rules never consult a wall map, distance, teacher command or future result to choose a move. Rest decides about learning after observing the result. Targets are drawn by episode number. Later turns can differ between runs as soon as their paths diverge.

## When did the loss of skill happen?

We reproduced all 6,000 original pre-action command predictions, actions, board transitions, resets and both recorded training losses exactly. We then stopped learning at each sampled checkpoint and played the original Standard test on the same 180 reserved starts. Each target allows 12 actions including the click. The first two score columns count starts out of 180. Move agreement compares all issued commands with a horizontal-first policy. Other routes can also succeed.

| After decision | First | Both | Move agreement |
| --- | --- | --- | --- |
| 50,000 | 180 | 180 | 1,783/1,783 |
| 54,000 | 180 | 180 | 1,783/1,783 |
| 54,273 | 176 | 170 | 1,771/1,829 |
| 54,274 | 170 | 156 | 1,752/1,896 |
| 54,275 | 164 | 142 | 1,753/1,986 |
| 54,276 | 146 | 111 | 1,661/2,124 |
| 54,277 | 118 | 73 | 1,356/2,170 |
| 54,278 | 107 | 63 | 1,268/2,172 |
| 54,280 | 83 | 42 | 917/2,201 |
| 54,284 | 41 | 11 | 455/2,212 |
| 54,300 | 23 | 1 | 229/2,236 |
| 55,000 | 15 | 0 | 197/2,217 |
| 56,000 | 15 | 0 | 197/2,217 |

Before the first live disagreement on turn 54,274, the model had already slipped to 176 first clicks. The next single update took it to 170. By the timeout at 54,284 only 41 remained. A local loop can happen with fixed weights. **Hold** alternated Left and Right six times in the failed episode, then kept the 176/180 first-click score. **Skip** also timed out and dropped to 11/180 by the end. The one update was not necessary for a broad collapse. Continuing to update on this stream made the local failure much more persistent.

## Can we change behavior without a goal?

The first four measures summarize live turns 55,001–56,000. A board change includes a cursor move or a new target after a click. **New** counts outcomes absent from the current episode so far. Targets count hits and timeouts in that interval. The final three columns come from separate frozen games with all inhibition turned off. The Standard game uses the original byte-rounded reader and noisy command feedback. Live turns use unrounded brightness.

| Run | Cursor moves | Board changes | New | Hits/resolved | First | Both | Move agreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Normal | 201 | 214 | 214 | 13/93 | 15 | 0 | 197/2,217 |
| Frozen | 770 | 1000 | 999 | 230/230 | 180 | 180 | 1,783/1,783 |
| Slow | 770 | 1000 | 999 | 230/230 | 180 | 180 | 1,783/1,783 |
| Mask | 210 | 216 | 216 | 6/87 | 7 | 0 | 42/2,182 |
| Hold | 777 | 1000 | 959 | 223/227 | 176 | 170 | 1,771/1,829 |
| Skip | 204 | 215 | 215 | 11/92 | 11 | 0 | 193/2,200 |
| Try | 570 | 570 | 475 | 0/84 | 0 | 0 | 214/2,160 |
| Rest | 438 | 457 | 415 | 19/97 | 20 | 1 | 226/2,245 |
| Both | 840 | 861 | 639 | 21/95 | 15 | 2 | 910/2,214 |
| Stuck | 207 | 215 | 215 | 8/90 | 15 | 0 | 197/2,217 |
| Escape | 594 | 611 | 471 | 17/94 | 15 | 0 | 197/2,217 |

Against Normal, Try, Rest and Both each exceeded the planned gain of 200 board changes per 1,000. Escape did the same against Stuck. **Both** made 861 changes but reached a new board only 639 times. All four missed the joint test of 80% live target completion and 144/180 unassisted first clicks. Only Frozen, Slow and Hold met both requirements. Escape and Stuck reproduced the same 100k frozen forecasts, as expected with identical weights and the action rule removed.

One useful example in the viewer is **Normal versus Both at 54,275**. Both runs had just gone Left and then Right, back to the starting board. Normal went Left again. Both proposed Left too, but that command had already been tried there. It went Up instead, then four steps Left and one Down, and clicked at 54,281. The detour solved that target. The last 1,000 turns show why that example alone would give an overly optimistic impression.

### Wall encounters

A post hoc check counted proposed moves that would hit a wall in the last 1,000 decisions. In Escape there were 763 such proposals. The rule redirected 453, of which 385 changed the board and 257 led somewhere new in the episode. It cannot avert every first collision because it has no wall map. The game positions below are used only for this retrospective check.

<details>
<summary>Recount blocked proposals, overrides, changes and new outcomes</summary>

~~~python
from pathlib import Path
import numpy as np

root = Path.home() / "data/research/visual-motor-agent/exp_00420/arms"
for name in ("Try", "Both", "Escape"):
    with np.load(root / name / "stream.npz") as game:
        before = game["before"][-1000:].astype(int)
        after = game["after"][-1000:]
        proposal = game["proposed"][-1000:]
        actual = game["actions"][-1000:]
        novel = ~game["repeated"][-1000:]
    r, c = np.divmod(before[:, 0], 6)
    blocked = ((proposal == b"U") & (r == 0) | (proposal == b"D") & (r == 5)
               | (proposal == b"L") & (c == 0) | (proposal == b"R") & (c == 5))
    changed = (before != after).any(1)
    rerouted = blocked & (actual != proposal)
    print(name, blocked.sum(), rerouted.sum(), (rerouted & changed).sum(), (rerouted & novel).sum())
~~~

</details>

### What replaced repetition?

A reversal is a two-move return to the same board through a different one. Repeated pairs count issuing a command previously used on that board in the episode. Overrides count choices changed by inhibition. Agreement counts are out of the last 1,000 moves before and after intervention. The last column counts executed commands in Up, Down, Left, Right, Click order.

| Run | Unchanged | Reversals | Repeated pairs | Overrides | Proposed agreement | Executed agreement | U / D / L / R / C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Normal | 786 | 0 | 706 | 0 | 87 | 87 | 0 / 0 / 0 / 987 / 13 |
| Frozen | 0 | 0 | 0 | 0 | 1000 | 1000 | 178 / 188 / 181 / 223 / 230 |
| Slow | 0 | 0 | 0 | 0 | 1000 | 1000 | 178 / 188 / 181 / 223 / 230 |
| Mask | 784 | 0 | 703 | 0 | 25 | 25 | 983 / 0 / 1 / 0 / 16 |
| Hold | 0 | 40 | 36 | 0 | 978 | 978 | 165 / 178 / 201 / 233 / 223 |
| Skip | 785 | 0 | 705 | 0 | 86 | 86 | 0 / 0 / 0 / 989 / 11 |
| Try | 430 | 5 | 4 | 243 | 71 | 115 | 425 / 98 / 358 / 60 / 59 |
| Rest | 543 | 42 | 507 | 0 | 130 | 130 | 732 / 0 / 22 / 227 / 19 |
| Both | 139 | 127 | 10 | 296 | 363 | 340 | 306 / 76 / 209 / 355 / 54 |
| Stuck | 785 | 0 | 704 | 0 | 87 | 87 | 0 / 0 / 0 / 992 / 8 |
| Escape | 389 | 4 | 10 | 475 | 96 | 141 | 306 / 140 / 25 / 508 / 21 |

Both had just 10 repeated board-command pairs but 127 immediate reversals. Forcing variety can turn wall pushing into oscillation. Rest also has a blind spot. Its first skipped update was at 50,679 after a successful click returned to a familiar board. This occurred before the original failure, so we cannot attribute its later outcome solely to skipping updates while stuck. Try first overrode a command at 54,275.

### Did the model predict the consequences?

These are mean squared pixel errors multiplied by 1,000 for readability. **Board** covers the four predicted outcome frames against the actual result, also split by whether the board changed. **Commands** covers all five predicted patches against the executed noisy display, including Mask. A dash means there were no unchanged outcomes. The forecasts preceded any override, so a change of action can itself create a disagreement with the predicted board.

| Run | Board | Changed | Unchanged | Commands |
| --- | --- | --- | --- | --- |
| Normal | 3.4255 | 3.4897 | 3.4081 | 41.6262 |
| Frozen | 3.5198 | 3.5198 | — | 41.6319 |
| Slow | 3.5200 | 3.5200 | — | 41.6875 |
| Mask | 3.4865 | 3.6154 | 3.4509 | 47.9145 |
| Hold | 3.5394 | 3.5394 | — | 41.9899 |
| Skip | 3.4255 | 3.4871 | 3.4087 | 41.6604 |
| Try | 3.6419 | 3.7402 | 3.5116 | 52.2381 |
| Rest | 3.6576 | 3.4877 | 3.8006 | 39.7834 |
| Both | 3.6249 | 3.5908 | 3.8362 | 54.9932 |
| Stuck | 3.3999 | 3.4321 | 3.3911 | 41.2500 |
| Escape | 3.6374 | 3.7833 | 3.4082 | 66.7013 |

Normal had lower average board error than Slow despite far fewer successful clicks. On Normal's own paths, unchanged results had lower error than changed results. These are different experiences, with many shared background pixels. We cannot rank route-finding ability by this error or infer that the network intended to get stuck.

## Whole window and limitations

The first disagreement below compares an executed move with the demonstration policy after the fact. **Overlap** counts distinct reserved starting boards encountered as either an observation or an outcome. The reset generator excluded them but a self-directed path could still enter them. Late fixed tests are comparisons on common starts, some no longer unseen.

| Run | Updates | First disagreement | First timeout | Hits/resolved | Overlap | Overrides |
| --- | --- | --- | --- | --- | --- | --- |
| Normal | 6,000 | 54,274 | 54,284 | 1,003/1,142 | 24 | 0 |
| Frozen | 0 | — | — | 1,379/1,379 | 0 | 0 |
| Slow | 6,000 | — | — | 1,379/1,379 | 0 | 0 |
| Mask | 6,000 | 54,326 | 54,337 | 1,009/1,144 | 26 | 0 |
| Hold | 4,273 | 54,274 | 54,284 | 1,355/1,366 | 0 | 0 |
| Skip | 5,999 | 54,274 | 54,284 | 1,001/1,141 | 24 | 0 |
| Try | 6,000 | 54,274 | 54,284 | 984/1,128 | 57 | 555 |
| Rest | 5,014 | 54,274 | 54,284 | 1,055/1,175 | 28 | 0 |
| Both | 5,382 | 54,274 | 54,340 | 1,035/1,156 | 48 | 508 |
| Stuck | 0 | 50,004 | 50,011 | 53/541 | 41 | 0 |
| Escape | 0 | 50,004 | 50,011 | 101/560 | 48 | 2803 |

Mask omitted the direct command term but retained command information in the encoded target and in the observation history. It diverged later and also collapsed. This does not rule out learning a board predictor separately from the command policy. The same predictor and frozen vision were used across conditions. One sequence per intervention, one chosen failure, exact board matches in a noise-free playfield and a short horizon limit generalization. The closed exam stayed sealed.

## Reproduction

The [trainer](../dev/cursorloop_train.py) uses the original [game and perception pipeline](../dev/selfplay_train.py). The [independent simulator](../dev/cursorloop_verify.py) checks commands, visible outcomes, reset schedules, learning gates, shared predictions, weights and the masked first loss. The [evaluator](../dev/cursorloop_eval.py) freezes the predictor and removes all interventions. The [scorer](../dev/cursorloop_scores.py) recounts trajectories from predicted squares. The [viewer](../dev/cursorloop_media.py) shows the live action and separate fixed tests.

Use the project CPU and GPU environments with the vm-00222 and vm-00419 archives. From this folder set DATA if needed and use the original PCI bus order with an RTX 4090 for learning and RTX 3090 for assessment.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

A clean export of `exp/vm-00420` matched the source manifest and passed 85 tests. It repeated all eleven continuations from the parent archive. The live trajectories, saved weights, unassisted tests, scores, chart, viewer and video reproduced byte for byte.

## Next

Run Slow over a longer matched stream. Separately test a temporary preference for actions whose observed outcomes have been new, decaying with time and restricted to the current context. Compare it with Try on time to leave repeated states, distinct outcomes, reversals and retained play. Keep exploratory actions out of the command learning target in a separate comparison so a forced detour does not become a demonstration.
