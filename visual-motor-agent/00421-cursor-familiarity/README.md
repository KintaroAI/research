# vm-00421 · Can familiarity help a slow learner explore without losing the cursor game?

**Complete · 2026-12-24.** Source `exp/vm-00421` · [Plan](../tasks/00436-cursor-familiarity.md) · [Short comparison](../00420-cursor-loops/README.md) · [Makefile](Makefile)

**The slower learning rate preserved the skill for 100,000 more decisions.** Both runs completed all 22,690 resolved live targets. On the fixed test they finished both targets on all 180 starts at each of the final three checks. The familiarity rule never changed a move in this stream. The two independently executed runs had identical recorded predictions, actions, errors and saved weights.

The separate frozen loop check did challenge the rule. With the already failed predictor, it increased the number of outcomes new to the current episode from 1,275 to 2,822 in 6,000 turns. It completed 101 of 560 targets. The earlier hard block on previously tried actions achieved almost the same result.

[Replay the decisions](/home/user/data/research/visual-motor-agent/exp_00421/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00421/videos/forecast.mp4)

![Comparison of live exploration and unassisted gameplay](images/accuracy.png)

## Two learning runs from the same point

We resumed [vm-00419 Lit](../00419-self-play/README.md) after 50,000 self-directed turns, including the simulator, frame history and Adam state. Earlier, the predictor had received 100,000 game demonstrations. All times here count self-directed turns only. **Slow** and **Fade** each trained for another 100,000 decisions at 0.000003, one tenth of the previous rate. They experienced the same episode draws (seed 43401) and lighting noise (43402). Only Fade applied the action penalty.

The model used 24 observed frames to forecast eight frames. The five command scores were the mean intensities of their 8 × 8 patches in the first four predictions. The world executed the selected move and rendered a noisy confirmation with 48 bright pixels per frame in the chosen square. It supplied the real board before and after the move. The model learned once per turn from those eight observed frames, with vision frozen. No teacher correction, reward or replay entered learning.

### What the penalty does

For the current board, remember the last outcome observed for each action tried there. Count visits to that outcome in the current episode, including the current observation, with a four-turn half-life. Subtract **0.18 × this count** from the predicted command brightness on a 0–1 scale. Unknown outcomes get zero penalty. Choose the brightest adjusted command. A tie costs one turn. The memory uses exact board pixels with the lights off. It clears at each episode reset, and a click can change the target within the episode. It uses no wall map or distance labels.

The setting was chosen so a quick revisit could overcome a typical winning margin. The rule affects the choice directly and can change subsequent learning through the experience that follows. It does not add a reward term to the loss.

## Retention without assistance

Both conditions had the following scores with learning and the penalty disabled. The Standard test uses the original byte-rounded reader. Live play uses unrounded predictions. First and both count clicks on 180 reserved starts with 12 actions per target. Move agreement compares every issued command with the horizontal-first policy after play. Familiar counts use a separate 180 starts. Aligned is the number of immediate clicks on 36 already aligned boards.

| Turn | First | Both | Move agreement | Familiar first | Familiar both | Aligned |
| --- | --- | --- | --- | --- | --- | --- |
| 50k | 180 | 180 | 1,783/1,783 | 180 | 180 | 36 |
| 56k | 180 | 180 | 1,783/1,783 | 180 | 180 | 36 |
| 60k | 180 | 180 | 1,783/1,783 | 180 | 180 | 36 |
| 75k | 180 | 180 | 1,783/1,783 | 180 | 180 | 36 |
| 100k | 178 | 177 | 1,774/1,790 | 180 | 180 | 36 |
| 125k | 180 | 180 | 1,783/1,783 | 180 | 180 | 36 |
| 140k | 180 | 180 | 1,783/1,783 | 180 | 180 | 36 |
| 150k | 180 | 180 | 1,783/1,783 | 180 | 180 | 36 |

At 100k, the archived original-rate Lit run solved 15 first targets and zero pairs. Slow solved 178 first targets and 177 pairs at that same turn. This comparison covers one matched continuation from an already trained model. Both slow runs exceeded the planned threshold of 144 first clicks at 125k, 140k and 150k. The 100k dip also shows why perfect play on the live stream does not establish perfect play everywhere.

## Where could familiarity intervene?

Each row covers the preceding 10,000 live turns. Cursor moves exclude clicks. A **new** outcome is an unlit board that has not yet occurred in this episode, including a new target after a click. A reversal means returning to the same board through a different one in two turns. Command counts are Up, Down, Left, Right and Click. Board error is mean squared pixel error on the four outcome frames, multiplied by 1,000. Results apply to both conditions.

| Through | Moves | New | Hits/resolved | Unchanged | Reversals | U / D / L / R / C | Board error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 60k | 7719 | 9991 | 2,281/2,281 | 0 | 0 | 1,905 / 2,011 / 1,855 / 1,948 / 2,281 | 3.5214 |
| 70k | 7767 | 9991 | 2,233/2,233 | 0 | 0 | 1,988 / 1,904 / 1,833 / 2,042 / 2,233 | 3.5176 |
| 80k | 7732 | 9992 | 2,268/2,268 | 0 | 0 | 1,970 / 1,988 / 1,796 / 1,978 / 2,268 | 3.5200 |
| 90k | 7745 | 9994 | 2,255/2,255 | 0 | 0 | 1,968 / 1,980 / 1,778 / 2,019 / 2,255 | 3.5204 |
| 100k | 7712 | 9992 | 2,288/2,288 | 0 | 0 | 1,939 / 2,035 / 1,727 / 2,011 / 2,288 | 3.5226 |
| 110k | 7730 | 9994 | 2,270/2,270 | 0 | 0 | 1,896 / 1,999 / 1,846 / 1,989 / 2,270 | 3.5204 |
| 120k | 7717 | 9997 | 2,283/2,283 | 0 | 0 | 1,900 / 1,997 / 1,793 / 2,027 / 2,283 | 3.5213 |
| 130k | 7722 | 9989 | 2,278/2,278 | 0 | 0 | 1,965 / 1,924 / 1,778 / 2,055 / 2,278 | 3.5209 |
| 140k | 7724 | 9991 | 2,276/2,276 | 0 | 0 | 1,984 / 1,960 / 1,811 / 1,969 / 2,276 | 3.5215 |
| 150k | 7742 | 9997 | 2,258/2,258 | 0 | 0 | 1,950 / 1,965 / 1,835 / 1,992 / 2,258 | 3.5197 |

All 100,000 executed commands matched the demonstration policy after the fact. No live board overlapped the 180 reserved first boards. The 72 repeated outcomes were successful clicks at the end of episodes. The game reset before another choice could be made from such a board. There were **zero decisions with a known successor for any command**. The rule was never in a position to favor a different move.

The planned exploration gain was at least 1,000 additional new outcomes in the last 10,000 turns, alongside sustained skill. Slow already produced 9,997 new outcomes (99.97%, rounded to 100.0% in the figure). The maximum possible gain was three. Observed gain was zero. This comparison establishes a ceiling on this stream and leaves the benefit during active learning unresolved.

## A separate test on a model that repeats

We put the failed 100k Lit weights into the same 50k game situation and froze them. Stuck was unassisted. Rescue used the fading penalty. Escape is the archived vm-00420 check with hard inhibition, which excludes tried commands until the list is exhausted. The three paths can reach different episodes in the same time. Hits count successes among attempts resolved in the interval. Board error uses the same scale as above.

| Run | Turns | Overrides | Moves | New | Reversals | Hits/resolved | Hit rate | Board error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stuck | 6,000 | 0 | 1222 | 1275 | 0 | 53/541 | 9.8% | 3.3992 |
| Stuck | Last 1,000 | 0 | 207 | 215 | 0 | 8/90 | 8.9% | 3.3999 |
| Rescue | 6,000 | 2797 | 3584 | 2822 | 39 | 101/560 | 18.0% | 3.6320 |
| Rescue | Last 1,000 | 469 | 591 | 464 | 4 | 17/94 | 18.1% | 3.6351 |
| Escape | 6,000 | 2803 | 3567 | 2844 | 39 | 101/560 | 18.0% | 3.6309 |
| Escape | Last 1,000 | 475 | 594 | 471 | 4 | 17/94 | 18.1% | 3.6374 |

In the viewer, compare **Stuck and Rescue at 50,006**. Both predict Right at about 0.422 and Up at 0.172. Right has just left the board unchanged. The two recent visits give a familiarity of about 1.841 and lower Right to 0.090. Rescue moves Up. This illustrates how the rule can escape a wall without learning where walls are. Neither run completes that first attempt.

On the original unassisted test both frozen runs still scored 15 first targets and zero pairs. The gain in movement came from action selection. More exploration did not guarantee better routes. The larger board error in Rescue also reflects that the forecast comes before an override, and the resulting trajectories differ.

## Supplementary paired playback

We added [this check](PLAYBACK.md) after seeing the interim control results. We replayed the same tests with the rule off and on at fixed weights. Overrides count changes from the model's own proposal along the assisted route. Starts count reserved games affected. Gains and losses compare outcomes on the same 180 starts. These tests never fed back into training.

| Weights at turn | Starts | Overrides | First off → on | Gains / losses | Both off → on | Gains / losses |
| --- | --- | --- | --- | --- | --- | --- |
| Stuck-56000 | 180 | 1100 | 15 → 32 | 17 / 0 | 0 → 5 | 5 / 0 |
| Slow-100000 | 3 | 3 | 178 → 180 | 2 / 0 | 177 → 180 | 3 / 0 |
| Slow-150000 | 0 | 0 | 180 → 180 | 0 / 0 | 180 → 180 | 0 / 0 |
| Fade-100000 | 3 | 3 | 178 → 180 | 2 / 0 | 177 → 180 | 3 / 0 |
| Fade-150000 | 0 | 0 | 180 → 180 | 0 / 0 | 180 → 180 | 0 / 0 |

The three recovered pairs at 100k all involved **one loop**. Starts 13, 24 and 137 reached cursor cell 9 with target 33. The model moved Left, then Right, then proposed Left again. One override to Down in each game resolved it.

For example, on start 137, the model alternated Left and Right for all 12 turns and timed out. On turn three it rated Left 61.34 and Down 61.02 on the 0–255 scale. Discounting the familiar outcome of Left made Down win. The assisted sequence was `LRDDDDCLUUUC`. It clicked the first target on turn seven and the second on turn twelve. Nothing in the rule specified that Down would help.

At 150k neither model needed any assistance. Slow and Fade have identical weights at each tested turn, so their rows duplicate the same observation. The already failed predictor also gained some clicks with assistance, but still solved just five pairs in 180 games. The 100k check was selected after seeing the dip. These are changes in behavior at fixed weights, with no evidence here that the model learned a better recovery strategy.

## Verification and limits

- The [trainer](../dev/cursorfade_train.py) preserved the original architecture and frozen vision. The Slow and Stuck prefixes reproduced vm-00420 through turn 56,000. The [independent simulator](../dev/cursorfade_verify.py) reconstructs the visit weights and action choices from the path and checks the saved states. The [GPU audit](../dev/cursorfade_audit.py) rebuilds observed clips, checks sampled forecasts and recomputes the first and last updates in each long run.
- [Evaluation](../dev/cursorfade_eval.py) and [scoring](../dev/cursorfade_scores.py) use the open games. The [viewer](../dev/cursorfade_media.py) contains the live paths and the unassisted tests. [Supplementary playback](../dev/cursorfade_playback.py) separately checks assisted routes. The closed exam stayed sealed.
- One fixed stream, one pretrained checkpoint per comparison, one decay setting and a deterministic, short game. The memory sees exact board repeats. A visual world with noise or a changing camera would require a tested similarity rule. The experiment does not establish long-term retention beyond this horizon or protection during task switches.

Run the [Makefile](Makefile) from this folder in the project CPU and GPU environments with the original PCI bus order. Use the vm-00222, vm-00419 and vm-00420 data archives. Set DATA to their parent if needed.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

Then follow [the additional playback command](PLAYBACK.md). Optimizer snapshots for continued training are under each trained arm's `optimizer/` folder.

A clean export of `exp/vm-00421` matched the source manifest and passed 107 tests. It reconstructed the 212,000 actions from live predictions and checked sampled forecasts and Adam updates. It regenerated assisted and unassisted frozen gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

Use a familiar game with occasional blocked moves during learning. Keep the same blocks across conditions and hide them from the controller. Measure time to leave a loop, successful detours and retained unassisted play after removing the blocks. This would give familiarity opportunities to act while a useful policy is still present.
