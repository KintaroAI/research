# vm-00282 · Following real changes in a continuous letter stream

**Complete · 2026-12-22.** Source `exp/vm-00282` · [Plan](../tasks/00297-crossing.md) · [Predictions](../dev/crossing_cache.py) · [Routing](../dev/crossing_run.py) · [Audit](../dev/crossing_check.py) · [Makefile](Makefile)

**Switching after one observed win had the fewest letter errors among the uninformed policies in all six settings.** A slower provisional switch passed its comparisons with two other cautious policies but lost to one win on every draw.

[Watch the first reversals](/home/user/data/research/visual-motor-agent/exp_00282/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00282/images/accuracy.png) · [All counts](/home/user/data/research/visual-motor-agent/exp_00282/summary.json)

![First reversal and costs across paces and burst lengths](images/accuracy.png)

## What changed

[vm-00278](../00278-provisional/README.md) perturbed feedback and provided a synthetic cue. Here we reuse four starting boards from the open histories of vm-00279. The actual board changes under the opposing rule and the next forecast starts from that changed board. There is no extra visual strip, reset or switch notification. The two frozen predictors from [vm-00279](../00279-suffix/README.md) observe the same 24 frames of pixels. A shifts all letters one position in reading order. D substitutes in place. The rules can change within the observation window.

Every seven frames the board advances. After seeing four copies of the current board (age three), each predictor forecasts the board seven frames ahead. Once that answer is on screen, compare the two rounded images by pixel mean squared error. The next forecast can use this evidence. At the first forecast every uninformed policy uses the **Suffix** choice, the smaller error when predicting the last eight observed frames from the earlier 16.

- **One, Two and Four** require that many consecutive wins to change the active predictor.
- **Supported** uses Four but accepts two wins if the suffix choice at each receipt agrees with the challenger. **Provisional** makes that same early change for prediction while keeping Four as a trusted reference. A contradictory outcome can undo the change immediately. **Delayed** uses the same provisional rule with suffix support eight decisions old.
- **Informed** chooses the predictor associated with the upcoming actual action. It sees the answer and is diagnostic only.

## Mean letter errors per 8,192 predictions

Each draw has 512 actions and 16 letters per action. We average over four starting boards, then over 128 paired draws. Stable visits last 48–80 actions and rapid visits 8–16, with the last visit truncated. Short reversals are 16 bursts of two or three opposing actions, 40 actions total. Long reversals start at the same places and last four or five, 72 actions total. They can overlap genuine switches. The opening history has three transitions under the starting rule.

| Pace | Reversals | Suffix | One | Two | Four | Supported | Provisional | Delayed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stable | None | 134.01 | **112.27** | 224.41 | 447.89 | 267.48 | 267.48 | 447.89 |
| Stable | Short | 682.55 | **577.03** | 1,114.22 | 1,016.95 | 1,165.56 | 926.37 | 1,011.50 |
| Stable | Long | 683.35 | **576.33** | 1,108.95 | 2,092.97 | 1,304.37 | 1,288.22 | 1,655.58 |
| Rapid | None | 760.04 | **634.10** | 1,266.45 | 2,527.03 | 1,517.49 | 1,517.49 | 2,527.03 |
| Rapid | Short | 1,192.00 | **1,022.93** | 1,842.30 | 2,923.95 | 2,043.59 | 1,991.65 | 2,888.04 |
| Rapid | Long | 1,202.38 | **1,029.49** | 1,830.47 | 2,965.43 | 2,070.02 | 1,981.08 | 2,713.47 |

Provisional beat Supported on 128 of 128 stable and 101 of 128 rapid short-burst draws. It also beat Four on mean error in both. This satisfies the planned criterion. One beat Provisional on all 128 draws in each setting. For this stream choose **One**.

## Why the immediate choice worked

Informed made zero letter errors in every setting. Both predictors could apply their own rule on all 8,192 cached histories, even when the last three steps mixed the two rules. The lower +7 pixel error always identified the action just completed. One therefore forecasts a repeat of the last action. Consider an isolated reversal followed by a return to the same underlying rule. One misses the first reversal and the return. For a two-action reversal that costs the same two wrong choices as ignoring it. For three actions, following the reversal saves one wrong choice.

The suffix comparison has a different failure mode. Across the 8,192 cached histories it disagreed with the last action 756 times. All followed a return from D to A. In chronological order, the three past actions were A–D–A in 352 cases and D–D–A in 404. The comparison still favored D. These are counts on the complete catalogue, which gives equal weight to every history.

| Short bursts | Policy | Switches per stream | Misses on first step of base changes | Actions to underlying choice | Visits without recovery |
| --- | --- | ---: | ---: | ---: | ---: |
| Stable | One | 38.46 | 104.65 | 1.02 | 4 of 3,832 |
| Stable | Provisional | 31.54 | 101.49 | 2.58 | 17 of 3,832 |
| Rapid | One | 68.08 | 588.52 | 0.99 | 60 of 21,644 |
| Rapid | Provisional | 58.38 | 570.76 | 2.54 | 159 of 21,644 |

First-step misses are totals per stream averaged over boards and draws. Lag counts actions from a base switch to the first forecast routed to that underlying rule, conditional on reaching it before the next switch or the end. Each action lasts seven frames. A burst can make the opposing choice correct for the actual target. On clean streams every error of One occurred on the first changed action. Where the stream continued, recovery took one action. None of these policies anticipates arbitrary surprises.

## Limits and verification

Four open starting boards generate four small repeating sets. Shifting and substituting commute, so each set contains at most 256 current boards. Their three prior actions specify the full 24-frame history at the chosen age. We evaluated all 256 × 8 histories per set on the CPU. Only pixels enter either predictor. We reuse predictions by history to evaluate the schedule draws, without caching future answers as input. The many repeated uses do not give independent evidence about new boards. This test omits the difficult first displayed frame, other timing, motion, novel imagery and weight updates. Both predictors run for feedback.

An independent checker reconstructed every continuous trajectory, choice and score. It rechecked all 16,384 pairs of history and possible action, repeated model inference on 64 histories including 48 mixed ones, and matched eight initial choices to vm-00279. No closed exam was opened.

From this directory with the project CPU environment and vm-00222, vm-00250 and vm-00279 archives, run

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00282` passed 63 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Test whether one accurate outcome can guide the next prediction while updates require stronger evidence. A mistaken prediction costs one step. Sending gradients to the wrong model may change later skills. Test those costs separately under continuing learning.
