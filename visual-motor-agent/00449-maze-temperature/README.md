# vm-00449 · Can temperature improve maze navigation?

**Complete · 2026-12-25.** Source `exp/vm-00449` · [Plan](../tasks/00464-maze-temperature.md) · [Reproduce](Makefile)

**At T = 0.05 the frozen 1M Transformer solved 10,038 of 12,000 mazes versus 9,805 for greedy play. On the reserved half it solved 105 more mazes, but completed 290 fewer by a shortest route.** Use T = 0.05 to maximize finishes among the settings tested. Greedy play remains a good choice for predicting optimal moves.

[Compare matched games](/home/user/data/research/visual-motor-agent/exp_00449/comparison.html) · [Sampling helped](/home/user/data/research/visual-motor-agent/exp_00449/comparison.html#T050/2010/7) · [Sampling cost a win](/home/user/data/research/visual-motor-agent/exp_00449/comparison.html#T050/2031/4) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00449/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00449/summary.json) · [Frozen checkpoint](/home/user/data/research/visual-motor-agent/exp_00448/demo/weights/1000000.npy)

## What changed with temperature?

Each setting played all 12,000 mazes with a 32-decision budget including the click. At each step the model predicts two four-frame codes. We decode the first group, use frame one to choose a command and replan after seeing the real result. Decoding both groups produced the same first frame on our audit sample. Shortest means reaching the target in the minimum possible number of moves and clicking immediately. Eight optimal means that each of the first eight executed moves shortened the remaining route by one step. Either direction gets credit when tied. These scores describe play with feedback. The initial eight-frame forecast is the same for all temperatures.

| Temperature | Clicks | Success | Shortest | First eight optimal | Extra moves per win | Decisions changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 9,805 | 81.71% | 62.14% | 65.59% | 0.82 | 0.00% |
| 0.01 | 9,865 | 82.21% | 62.13% | 65.51% | 0.90 | 0.98% |
| 0.025 | 9,937 | 82.81% | 60.85% | 64.51% | 1.05 | 2.27% |
| 0.05 | 10,038 | 83.65% | 57.19% | 61.22% | 1.39 | 4.32% |
| 0.075 | 9,960 | 83.00% | 50.22% | 55.56% | 1.78 | 6.78% |
| 0.1 | 9,675 | 80.62% | 37.68% | 45.81% | 2.54 | 10.35% |
| 0.15 | 7,797 | 64.98% | 11.98% | 22.82% | 4.88 | 21.33% |

A changed decision differs from the brightest command on the sampled model’s own current board history. Extra moves average only over successful games, so the population changes across settings. T = 0.01 came within one shortest completion of greedy play. No tested temperature exceeded greedy on shortest completions or eight optimal moves across all 12,000 trials.

![Success, shortest routes and confirmation](images/accuracy.png)

## Does the advantage hold up?

Before playing we divided each of the three distance bands into two equal parts. Among the six positive temperatures, 0.05 won the selection half with 5,017 clicks, five more than 0.075. We then compared that choice with greedy play on the remaining 6,000 trials. The full sweep below is descriptive. The reserved comparison is the main check on selection.

| Half | Greedy clicks | T = 0.05 clicks | Difference | Greedy shortest | T = 0.05 shortest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selection | 4,889 | 5,017 | +2.13 pp | 3,724 | 3,420 |
| Reserved | 4,916 | 5,021 | +1.75 pp | 3,733 | 3,443 |
| All | 9,805 | 10,038 | +1.94 pp | 7,457 | 6,863 |

On the reserved half, sampling solved 359 mazes that greedy play missed and lost 254 that greedy solved. The paired difference was **+1.75 percentage points** with an approximate 95% interval of **+0.94 to +2.56**. The 105 extra finishes came with 290 fewer shortest completions.

### Paired changes across all 12,000 mazes

Gains and losses count the same mazes against greedy. Intervals use the sample variance of paired binary differences and a normal approximation. Values are percentage points. There is no correction across the full sweep.

| Temperature | Gained | Lost | Net clicks | Change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 188 | 128 | +60 | +0.50 | +0.21 to +0.79 |
| 0.025 | 411 | 279 | +132 | +1.10 | +0.67 to +1.53 |
| 0.05 | 708 | 475 | +233 | +1.94 | +1.38 to +2.50 |
| 0.075 | 904 | 749 | +155 | +1.29 | +0.63 to +1.96 |
| 0.1 | 1053 | 1183 | -130 | -1.08 | -1.86 to -0.31 |
| 0.15 | 963 | 2971 | -2,008 | -16.73 | -17.71 to -15.75 |

### Distance to the target

The largest observed gain came on shorter mazes. Each row contains 4,000 paired starts.

| Shortest route | Greedy clicks | T = 0.05 clicks | Net | Greedy shortest | T = 0.05 shortest |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8–11 | 3264 | 3429 | +165 | 2339 | 2149 |
| 12–15 | 3339 | 3374 | +35 | 2601 | 2366 |
| 16–20 | 3202 | 3235 | +33 | 2517 | 2348 |

## What happens after a blocked move?

Contact means a movement command into a wall or boundary with a decision remaining. The three percentages use all games with such a contact as their denominator. They describe the response to the first contact. Each policy can encounter different obstacles.

| Temperature | Games with contact | Repeated immediately | Moved later | Clicked later | Failed clicks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 4087 | 52.14% | 65.45% | 46.42% | 41 |
| 0.01 | 4088 | 52.20% | 67.88% | 47.95% | 164 |
| 0.025 | 4168 | 50.43% | 74.04% | 50.70% | 584 |
| 0.05 | 4475 | 45.63% | 81.97% | 56.29% | 1470 |
| 0.075 | 4993 | 40.50% | 88.32% | 59.44% | 2736 |
| 0.1 | 6147 | 34.94% | 92.58% | 62.65% | 4864 |
| 0.15 | 9260 | 25.09% | 97.02% | 55.04% | 13257 |

At 0.05, sampling changed 9,624 of 222,895 decisions and affected 4,292 mazes. Compared with greedy play, more games had a contact with time to respond (4,475 versus 4,087), yet the total number of blocked moves fell from 64,719 to 54,653. After first contact the model repeated the same direction less often and moved again more often. Failed clicks across all games rose from 41 to 1,470. These observations cannot establish which individual changes caused the net gain.

## What exactly received temperature?

The [vm448 Transformer](../00448-maze-moves/README.md) and vm444 Moving encoder and decoder stayed frozen. There was no training, visit penalty, search, or teacher during play. The input is the preceding 24 observations. We read the first predicted frame’s five 8 × 8 command squares in Up, Down, Left, Right, Click order. Each score is mean brightness divided by 255. Greedy uses the first maximum. A positive temperature samples from `softmax(scores / T)`. Temperature applies to command selection only, leaving the Transformer’s attention and image predictions unchanged for identical inputs.

All arms shared maze layouts, starting histories, lamp noise and the uniform draw at each trial and decision. The simulator executed the chosen action and showed that command with fresh speckles. Each new maze required a detour on a 6 × 6 board with 6–10 obstacles. All 12,000 scored wall patterns were unique and excluded vm448 training and test walls. The previous demonstrations in the starting history end with a click revealing the current maze. The model has no access to shortest-path distances.

The seven settings produced 84,000 games and 1,635,019 decisions. We evaluated identical prefixes once and split trajectories when choices diverged, giving 710,745 distinct evaluations. We reused four-frame codes until their observations left the history. The predictor still receives all six codes. On 168 sampled decision records the same cached calculation reproduced the saved brightness sums exactly. Running all 24 frames at once on the GPU changed some pixels by at most one gray level due to encoder batching. All 168 greedy choices and sampled commands agreed across the two GPU calculations and the independent CPU check. [Forward comparison](/home/user/data/research/visual-motor-agent/exp_00449/logs/forward.log) · [CPU checks](/home/user/data/research/visual-motor-agent/exp_00449/logs/verify.log).

## Limits and reproduction

This is one frozen checkpoint, one maze generator and one draw sequence per maze. Intervals reflect variation over paired games. They do not measure variation across training seeds or guarantee a precise optimum between tested temperatures. The test measures navigation while sampling is active. It says nothing about learning a better policy or improving the underlying board forecast. The closed exam stayed sealed.

Use a fresh output directory and the vm444 and vm448 archives. The [Makefile](Makefile) allows absolute `PYTHON` and `TORCH` interpreter overrides. The recorded GPU was an RTX 3090.

```sh
make test run OUT=/tmp/vm449-copy
```

[Inputs and sampling](../dev/mazetemp.py) · [Frozen inference](../dev/mazetemp_eval.py) · [Scoring](../dev/mazetemp_scores.py) · [Checks](../dev/mazetemp_verify.py) · [Forward comparison](../dev/mazetemp_forward.py) · [Viewer](../dev/mazetemp_media.py) · [Archive manifest](/home/user/data/research/visual-motor-agent/exp_00449/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00449/tag-verification.log) passed 182 tests, the visual audits and CPU checks. It regenerated all 12,000 mazes and the 84,000 frozen trials on the GPU. The archived scores, actions, board states, command brightness totals, viewer and video matched byte for byte.

## Next

Test greedy moves until a direction fails, then enable mild sampling briefly. Switch back after the cursor moves. Compare both finishes and shortest completions against always-greedy and always-sampled play on fresh matched starts. This would test whether exploration can help at obstacles without disrupting the rest of the route.
