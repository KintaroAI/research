# vm-00445 · Eight forecasts, one move and real feedback

**Complete · 2026-12-25.** Source `exp/vm-00445` · [Plan](../tasks/00460-eight-moves.md) · [Reproduce](Makefile)

**After 100k demonstrations, the agent clicked on 145/180 clear routes with a moving history, versus 74/180 on the same boards from a still start.** It picked 157/180 correct first moves with history but reconstructed only 29/180 exact next boards. In autonomous learning its last successful click came at tick 1,602. From tick 1,862 through 12,000 it chose Right every time. That is 10,139 consecutive Right commands.

[Inspect all eight frames](/home/user/data/research/visual-motor-agent/exp_00445/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00445/videos/forecast.mp4) · [Frozen scores](/home/user/data/research/visual-motor-agent/exp_00445/eval/summary.json) · [Live scores](/home/user/data/research/visual-motor-agent/exp_00445/play/issued.json) · [Demonstration weights](/home/user/data/research/visual-motor-agent/exp_00445/demo/weights/100000.npy) · [Play weights](/home/user/data/research/visual-motor-agent/exp_00445/play/weights/12000.npy)

## Can it play with real feedback?

Each frozen test gives the agent up to 12 moves to click. Reset repeats the initial board with no command. Warm uses 24 preceding demonstrations ending with a click that reveals the same start. Each uses the same 180 held layouts and the same feedback lighting. There is a visible obstacle outside the demonstrated route. The 144 detour tests start from a still board and require leaving a blocked row or column. First move counts matches to the demonstrator. Play tick counts restart after teaching.

| Training ticks | Reset clicks | Warm clicks | Detour clicks | Reset first move | Warm first move |
| --- | ---: | ---: | ---: | ---: | ---: |
| Demo 0 | 10 | 5 | 0 | 12 | 19 |
| Demo 500 | 0 | 5 | 0 | 75 | 19 |
| Demo 3,000 | 0 | 5 | 0 | 75 | 19 |
| Demo 6,000 | 0 | 5 | 0 | 75 | 19 |
| Demo 12,000 | 0 | 6 | 0 | 15 | 20 |
| Demo 25,000 | 11 | 14 | 0 | 69 | 98 |
| Demo 50,000 | 40 | 100 | 0 | 68 | 148 |
| Demo 100,000 | 74 | 145 | 7 | 109 | 157 |
| Play 500 | 110 | 135 | 11 | 131 | 158 |
| Play 3,000 | 13 | 19 | 0 | 115 | 128 |
| Play 6,000 | 4 | 16 | 0 | 102 | 122 |
| Play 12,000 | 8 | 14 | 0 | 96 | 106 |

The majority criterion passed with a moving history and failed on the reset and detour tests at the end of teaching. Reset occurred only once during the continuous teaching stream. The two contexts differ in history, lit squares and the preceding click, so the advantage cannot be attributed to motion alone. The first 500 play ticks showed a short-lived gain on reset games. By 3,000 play ticks both contexts had lost most successes.

The 180 cursor–target pairs were held out from these demonstrations. During play the agent encountered 87 of those pairs, but none of the 180 full layouts because their target–obstacle combinations remained reserved. One demonstration seed and one self-directed continuation leave uncertainty about repeatability.

## What did one forecast get right?

These are single forecasts before the first action at the 100k demonstration checkpoint. Each column is a horizon in moves. We require a matching command through the first demonstrated click and score boards only before it. A prefix has to stay correct from step one. The last row of each context replays the agent's own eight proposed commands through a separate simulator, ending before its first successful click. This checks whether the pictured board follows the pictured moves.

| Demonstration checkpoint | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reset command | 109/180 | 103/180 | 61/161 | 28/126 | 13/98 | 9/69 | 0/34 | 0/15 |
| Reset board | 4/180 | 1/161 | 0/126 | 1/98 | 0/69 | 0/34 | 0/15 | 0/5 |
| Reset command and board prefix | 3/180 | 0/161 | 0/126 | 0/98 | 0/69 | 0/34 | 0/15 | 0/5 |
| Reset board for predicted moves | 3/180 | 1/175 | 0/174 | 0/172 | 0/171 | 0/171 | 0/171 | 0/171 |
| Warm command | 157/180 | 162/180 | 125/161 | 92/126 | 55/98 | 44/69 | 19/34 | 10/15 |
| Warm board | 29/180 | 21/161 | 7/126 | 14/98 | 4/69 | 10/34 | 3/15 | 0/5 |
| Warm command and board prefix | 24/180 | 4/161 | 0/126 | 0/98 | 0/69 | 0/34 | 0/15 | 0/5 |
| Warm board for predicted moves | 25/180 | 19/172 | 7/162 | 9/147 | 3/136 | 6/129 | 1/125 | 0/119 |

The first warm forecast located the ring in 176/180 cases and the obstacle in 161/180. It located the cursor in only 33/180. When given the true future frames, the frozen vision pair reconstructed every eligible board and command. Copying the current board scored zero on these routes because each demonstrated move before a click advances monotonically. The predictor beat that weak baseline, yet only four of 161 eligible warm forecasts kept both the moves and boards right through step two. No such forecast stayed correct through step three. Just five distinct layouts had eight predictable boards, so the last column is weak evidence.

## What happened when it learned from its own moves?

![A live prediction and the next eight real observations](images/accuracy.png)

The model completed 80 clicks and 956 timeouts. None of the first-frame command decisions had a brightness tie. The game still supplied the actual board on every tick. Of 12,000 actions, 10,080 left all three objects unchanged. The following rows count events during each 1,000-tick interval. The Clicks column counts successes, while Click counts command choices.

| Through tick | Clicks | Timeouts | Board unchanged | Up | Down | Left | Right | Click |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 67 | 48 | 376 | 177 | 203 | 224 | 280 | 116 |
| 2,000 | 13 | 75 | 537 | 66 | 97 | 256 | 533 | 48 |
| 3,000 | 0 | 83 | 917 | 0 | 0 | 0 | 1000 | 0 |
| 4,000 | 0 | 83 | 917 | 0 | 0 | 0 | 1000 | 0 |
| 5,000 | 0 | 84 | 916 | 0 | 0 | 0 | 1000 | 0 |
| 6,000 | 0 | 83 | 917 | 0 | 0 | 0 | 1000 | 0 |
| 7,000 | 0 | 83 | 917 | 0 | 0 | 0 | 1000 | 0 |
| 8,000 | 0 | 84 | 916 | 0 | 0 | 0 | 1000 | 0 |
| 9,000 | 0 | 83 | 917 | 0 | 0 | 0 | 1000 | 0 |
| 10,000 | 0 | 83 | 917 | 0 | 0 | 0 | 1000 | 0 |
| 11,000 | 0 | 84 | 916 | 0 | 0 | 0 | 1000 | 0 |
| 12,000 | 0 | 83 | 917 | 0 | 0 | 0 | 1000 | 0 |

For each issue time we compared the forecast with the actual stream after replanning. We stop scoring commands at the first refresh inclusive and exclude the refresh itself from board counts. Missing frames at the end of the stream contribute nothing. Agreement at +1 follows directly from executing that command. The changed-board row requires a different board from the one visible when the forecast was made.

| Live play | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same command | 12000/12000 | 10549/10963 | 9269/9926 | 8182/8893 | 7192/7870 | 6242/6856 | 5296/5854 | 4408/4864 |
| Exact board | 9249/10964 | 30/9927 | 3821/8894 | 5371/7871 | 2610/6857 | 3/5855 | 1364/4864 | 1900/3880 |
| Copy current board | 10080/10964 | 9076/9927 | 8126/8894 | 7207/7871 | 6278/6857 | 5356/5855 | 4465/4864 | 3544/3880 |
| Exact if board changed | 51/884 | 28/851 | 21/768 | 20/664 | 5/579 | 3/499 | 1/399 | 0/336 |
| Command and board prefix | 9249/10964 | 5/9927 | 1/8894 | 0/7871 | 0/6857 | 0/5855 | 0/4864 | 0/3880 |

Only 51/884 eligible first steps that actually changed the board were exact. Copying the current board beat the forecast on the live stream. Command agreement several steps out is misleading because the long Right run is easy to predict. The model can reduce its loss by repeating a command whose outcome it already knows. The data show the behavior and the loss falling together. This one run cannot separate the effect of self-training from the effect of the states the agent visited.

## What the Transformer saw

Each 64 × 64 observation contains the command just executed and the **resulting** board. The lit square has 48 of 64 pixels bright. The last 24 observations go through [vm444 Moving](../00444-moving-board/README.md) in six groups of four. Each produces a 64 × 4 × 4 code. A single forward pass of the six-block W192 Transformer predicts two changes relative to the last observed code. The frozen decoder reads the two future codes as eight full frames. We never average the frames to read commands.

In play, the simulator executes the brightest square in frame one. We sum its 64 rounded pixel values and break ties in Up, Down, Left, Right, Click order. The next observation contains the executed square with fresh speckles and the simulator's board. After a successful click or twelfth miss, the simulator places the new target and obstacle on cells other than the resulting cursor position. The other seven predictions remain in the record. The agent chooses again on the next tick.

**Timing.** At decision 1 the agent sees 24 copies of the initial board with the command strip dark. After decision 8 we have the first complete target. At decision 9 we act on the history through observation 8. After receiving observation 9 we train from the history through observation 1 and the targets 2–9. We recompute each matured forecast at the current weights to get its gradient. The historical predictions in the viewer and online scores are the ones actually issued before the actions. Recomputing never revises them.

One predictor started at the [vm431](../00431-cold-teachers/README.md) random initialization, seed 23301, with 2,699,200 parameters. We optimized the sum of latent and pixel mean squared errors on the full eight-frame future, including random scene changes. The demo stream taught horizontal moves first, then vertical, then click. Each of 100,000 ticks used one visible obstacle clear of the route. After each click a new route began without clearing history. The live stream began with a fresh board and history, retaining weights and Adam moments. It sampled both blocked and direct routes for 12,000 ticks. The streams supplied 99,993 and 11,993 updates at 0.00003 and 0.000003 respectively. No replay buffer, visit penalty, separate policy, moving teacher or extra training seeds were used. The closed exam stayed sealed.

## Reproduction

Use `make test run OUT=/tmp/vm445-copy` in this folder with a fresh output directory and the vm444 archive. Run `make replay OUT=/tmp/vm445-copy` to repeat the first 500 decisions of each phase. [Model and simulator](../dev/eight.py) · [Training](../dev/eight_train.py) · [Frozen tests](../dev/eight_eval.py) · [Live scores](../dev/eight_live.py) · [Independent checks](../dev/eight_verify.py) · [GPU replay](../dev/eight_replay.py) · [Viewer and video](../dev/eight_media.py).

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00445/tag-verification.log) passed 109 tests, the visual audits and CPU checks. It regenerated all frozen games, scores, comparisons, viewer and video byte for byte. A GPU replay of the first 500 ticks of each phase matched the recorded histories, 493 updates, losses, weights and Adam moments, plus all 4,000 forecast frames issued in those 500 play ticks. The play replay started at the archived demonstration endpoint. Later training was checked from the recorded outputs.

## Next

Keep the 100k demonstration checkpoint. First replay the same play protocol with learning disabled and measure repeated actions and success on matched starts. Check a separate training change only after establishing that control. For board forecasting, measure whether more weight on changing pixels helps preserve the cursor. Keep the same eight horizons and report the command and board results separately.
