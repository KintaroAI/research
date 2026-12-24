# vm-00402 · Does the third Transformer learn Breakout given a million ticks?

**Complete · 2026-12-23.** Source `exp/vm-00402` · [Plan](../tasks/00417-longthird.md) · [Stream](../dev/longthird_inputs.py) · [Training](../dev/longthird.py) · [Contest](../dev/tencontest.py) · [Checks](../dev/longthird_check.py) · [Probes](../dev/longthird_eval.py) · [Scores](../dev/longthird_scores.py) · [Shift diagnostic](../dev/longthird_letters.py) · [Media](../dev/longthird_media.py) · [Makefile](Makefile)

**The two pretrained models learned Breakout together. The newcomer never took it over.** P1 and P2 trained together on 99.46% of eligible ticks. At the last Breakout exit they located the ball eight frames ahead on 45.97% and 46.67% of open examples. New managed 0.60%, equal to copying the last frame. In the final three Breakout visits, New trained on only 16 of the 5,907 windows fully inside that world.

[Explore training and predictions](/home/user/data/research/visual-motor-agent/exp_00402/comparison.html). P1 and P2 are the pretrained models. New started from random weights.

[Watch the predictions](/home/user/data/research/visual-motor-agent/exp_00402/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00402/summary.json)

![Training and open accuracy across a million ticks](images/accuracy.png)

## A longer run of the same experiment

The question from [vm-00401](../00401-thirdworld/README.md) was whether two pretrained Transformers would leave enough room for a random third one to learn a new world. In that run, New got 528 updates during Breakout in 60,000 ticks. Here we repeated it from the same initial weights and ran through one million ticks in total. The first 60,000 frames, every update assignment and loss, every contest verdict, all sampled forecasts and all 14 early checkpoints and their open tests matched.

P1 and P2 share 960k ticks of training, half Discs and half letter rule A. P1 then trained 12k more on A in [vm-00241](../00241-discs/README.md) and P2 trained 12k more on Discs in [vm-00243](../00243-reverse-gap/README.md). Each had 911,736 previous updates. Neither had learned to predict Breakout. The shared frozen [vision model](../00222-duration/README.md) had seen its images. Each Transformer has 2,699,200 parameters. New starts with seed 41501. All three have fresh private AdamW optimizers at 0.00003 with zero weight decay.

The stream cycles through Discs, A and Breakout for 2,000 ticks each. A has four 500-tick letter boards per visit. There are 166 full cycles followed by one extra visit each to Discs and A. The router sees only images. It receives no boundaries, world labels or guaranteed training time. There is no training replay. All three predict eight frames from the preceding 24. The two with least mean squared pixel error on frames 25–32 start training at tick 32. From tick 40 they compete every 16 ticks against the sole inactive model. After all eight targets arrive, the challenger must strictly beat the weaker incumbent. Both incumbents train on the verdict tick. Changes take effect on the next tick. All histories and optimizer states carry over.

## Who learned Breakout?

The planned acquisition test requires a +8 ball prediction within two pixels at least ten percentage points more often than the higher of Copy or that predictor's 4k score. Both of the last two Breakout exits must pass. Best means strictly leading the other two at both exits. At 4k Breakout has yet to appear. At 998k and 1M we measure retention after Discs and A.

| Model | Floor % | 4k | 60k | 990k | 996k | 998k | 1M | Acquired | Best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 10.60 | 0.10 | 0.80 | 48.66 | 45.97 | 27.96 | 68.26 | Yes | No |
| P2 | 10.60 | 0.10 | 0.70 | 47.96 | 46.67 | 26.67 | 65.57 | Yes | No |
| New | 10.60 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | 0.50 | No | No |

P1 and P2 both passed. They traded first place at the two checks. New never passed or led at those checks. A single 1M score would misrepresent the trajectory. At 998k, after Discs, the two incumbents fell to 27.96% and 26.67% on the ball. After A at 1M they reached 68.26% and 65.57%.

### Progress over 166 Breakout visits

Percent correct on the same open questions. The updates column counts only New's 32-frame training windows fully inside Breakout. The last column counts simulated choices of New from 1,024 observed Breakout histories. These choices do not affect training.

| Tick | Updates | P1 ball | P2 ball | New ball | P1 paddle | P2 paddle | New paddle | New choices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 0 | 0.10 | 0.10 | 0.60 | 9.08 | 8.40 | 26.76 | 422 |
| 6,000 | 48 | 0.00 | 0.10 | 0.60 | 70.12 | 70.90 | 26.76 | 43 |
| 60,000 | 528 | 0.80 | 0.70 | 0.60 | 80.18 | 79.10 | 26.76 | 31 |
| 120,000 | 721 | 3.68 | 4.18 | 0.50 | 92.48 | 90.04 | 26.66 | 7 |
| 240,000 | 962 | 13.93 | 11.64 | 0.50 | 95.80 | 96.58 | 26.76 | 1 |
| 360,000 | 1,314 | 18.61 | 16.32 | 0.60 | 97.27 | 97.17 | 26.66 | 2 |
| 480,000 | 1,586 | 30.45 | 31.34 | 0.60 | 97.46 | 97.27 | 26.66 | 1 |
| 600,000 | 1,810 | 32.14 | 29.45 | 0.50 | 98.05 | 97.95 | 26.76 | 1 |
| 720,000 | 2,130 | 33.53 | 36.72 | 0.50 | 98.34 | 98.44 | 26.66 | 1 |
| 840,000 | 2,322 | 40.30 | 33.03 | 0.50 | 98.34 | 98.44 | 26.76 | 2 |
| 960,000 | 2,514 | 36.52 | 33.93 | 0.50 | 98.34 | 98.14 | 26.66 | 1 |
| 990,000 | 2,530 | 48.66 | 47.96 | 0.60 | 98.24 | 98.44 | 26.66 | 2 |
| 996,000 | 2,546 | 45.97 | 46.67 | 0.60 | 98.24 | 97.75 | 26.66 | 1 |
| 998,000 | 2,546 | 27.96 | 26.67 | 0.60 | 97.36 | 97.27 | 26.66 | 3 |
| 1,000,000 | 2,546 | 68.26 | 65.57 | 0.50 | 97.17 | 97.27 | 26.66 | 11 |

At 60k even the best individual ball score was 0.80%. The first later saved check with both over 10.60% was 240k. The paddle was easier. Both parents already exceeded 79% on it at 60k and reached at least 97% at the last Breakout exit. New stayed near the 26.66% paddle score of Copy.

## How often did the third model train?

Each eligible tick gives one update to each of two models. A trial is an appearance as the inactive challenger. Entries count successful challenges. All three are eligible for first place on every contest. A run is a sequence of consecutive ticks spent learning. Longest and idle give the longest stretches with and without training in ticks. The last three columns count visits with at least one update fully inside that world.

| Model | Updates | Trials | Entries | First | Runs | Longest | Idle | Discs of 167 | A of 167 | Breakout of 166 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 997,329 | 165 | 165 | 31,949 | 166 | 28,032 | 16 | 167 | 167 | 166 |
| P2 | 997,201 | 173 | 172 | 30,251 | 173 | 24,240 | 32 | 167 | 167 | 166 |
| New | 5,408 | 62,160 | 335 | 298 | 335 | 32 | 5,984 | 6 | 167 | 98 |

The pair changed 672 times between updates, including 670 changes inside visits. The final verdict kept the same two models. New won a training place 335 times in 62,160 challenges. Of those stays, 332 lasted exactly 16 ticks and three lasted 32. The video deliberately includes examples of New winning. Use the full counts to judge frequency.

| Training pair | Ticks | Share % |
| --- | ---: | ---: |
| P1+P2 | 994,561 | 99.46 |
| P1+New | 2,768 | 0.28 |
| P2+New | 2,640 | 0.26 |

### Pair changes within each world

Each visit has 1,969 windows entirely within the world. We count changes of pair membership between consecutive such windows in the same visit. The longest training runs reset at each visit. Swapping rank within the same pair does not count.

| World | P1+P2 | P1+New | P2+New | Changes | Longest P1 | Longest P2 | Longest New |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs | 328,727 | 48 | 48 | 12 | 1,969 | 1,969 | 16 |
| A | 326,119 | 1,328 | 1,376 | 338 | 1,969 | 1,969 | 16 |
| Breakout | 324,308 | 1,345 | 1,201 | 316 | 1,969 | 1,969 | 32 |

### Where did New earn its updates?

The first three columns after the tick count give updates per model. The percentages and last three columns are New's. A model that trains on every tick gets half the available updates. Each row counts contests by the final target tick. Within each world we exclude the first 31 ticks after a switch because the input and target window spans two worlds. For A we also show the split at board boundaries. The late period is the last three complete cycles, ticks 978,001 through 996,000.

| Period | Ticks | P1 | P2 | New | Ticks % | Updates % | Trials | Entries | First |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 999,969 | 997,329 | 997,201 | 5,408 | 0.54 | 0.27 | 62,160 | 335 | 298 |
| World changes | 15,469 | 15,454 | 15,422 | 62 | 0.40 | 0.20 | 497 | 2 | 2 |
| Discs | 328,823 | 328,775 | 328,775 | 96 | 0.03 | 0.01 | 20,701 | 6 | 3 |
| A | 328,823 | 327,447 | 327,495 | 2,704 | 0.82 | 0.41 | 20,539 | 169 | 168 |
| Breakout | 326,854 | 325,653 | 325,509 | 2,546 | 0.78 | 0.39 | 20,423 | 158 | 125 |
| A same board | 313,292 | 313,292 | 313,260 | 32 | 0.01 | 0.01 | 19,704 | 2 | 1 |
| A board change | 15,531 | 14,155 | 14,235 | 2,672 | 17.20 | 8.60 | 835 | 167 | 167 |
| First 60k Discs | 19,690 | 19,674 | 19,690 | 16 | 0.08 | 0.04 | 1,238 | 1 | 0 |
| First 60k A | 19,690 | 19,626 | 19,562 | 192 | 0.98 | 0.49 | 1,228 | 12 | 11 |
| First 60k Breakout | 19,690 | 19,482 | 19,370 | 528 | 2.68 | 1.34 | 1,207 | 33 | 27 |
| Late Discs | 5,907 | 5,907 | 5,907 | 0 | 0.00 | 0.00 | 372 | 0 | 0 |
| Late A | 5,907 | 5,875 | 5,891 | 48 | 0.81 | 0.41 | 369 | 3 | 3 |
| Late Breakout | 5,907 | 5,907 | 5,891 | 16 | 0.27 | 0.14 | 371 | 1 | 1 |

New received 5,408 updates, 0.27% of the 1,999,938 available. Of these, 2,576 ended in Breakout, including 30 across the switch into the world. New trained within 98 of 166 Breakout visits. Its share of within-Breakout ticks fell from 2.68% in the first ten visits to 0.27% in the final three, far below the planned 50% threshold. Of its 2,704 within-A updates, 2,672 crossed a board change. New won the verdict at tick 1,008 of every A visit, immediately after the midpoint board change. It trained on ticks 1,009–1,024 of those visits. Its two other A wins came at tick 32 of a visit. The regularity of that stripe in the chart reflects the timing of challenges and board changes.

## What happened to the old skills?

The open probes measure the same 14,336 letter positions at +7, 2,048 food discs and 2,048 poison discs, 1,005 eligible balls and 1,024 paddles at +8. Object accuracy requires a center within two pixels. The following accuracy scores are percentages. Copy repeats the last image. Pair averages the two current incumbents' rounded forecasts. Auto picks a predictor separately per question using its error on observations 17–24 predicted from 1–16, then predicts from all 24. These are two evaluation rules. Neither changes the live competition.

| Tick | Last visit | Predictor | A | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | All | Copy | 0.00 | 1.07 | 2.20 | 0.60 | 26.66 |
| 0 | Start | P1 | 87.11 | 56.84 | 63.43 | 0.00 | 3.52 |
| 0 | Start | P2 | 88.60 | 56.40 | 64.36 | 0.00 | 1.27 |
| 0 | Start | New | 0.17 | 1.03 | 2.39 | 0.50 | 26.76 |
| 0 | Start | Auto | 87.79 | 56.98 | 63.87 | 0.40 | 16.21 |
| 60,000 | Breakout | P1 | 60.69 | 47.80 | 48.14 | 0.80 | 80.18 |
| 60,000 | Breakout | P2 | 52.53 | 47.46 | 47.80 | 0.70 | 79.10 |
| 60,000 | Breakout | New | 1.01 | 1.03 | 2.10 | 0.60 | 26.76 |
| 60,000 | Breakout | Pair | 56.86 | 47.95 | 47.90 | 0.70 | 79.98 |
| 60,000 | Breakout | Auto | 56.94 | 48.24 | 47.95 | 0.90 | 80.27 |
| 996,000 | Breakout | P1 | 79.74 | 55.76 | 56.79 | 45.97 | 98.24 |
| 996,000 | Breakout | P2 | 73.40 | 54.83 | 56.98 | 46.67 | 97.75 |
| 996,000 | Breakout | New | 0.93 | 0.98 | 2.34 | 0.60 | 26.66 |
| 996,000 | Breakout | Pair | 76.99 | 55.22 | 56.59 | 45.97 | 97.95 |
| 996,000 | Breakout | Auto | 79.60 | 55.42 | 56.74 | 46.47 | 98.05 |
| 1,000,000 | A | P1 | 89.29 | 46.19 | 39.11 | 68.26 | 97.17 |
| 1,000,000 | A | P2 | 89.21 | 48.10 | 40.38 | 65.57 | 97.27 |
| 1,000,000 | A | New | 0.93 | 0.98 | 2.39 | 0.50 | 26.66 |
| 1,000,000 | A | Pair | 89.20 | 47.71 | 40.09 | 66.87 | 97.27 |
| 1,000,000 | A | Auto | 89.20 | 48.00 | 40.28 | 66.57 | 96.97 |

The incumbent pair was strong on both A and the paddle at 1M. Its 47.71% food accuracy was below either starter at tick zero. Evaluating by recent error on each history gave a similar profile at 1M. Neither choice rescued the low letter scores of New itself.

### Practice, intervening worlds and return

Open checks at the ends of consecutive visits. This separates the effect of time spent in a different world from the effect of returning to practice. The same questions are used throughout.

| Tick | Last visit | P1 A | P2 A | P1 food | P2 food | P1 ball | P2 ball | Pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 476,000 | Discs | 82.36 | 81.03 | 55.13 | 55.86 | 21.59 | 17.41 | P1+P2 |
| 478,000 | A | 87.53 | 87.56 | 48.00 | 48.00 | 39.90 | 36.52 | P1+P2 |
| 480,000 | Breakout | 78.64 | 76.70 | 52.15 | 51.86 | 30.45 | 31.34 | P1+P2 |
| 978,000 | Breakout | 79.14 | 74.32 | 53.66 | 54.49 | 47.16 | 45.77 | P1+P2 |
| 980,000 | Discs | 82.62 | 80.02 | 59.57 | 59.67 | 39.20 | 33.93 | P1+P2 |
| 982,000 | A | 89.74 | 89.79 | 52.00 | 52.64 | 67.26 | 63.58 | P1+P2 |
| 984,000 | Breakout | 81.85 | 78.54 | 56.40 | 58.15 | 38.71 | 34.63 | P1+P2 |
| 986,000 | Discs | 83.03 | 80.92 | 59.52 | 59.57 | 24.98 | 27.16 | P1+P2 |
| 988,000 | A | 89.24 | 89.52 | 52.05 | 53.37 | 63.18 | 61.59 | P1+P2 |
| 990,000 | Breakout | 82.91 | 77.09 | 57.81 | 59.42 | 48.66 | 47.96 | P1+P2 |
| 992,000 | Discs | 84.66 | 82.39 | 58.98 | 58.79 | 33.83 | 33.33 | P1+P2 |
| 994,000 | A | 89.50 | 89.56 | 51.37 | 50.44 | 68.66 | 65.57 | P1+P2 |
| 996,000 | Breakout | 79.74 | 73.40 | 55.76 | 54.83 | 45.97 | 46.67 | P1+P2 |
| 998,000 | Discs | 82.73 | 77.33 | 59.28 | 58.54 | 27.96 | 26.67 | P1+P2 |
| 1,000,000 | A | 89.29 | 89.21 | 46.19 | 48.10 | 68.26 | 65.57 | P1+P2 |

Through the first Breakout visit, both parents dropped from over 87% on A to zero. Through the last one, P1 went from 89.50% to 79.74% and P2 from 89.56% to 73.40%. At 998k, before the next A visit began, they still scored 82.73% and 77.33%. They retained much of the skill through 4,000 ticks of other worlds. Sliding windows still included earlier A frames for the first 31 updates after leaving A, with A targets in the first seven.

Ball accuracy varied with the last world seen. In each of the last three complete cycles both predictors scored higher immediately after A than immediately after Breakout. Both dropped again during Discs and rebounded during A. These are repeated changes on the same open inputs. The sequence never changes, so this cannot establish that practicing letters directly improves ball prediction.

### During the A visits

Two glyph readers independently scored all 16 letters at +7 in sampled live forecasts fully inside a board. The right three columns use the open probes immediately after A. The live forecasts test different inputs while the weights are changing. The sample covers 1,186 contests per predictor. Some visits have only one saved example. The table shows visits with complete within-board coverage and an open check just after A.

| Cycle | Live forecasts | P1 live | P2 live | New live | P1 open | P2 open | New open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 118 | 87.45 | 87.29 | 1.17 | 87.53 | 87.56 | 1.44 |
| 164 | 118 | 87.71 | 88.24 | 0.69 | 89.74 | 89.79 | 0.87 |
| 165 | 118 | 88.08 | 88.72 | 1.54 | 89.24 | 89.52 | 0.94 |
| 166 | 118 | 88.67 | 88.82 | 0.64 | 89.50 | 89.56 | 0.89 |
| 167 | 118 | 88.14 | 87.98 | 1.11 | 89.29 | 89.21 | 0.93 |

### Why did A drop to zero?

This follow-up reading came from the owner's question during training. It uses only stored open forecasts from the repeated vm-00401 prefix. We looked at the ordinary glyph scores, then asked a simpler question. If the reader knows the 16 letters on the last board, which of its 16 possible cyclic shifts comes closest to the whole predicted image by squared pixel distance? The correct shift is one place right. Zero is the unchanged board. This diagnostic gives the reader information the ordinary glyph test does not use. It cannot substitute for letter accuracy.

| Tick | Predictor | Correct letters of 14,336 | Strict blank matches | Closest to unchanged of 896 | Closest to correct shift of 896 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,000 | P1 | 12,598 | 97 | 126 | 770 |
| 4,000 | P2 | 12,654 | 75 | 127 | 769 |
| 4,500 | P1 | 0 | 14,336 | 806 | 1 |
| 4,500 | P2 | 0 | 14,336 | 794 | 2 |
| 6,000 | P1 | 0 | 14,336 | 821 | 0 |
| 6,000 | P2 | 0 | 14,336 | 802 | 2 |
| 24,000 | P1 | 586 | 11,627 | 121 | 775 |
| 24,000 | P2 | 420 | 12,074 | 147 | 749 |
| 60,000 | P1 | 8,700 | 3,842 | 66 | 830 |
| 60,000 | P2 | 7,531 | 4,891 | 73 | 823 |

At 4,500 every predicted letter cell in both models was closer to a blank tile than to any glyph. Blank here describes the closest template. Predicted images still vary with the question. The unchanged board was closest far more often than the correct shift. The 896 histories cover 128 boards at seven phases. Only unique winners count, excluding one P2 tie each at 4,500 and 6,000. By 24k the correct shift was again closest on most boards while only 4.09% and 2.93% of individual letters were correct. Those two failures can come apart. A model can produce a weak pattern in the right place and still fail to draw readable letters. These outputs alone cannot establish whether the original rule survived in the weights or was relearned during later A visits.

## Verification and limitations

We authenticated the vm-00401 inputs and reused its 30 visits. The next 470 used seed 417 for each motion simulator and A boards 20,040–20,667. Five generated Breakout visits contained six matches with open histories. We replaced those entire visits with seed 418 before training. No 24-frame window in the finished stream matched any of the 2,944 open histories, including windows spanning switches. The closed exam stayed sealed.

We checked both starting checkpoints, the random initial predictor, the 668 boards, all 62,498 verdicts and 1,999,938 private updates, the clocks and stored rows at 43 saves and 3,681 sampled sets of three forecasts. Separate AdamW optimizers checked selected intervals. Replaying the last 4,000 ticks reproduced all terminal weights, moments and clocks. Two inference paths agreed on the open images and observed errors, and a second scorer recounted all open tests.

One seed with a fixed world order and two related parents. The 60k comparison is the matching prefix of the same trajectory. The open probes are repeatedly reused and the checkpoints do not cover every switch. The newcomer received very little training. Its weak skill cannot distinguish a lack of capacity from a lack of opportunity. Neither replay nor changing visual weights was necessary for the early loss of letter accuracy.

From this directory with the project environments and archives for vm-00222, vm-00241, vm-00243 and vm-00401, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Training used the 4090. Evaluation followed completed saves on the 3090. The Makefile runs these stages sequentially. The data archive includes the stream, training and contest traces, sampled predictions, open forecasts, weights, seven full checkpoints, summary.json, letters.json and the viewer. To reproduce the supplementary shift reading on those saved open forecasts, run the following from this same directory after the main Makefile. It writes shifts.json.

```sh
(cd ../dev && ./venv/bin/python -B longthird_letters.py --out "$OUT")
```

A clean export of `exp/vm-00402` matched the source manifest and passed 80 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether very short stays prevent specialization. Guarantee an entrant 256 ticks of training after it wins once, leaving the other seat open. Keep the same inputs and baselines. Compare time in Breakout, fixed open ball accuracy and A before return. Count opportunities at letter board changes separately because these account for most of New's A updates.
