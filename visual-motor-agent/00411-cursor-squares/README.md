# vm-00411 · Do five command squares preserve cursor control?

**Complete · 2026-12-24.** Source `exp/vm-00411` · [Plan](../tasks/00426-cursor-squares.md) · [Rendering](../dev/square_world.py) · [Vision](../dev/square_vision.py) · [Training](../dev/square_train.py) · [Play](../dev/square_eval.py) · [Pixel check](../dev/square_check.py) · [Training check](../dev/square_verify.py) · [Comparisons](../dev/square_compare.py) · [Media](../dev/square_media.py) · [Makefile](Makefile)

**All four square models clicked more targets than their letter counterparts 500 updates after the switch. Three reached their recovery thresholds at earlier checks. All four models lost autonomous control during a long absence. With a lower learning rate the square model clicked 152/180 first targets after 500 Discs updates, 1/180 after 200k updates away and 175/180 after 2k new demonstrations.**

[Step through the forecasts](/home/user/data/research/visual-motor-agent/exp_00411/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00411/videos/forecast.mp4) · [Cursor scores](/home/user/data/research/visual-motor-agent/exp_00411/summary.json) · [Paired comparisons](/home/user/data/research/visual-motor-agent/exp_00411/comparison.json) · [Motion scores](/home/user/data/research/visual-motor-agent/exp_00411/motion.json)

## What changed from letters?

The model still plays by drawing commands. In the top strip of a 64 × 64 frame, five 8 × 8 squares stand for Up, Down, Left, Right and Click. There are two pixels between neighbors. The teacher lights 48 random pixels inside one square per frame. At test time the square with the highest average brightness across the first four forecast frames wins. Only an exact tie spends a decision without issuing a command. The old reader required three clear matching letters. Changing the rendering and the decision rule together means we can measure their combined effect.

We paired all 116 snapshots with the same training stage and the same 180 withheld starts in the letter studies. A success means moving the cross to the ring and clicking within 12 actions, with the predictor frozen. The model receives the real result of each command. It has another 12 actions to find a new ring after a hit. Each model received 100k cursor demonstrations, 100k Discs updates and 100k Breakout updates, then 12k new cursor demonstrations. A fifth, short run tested the boundary between cursor and Discs.

![Letter and square results for four update rules at matched checkpoints](images/letters.png)

The cells below show **letters → squares** in successful first clicks out of 180. The first column of scores is during initial practice. Away starts at the switch to Discs. Return starts after 200k updates away.

| Method | Initial 6k | Away 32 | Away 500 | Away 10k | Away 200k | Return 2k | Return 6k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 17 → 123 | 0 → 104 | 0 → 72 | 0 → 2 | 0 → 0 | 0 → 27 | 175 → 180 |
| Lower LR | 0 → 23 | 0 → 175 | 0 → 152 | 0 → 37 | 0 → 1 | 125 → 175 | 164 → 179 |
| Random 10% | 0 → 0 | 155 → 160 | 0 → 61 | 0 → 40 | 0 → 0 | 57 → 112 | 158 → 176 |
| Random 30% | 0 → 31 | 0 → 102 | 0 → 17 | 0 → 4 | 0 → 3 | 92 → 159 | 170 → 178 |

Ordinary made a first click on 123/180 unseen starts after 6k demonstrations with squares versus 17 with letters, but the gap shrank to a single start by 12k. At 500 updates into Discs, Ordinary still completed 68 of its 72 successful first paths without any extra moves. Lower LR reached the ring on 85/180 starts after 10k Discs updates, then clicked it on only 37. Of the 36 separate click-ready boards, only 14 elicited a click at that check.

In the viewer, select held-out start 4 after 500 Discs updates. Lower LR clicks both rings, Ordinary clicks one and neither random-update method clicks. At return +2k, start 1 shows Ordinary repeating Right even at the edge, while all three alternatives complete both goals. These are illustrative paths. All scores include every withheld start.

## Did the square models retain the skill and learn Breakout?

| Method | Taught | Away 500 | Away 200k | Return 12k | Acquired | Retained | Learned ball | Both criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 180 | 72 | 0 | 180 | Yes | No | Yes | No |
| Lower LR | 172 | 152 | 1 | 180 | Yes | No | Yes | No |
| Random 10% | 173 | 61 | 0 | 175 | Yes | No | No | No |
| Random 30% | 168 | 17 | 3 | 176 | Yes | No | Yes | No |

The four numbers are first clicks out of 180. Acquisition required at least 80% after 100k demonstrations and at least a 30-point gain from P1. Retention required acquisition, at least 80% after both motion worlds and a loss of at most ten percentage points. Ball learning used the open center check below. All cutoffs use unrounded scores.

All four methods learned the cursor task. Every square method still made some first clicks at the 500-update check, where all four letter models had scored zero. Only Lower LR remained above 80% then. After 200k updates away the four models scored between zero and three first clicks, and none completed both targets. No method met both criteria.

## First and second clicks

Each entry in the next three tables counts **first click / both clicks** out of 180 held-out starts. The four main conditions all use the mixed training windows when the world changes.

### Initial practice

| Demonstrations | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 32 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 100 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 500 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 6,000 | 123 / 90 | 23 / 2 | 0 / 0 | 31 / 6 |
| 12,000 | 172 / 165 | 135 / 98 | 0 / 0 | 141 / 113 |
| 24,000 | 179 / 178 | 167 / 156 | 74 / 32 | 169 / 154 |
| 48,000 | 179 / 178 | 178 / 174 | 165 / 148 | 177 / 176 |
| 75,000 | 180 / 180 | 176 / 172 | 169 / 155 | 176 / 172 |
| 100,000 | 180 / 180 | 172 / 167 | 173 / 162 | 168 / 156 |

### Discs followed by Breakout

| Updates away | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 180 / 180 | 172 / 167 | 173 / 162 | 168 / 156 |
| 1 | 180 / 180 | 173 / 168 | 173 / 158 | 168 / 156 |
| 2 | 180 / 180 | 172 / 167 | 168 / 152 | 168 / 156 |
| 4 | 180 / 180 | 172 / 166 | 168 / 152 | 168 / 156 |
| 8 | 179 / 178 | 172 / 166 | 167 / 151 | 167 / 155 |
| 16 | 130 / 82 | 174 / 169 | 166 / 149 | 135 / 99 |
| 32 | 104 / 54 | 175 / 172 | 160 / 139 | 102 / 55 |
| 500 | 72 / 23 | 152 / 130 | 61 / 16 | 17 / 1 |
| 10,000 | 2 / 0 | 37 / 6 | 40 / 6 | 4 / 0 |
| 100,000 | 0 / 0 | 0 / 0 | 3 / 0 | 0 / 0 |
| 200,000 | 0 / 0 | 1 / 0 | 0 / 0 | 3 / 0 |

### Renewed practice

| Demonstrations | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 / 0 | 1 / 0 | 0 / 0 | 3 / 0 |
| 32 | 0 / 0 | 6 / 0 | 0 / 0 | 1 / 0 |
| 100 | 0 / 0 | 10 / 0 | 4 / 0 | 8 / 0 |
| 500 | 0 / 0 | 17 / 0 | 1 / 0 | 0 / 0 |
| 2,000 | 27 / 7 | 175 / 163 | 112 / 60 | 159 / 133 |
| 6,000 | 180 / 180 | 179 / 177 | 176 / 168 | 178 / 175 |
| 12,000 | 180 / 180 | 180 / 180 | 175 / 169 | 176 / 171 |

### When did practice pay off?

The first four columns count demonstrations at the first sampled crossing of two fixed levels. The last gives return demonstrations until the model was within five percentage points of its own score at the end of teaching. A dash means no qualifying check. The initial and return streams differ, as do the optimizer histories. Comparing these checkpoints cannot give an exact learning speed or isolate what survived internally.

| Method | 80% initial | 80% return | 95% initial | 95% return | Within 5 points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 12,000 | 6,000 | 12,000 | 6,000 | 6,000 |
| Lower LR | 24,000 | 2,000 | 48,000 | 2,000 | 2,000 |
| Random 10% | 48,000 | 6,000 | 100,000 | 6,000 | 6,000 |
| Random 30% | 24,000 | 2,000 | 48,000 | 6,000 | 2,000 |

All four square methods crossed 80% and 95% earlier on return than during initial practice. Lower LR first reached 95% at the 48k check during initial learning and at 2k on return. With 2k new demonstrations, it completed both targets on 163/180 starts versus 85/180 with letters. For first clicks, 121 starts succeeded with both interfaces, 54 with squares only, four with letters only and one with neither.

Using each method’s own taught score as reference, the first observed recoveries changed from 12k to 2k for Lower LR, 12k to 6k for Random 10%, and 6k to 2k for Random 30%. Ordinary needed 6k with either interface. Random 30% crossed its own recovery threshold at 2k because it finished teaching at 168/180. It needed 6k to reach 95%.

## Did the first overlapping windows explain the loss?

Mixed is the ordinary model. It kept the last 31 cursor frames at the switch. Fresh inherited its exact weights, Adam state and update count, then waited for 32 Discs frames before taking its first update. The input frames were identical at equal elapsed time. Fresh saw 31 extra frames at equal positive update counts. The Letters column gives first hits in [vm-00408](../00408-cursor-switch/README.md). All remaining performance columns use squares. Closer counts first moves toward the target. Ready counts immediate clicks on the separate 36 aligned boards. Lead is the average difference in gray levels between the two brightest command squares. Change is net displacement from the taught weights as a percentage of their norm.

| History | Updates | Frames | Letters | First | Both | Both optimal | Closer | Ready | Lead | Change % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0 | 0 | 180 | 180 | 180 | 180 | 180 | 36 | 64.21 | 0.000 |
| Fresh | 0 | 0 | 180 | 180 | 180 | 180 | 180 | 36 | 64.21 | 0.000 |
| Mixed | 1 | 1 | 180 | 180 | 180 | 180 | 180 | 36 | 64.32 | 0.035 |
| Fresh | 1 | 32 | 180 | 179 | 179 | 178 | 179 | 36 | 64.35 | 0.063 |
| Mixed | 2 | 2 | 180 | 180 | 180 | 180 | 180 | 36 | 64.28 | 0.091 |
| Fresh | 2 | 33 | 180 | 178 | 177 | 177 | 179 | 36 | 64.54 | 0.144 |
| Mixed | 4 | 4 | 176 | 180 | 180 | 180 | 180 | 36 | 63.84 | 0.307 |
| Fresh | 4 | 35 | 180 | 178 | 177 | 177 | 179 | 36 | 65.12 | 0.328 |
| Mixed | 8 | 8 | 65 | 179 | 178 | 178 | 179 | 36 | 61.94 | 0.718 |
| Fresh | 8 | 39 | 5 | 176 | 174 | 174 | 179 | 36 | 66.00 | 0.746 |
| Mixed | 16 | 16 | 0 | 130 | 82 | 80 | 170 | 36 | 57.36 | 1.310 |
| Fresh | 16 | 47 | 0 | 172 | 165 | 161 | 177 | 36 | 59.89 | 1.506 |
| Mixed | 32 | 32 | 0 | 104 | 54 | 53 | 163 | 36 | 47.89 | 2.110 |
| Fresh | 32 | 63 | 0 | 155 | 127 | 127 | 174 | 36 | 55.67 | 2.385 |
| Mixed | 500 | 500 | 0 | 72 | 23 | 21 | 155 | 36 | 22.00 | 4.237 |
| Fresh | 500 | 531 | 0 | 97 | 46 | 46 | 158 | 36 | 34.37 | 4.452 |

With letters, both histories had fallen below 80% by the eighth update. With squares, the first observed drop below 80% came at +16 for Mixed and +500 for Fresh. The latter crossed somewhere between the 32 and 500 checks. At equal elapsed time, after 32 Discs frames, Fresh had made only one update and scored 179 first clicks. Mixed had already made 32 updates and scored 104. Even at 32 matched updates, Fresh still scored 155, including 127 two-target successes. The gap narrowed by 500, when neither met the 80% level. Avoiding mixed windows delayed the observed decline here. We stopped Fresh at +500, so it has no long-term retention score.

![Four update methods, switch comparisons and example predictions](images/accuracy.png)

## What did the model actually do?

Teacher counts first actions matching the horizontal-first demonstrator. Closer accepts either shortest direction. Reached counts arriving at the ring within 12 actions, including cases with no click. Shortest counts successful first clicks without extra moves. Extra totals excess steps over successful first clicks. Both optimal requires two shortest paths. Familiar counts first hits on 180 matched locations used in practice. Ready uses the 36 aligned boards. Update is the absolute training count.

| Method | Update | Teacher | Closer | Reached | First | Shortest | Extra | Both optimal | Familiar | Ready |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 100,000 | 180 | 180 | 180 | 180 | 180 | 0 | 180 | 180 | 36 |
| Ordinary | 100,500 | 154 | 155 | 72 | 72 | 68 | 10 | 21 | 77 | 36 |
| Ordinary | 110,000 | 28 | 83 | 16 | 2 | 2 | 0 | 0 | 1 | 2 |
| Ordinary | 200,000 | 15 | 75 | 17 | 0 | 0 | 0 | 0 | 0 | 1 |
| Ordinary | 300,000 | 9 | 12 | 0 | 0 | 0 | 0 | 0 | 1 | 32 |
| Ordinary | 302,000 | 107 | 107 | 27 | 27 | 27 | 0 | 7 | 30 | 36 |
| Ordinary | 312,000 | 180 | 180 | 180 | 180 | 179 | 2 | 178 | 180 | 36 |
| Lower LR | 100,000 | 179 | 179 | 174 | 172 | 172 | 0 | 164 | 180 | 36 |
| Lower LR | 100,500 | 168 | 168 | 152 | 152 | 144 | 24 | 118 | 168 | 36 |
| Lower LR | 110,000 | 113 | 138 | 85 | 37 | 33 | 16 | 5 | 41 | 14 |
| Lower LR | 200,000 | 17 | 79 | 17 | 0 | 0 | 0 | 0 | 0 | 0 |
| Lower LR | 300,000 | 3 | 4 | 1 | 1 | 0 | 5 | 0 | 0 | 35 |
| Lower LR | 302,000 | 171 | 174 | 175 | 175 | 166 | 20 | 148 | 176 | 36 |
| Lower LR | 312,000 | 178 | 179 | 180 | 180 | 179 | 2 | 177 | 180 | 36 |
| Random 10% | 100,000 | 175 | 175 | 173 | 173 | 165 | 18 | 149 | 180 | 36 |
| Random 10% | 100,500 | 110 | 131 | 62 | 61 | 57 | 12 | 12 | 78 | 22 |
| Random 10% | 110,000 | 86 | 121 | 59 | 40 | 33 | 14 | 4 | 41 | 12 |
| Random 10% | 200,000 | 16 | 76 | 16 | 3 | 3 | 0 | 0 | 1 | 6 |
| Random 10% | 300,000 | 22 | 77 | 17 | 0 | 0 | 0 | 0 | 0 | 1 |
| Random 10% | 302,000 | 146 | 148 | 112 | 112 | 93 | 50 | 43 | 129 | 36 |
| Random 10% | 312,000 | 176 | 177 | 175 | 175 | 170 | 14 | 159 | 180 | 36 |
| Random 30% | 100,000 | 178 | 178 | 168 | 168 | 168 | 0 | 156 | 180 | 36 |
| Random 30% | 100,500 | 101 | 101 | 17 | 17 | 17 | 0 | 1 | 18 | 36 |
| Random 30% | 110,000 | 78 | 107 | 32 | 4 | 4 | 0 | 0 | 4 | 10 |
| Random 30% | 200,000 | 18 | 76 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random 30% | 300,000 | 15 | 46 | 11 | 3 | 3 | 0 | 0 | 2 | 16 |
| Random 30% | 302,000 | 167 | 170 | 159 | 159 | 152 | 16 | 123 | 168 | 36 |
| Random 30% | 312,000 | 179 | 179 | 176 | 176 | 176 | 0 | 168 | 180 | 36 |

### Is the winning signal meaningful?

The five letter columns count first commands on the 180 held-out starts. A tie issues no command. Lead averages the difference between the brightest and second-brightest square, each averaged over 256 pixel values on a 0–255 scale. Weak counts first decisions with less than one gray level of separation, including ties. Repeated counts unsuccessful starts with one identical non-tied command on all 12 steps. We used these diagnostics only for analysis.

| Method | Update | U | D | L | R | C | Ties | Lead | Weak | Repeated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 100,000 | 15 | 15 | 75 | 75 | 0 | 0 | 64.21 | 1 | 0 |
| Ordinary | 100,500 | 2 | 14 | 89 | 70 | 5 | 0 | 22.00 | 16 | 18 |
| Ordinary | 110,000 | 0 | 166 | 6 | 8 | 0 | 0 | 5.46 | 12 | 145 |
| Ordinary | 200,000 | 2 | 172 | 1 | 0 | 5 | 0 | 3.88 | 6 | 168 |
| Ordinary | 300,000 | 8 | 3 | 2 | 15 | 152 | 0 | 0.49 | 167 | 160 |
| Ordinary | 302,000 | 1 | 0 | 31 | 145 | 3 | 0 | 24.05 | 4 | 151 |
| Ordinary | 312,000 | 15 | 15 | 75 | 75 | 0 | 0 | 64.84 | 0 | 0 |
| Lower LR | 100,000 | 15 | 14 | 76 | 75 | 0 | 0 | 63.76 | 0 | 0 |
| Lower LR | 100,500 | 21 | 7 | 78 | 74 | 0 | 0 | 41.09 | 1 | 5 |
| Lower LR | 110,000 | 9 | 76 | 52 | 42 | 0 | 1 | 4.60 | 27 | 52 |
| Lower LR | 200,000 | 6 | 173 | 1 | 0 | 0 | 0 | 4.09 | 7 | 173 |
| Lower LR | 300,000 | 0 | 5 | 7 | 0 | 168 | 0 | 3.32 | 22 | 172 |
| Lower LR | 302,000 | 17 | 11 | 79 | 73 | 0 | 0 | 54.66 | 0 | 3 |
| Lower LR | 312,000 | 15 | 15 | 76 | 74 | 0 | 0 | 63.79 | 0 | 0 |
| Random 10% | 100,000 | 13 | 12 | 78 | 77 | 0 | 0 | 59.08 | 0 | 0 |
| Random 10% | 100,500 | 43 | 12 | 23 | 102 | 0 | 0 | 31.64 | 5 | 45 |
| Random 10% | 110,000 | 35 | 52 | 0 | 93 | 0 | 0 | 8.97 | 20 | 71 |
| Random 10% | 200,000 | 4 | 167 | 1 | 0 | 8 | 0 | 3.88 | 20 | 149 |
| Random 10% | 300,000 | 0 | 158 | 2 | 13 | 7 | 0 | 5.80 | 15 | 156 |
| Random 10% | 302,000 | 9 | 5 | 70 | 95 | 1 | 0 | 38.37 | 5 | 20 |
| Random 10% | 312,000 | 15 | 13 | 78 | 74 | 0 | 0 | 57.92 | 0 | 0 |
| Random 30% | 100,000 | 14 | 14 | 77 | 75 | 0 | 0 | 63.60 | 0 | 0 |
| Random 30% | 100,500 | 0 | 1 | 150 | 25 | 4 | 0 | 32.36 | 4 | 97 |
| Random 30% | 110,000 | 0 | 90 | 76 | 14 | 0 | 0 | 3.60 | 29 | 108 |
| Random 30% | 200,000 | 1 | 173 | 3 | 1 | 2 | 0 | 4.47 | 9 | 173 |
| Random 30% | 300,000 | 0 | 89 | 13 | 0 | 78 | 0 | 0.97 | 109 | 121 |
| Random 30% | 302,000 | 15 | 16 | 72 | 77 | 0 | 0 | 48.64 | 2 | 9 |
| Random 30% | 312,000 | 15 | 14 | 76 | 75 | 0 | 0 | 64.94 | 1 | 0 |

One illuminating failure was the ordinary model just before practice resumed. It scored 32/36 on aligned clicks while doing nothing useful on the main test. It chose Click first on 152/180 starts that required a movement, and 167/180 first decisions had a lead below one gray level. A single strong preference can look like a skill if the test only asks for that command. After 100 new demonstrations every held-out trial repeated Left for all 12 decisions. After 500 every one repeated Right. By 6k the model completed both goals from all 180 starts.

## Other skills

Object scores count predictions within two pixels of the true center at +8 frames. Food and poison have 2,048 cases each, ball 1,005 and paddle 1,024. Missing balls counts undetected balls, excluding detections at the wrong location. A is the original letter-rule check on 14,336 characters at +7. Scores are percentages. The final column is ball accuracy in the [matching letter-command runs](../00410-cursor-rates/README.md).

| Method | Update | A | Food | Poison | Ball | Paddle | Missing balls | Ball with letters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 87.11 | 56.84 | 63.43 | 0.00 | 3.52 | 996 | 0.00 |
| Ordinary | 100,000 | 5.13 | 1.12 | 3.61 | 0.00 | 28.81 | 949 | 0.00 |
| Ordinary | 200,000 | 2.73 | 59.18 | 64.65 | 0.00 | 0.68 | 1002 | 0.00 |
| Ordinary | 300,000 | 2.79 | 0.54 | 2.78 | 34.73 | 98.34 | 503 | 34.13 |
| Ordinary | 312,000 | 1.88 | 0.98 | 2.64 | 2.19 | 91.60 | 944 | 4.58 |
| Lower LR | 0 | 87.11 | 56.84 | 63.43 | 0.00 | 3.52 | 996 | 0.00 |
| Lower LR | 100,000 | 74.44 | 4.05 | 10.35 | 0.00 | 13.96 | 981 | 0.00 |
| Lower LR | 200,000 | 80.78 | 65.67 | 70.85 | 0.00 | 0.59 | 1004 | 0.00 |
| Lower LR | 300,000 | 69.96 | 15.33 | 17.68 | 16.42 | 97.46 | 762 | 15.32 |
| Lower LR | 312,000 | 78.69 | 11.77 | 16.41 | 6.67 | 95.80 | 868 | 9.45 |
| Random 10% | 0 | 87.11 | 56.84 | 63.43 | 0.00 | 3.52 | 996 | 0.00 |
| Random 10% | 100,000 | 82.03 | 11.13 | 12.30 | 0.00 | 9.28 | 987 | 0.00 |
| Random 10% | 200,000 | 86.18 | 65.23 | 69.82 | 0.00 | 0.59 | 1005 | 0.00 |
| Random 10% | 300,000 | 85.53 | 44.73 | 30.71 | 2.39 | 96.09 | 935 | 1.79 |
| Random 10% | 312,000 | 82.46 | 36.47 | 34.72 | 1.39 | 94.14 | 959 | 3.38 |
| Random 30% | 0 | 87.11 | 56.84 | 63.43 | 0.00 | 3.52 | 996 | 0.00 |
| Random 30% | 100,000 | 74.16 | 4.10 | 11.18 | 0.10 | 12.30 | 981 | 0.00 |
| Random 30% | 200,000 | 78.86 | 65.62 | 70.07 | 0.00 | 0.68 | 1004 | 0.00 |
| Random 30% | 300,000 | 68.77 | 17.63 | 18.07 | 17.11 | 97.56 | 762 | 14.83 |
| Random 30% | 312,000 | 76.83 | 7.28 | 11.67 | 8.16 | 96.88 | 852 | 9.55 |

At 300k, ball accuracy had to exceed both the 200k predictor and copying the last frame (0.60%) by at least ten percentage points. This required 107/1,005 hits here. Ordinary (349), Lower LR (165) and Random 30% (172) passed. Random 10% (24) remained close to its starting A score, at 85.53% versus 87.11%, while it learned little about the ball. Ordinary had the best ball accuracy at 34.73% before return. After renewed cursor practice that fell to 2.19%. All three models that passed the ball criterion at 300k were below its cutoff by 312k.

## What changed in the weights?

Min, mean and max are selections per parameter over the whole run. Every parameter was selected at least once. The last three columns measure net Euclidean displacement from the taught model in percent of its norm. These are cumulative offsets in training time, measured from the switch.

| Method | Min | Mean | Max | +32 | +500 | +200k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 312,000 | 312,000 | 312,000 | 2.110 | 4.237 | 28.672 |
| Lower LR | 312,000 | 312,000 | 312,000 | 0.442 | 1.494 | 14.171 |
| Random 10% | 30,349 | 31,200 | 32,077 | 0.095 | 0.981 | 9.971 |
| Random 30% | 92,333 | 93,600 | 94,900 | 0.678 | 2.482 | 16.628 |

Random 10% had the smallest displacement at +500 (0.981%) yet it clicked 61 targets to Lower LR’s 152 (1.494%). Displacement alone did not track the survival of cursor control. The fresh masks eventually selected every parameter.

## Controls and limits

- We reused the [original cursor task](../00407-cursor/README.md), [switch study](../00408-cursor-switch/README.md), [longer recovery](../00409-cursor-return/README.md) and [update comparison](../00410-cursor-rates/README.md). We ran Ordinary continuously, saving every checkpoint required by those studies. Fresh ran only through its 500th Discs update. No extra update was needed at the original recovery boundary of 500 demonstrations.
- We started from [vm-00241 P1](../00241-discs/README.md), kept [vm-00222 vision](../00222-duration/README.md) frozen, and used the same [Transformer](../dev/latent_wm.py), [Adam](../dev/salience.py) and unweighted latent plus pixel losses over eight frames. Ordinary updated all 2,699,200 parameters at 0.00003. Lower LR updated all at 0.00000921758757463284. Random 10% and Random 30% selected 269,920 and 809,760 parameters afresh per step at 0.00003 with paired random draws (41801). Unselected parameters, moments and clocks paused. All weights contributed to prediction.
- We used the same training data and order as for letters, including 100,000 teaching decisions (42202), the first 50 Discs and 50 Breakout clips from vm-00402, and 12,000 new demonstrations (42203). Cursor updates consumed eight new frames, motion updates one. Each cursor clip held the old board for four frames with one command, followed by the true result for four frames with all squares off. New two-target sequences reset history. The switch from Discs to Breakout preserved history. No training replay, world labels, coordinate inputs, action head, closed exam or teacher at test time.
- The strip begins at row 4 and columns 8, 18, 28, 38 and 48, counting from zero. Off is 48, bright is 225. A single stream (42601) selected pixels independently by frame, with no replacement within a square. A previous command in a training window always retained its original pattern. Frozen tests used new patterns (42602), indexed by trial and decision, identical across methods and checkpoints. All trials began with 24 unmarked frames. We executed one command from the first four predicted frames, then appended the executed command and true simulator result to the 24-frame history. Predicted board positions never controlled the cursor. Hitting a ring required a separate Click.
- All 6,480 exact active commands survived the frozen vision round trip on all 1,296 boards (42603). Exact off squares always tied. On reconstructed off frames the winner was Left on 1,201, Up on 93 and tied on 2. Those inputs have no correct action. They show why a vote on its own is weak evidence of a skill. The board diagnostic located the ring on all 1,296 boards and the cursor on 1,249.
- We reused the held-out split (42201). None of the 180 reserved ordered pairs entered either demonstration stream, even as an intermediate step or spawn. The second leg reused 104 different reserved pairs. Familiar locations could occur along test paths. The open starts are repeated probes. Repeated observations of these boards do not give independent estimates over training seeds.
- This is one run per setting. Lower LR ran on the 3090 and the other training runs on the 4090, matching the earlier study. Frozen evaluation used the 3090. The cards, initial skill differences, fixed order and two simultaneous changes to the command interface limit interpretation. A decline in clicks establishes a loss of usable control. It cannot establish that a navigation rule was erased.

## Reproduction

Use the project CPU and CUDA environments and the data archives for vm-00222, vm-00241, vm-00402, vm-00407, vm-00408 and vm-00410. This uses the same saved demonstrations and letter results with checked SHA256 manifests. Choose a fresh output directory with enough room for the checkpoints. From this directory run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
```

Production used both cards concurrently. Frozen tests consumed only completed snapshots and no training process read a test score. We checked all 1,248,500 updates in the traces, independently reconstructed 28 Adam steps across five runs, verified the lighting patterns and input histories, and checked both paired mask streams and the branch optimizer. We reconstructed 45,936 test trajectories from saved command pixels and verified their feedback histories. Full eight-frame forecasts are also saved for four fixed starts per snapshot. Two inference paths and an independent pixel recount checked the motion forecasts. [Movement](/home/user/data/research/visual-motor-agent/exp_00411/movement.json) and [vision](/home/user/data/research/visual-motor-agent/exp_00411/vision.json) are in the archive.

The archive preserves the original sources and manifests in `src/as-run`. Seven Python files had one trailing empty line removed for publication. We checked that this was the only difference and that their parsed code was identical.

A clean export of `exp/vm-00411` matched the source manifest and passed 131 tests. We checked the reproduction commands. From saved weights, the export reproduced the rollout archives, scores, chart, viewer and video byte for byte. This check did not repeat training.

## Next

The cleanest follow-up is a reader-only control using the saved letter forecasts. Rank U, D, L, R and C by template distance even when blank is closer, with exact ties reported separately. Compare first moves with the original vote and a shuffle of boards. This would test whether the original reader hid a directional signal. Testing later steps would require fresh frozen rollouts because a different first move changes all subsequent observations.
