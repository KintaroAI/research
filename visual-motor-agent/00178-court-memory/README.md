# vm-00178 — Breakout — Persistent tokens

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00192](../tasks/00192-court-memory.md) · [Makefile](Makefile) · [Model](../dev/memory_wm.py)

**The recurrent state kept the paddle much better than the ball.** We hid 32 frames and evaluated the next block’s final frame, 40 ticks after the last observation. Across six checkpoints from 70k to 120k, Carry located **71.1% of paddles** but just **1.1% of eligible balls**. Recent, which had lost its last real inputs by then, placed neither. The primary difference on the ball fell below the three-point threshold on both seeds.

**Continuing on predicted grids was much more effective for the ball.** Single reached **39.8%** on balls after the same gap and 73.7% on paddles. It led Carry on ball accuracy at every nonzero gap, including all six checkpoint omissions. The two approaches differ in architecture and training as well as what they feed in during a gap.

At shorter gaps of 8 and 16 frames, carrying memory helped compared with rebuilding it from recent inputs. Ball accuracy rose from 15.5% to 29.6% and from 0.9% to 9.8%, respectively. Single reached 80.3% and 64.7% at those same offsets. The matched disc test gave no consistent advantage for Carry over Recent at any gap.

With ordinary uninterrupted context at +16, Single reached 80.3%, Carry 70.9% and Recent 63.8%. The movie shows these ordinary forecasts. The gap tests below tell a different story about what stays in memory.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00168-persistent-tokens/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. The forecast continues from predicted grids, with no new images.

Carry and Recent train on the same 72-frame windows and the same missing suffixes as in vm-00168. Carry reads up to 64 real frames. Recent reads the latest 24. We compare both with Single from vm-00175. Single fills a gap with its own predictions. We read the eighth frame after gaps of 0, 8, 16, 32 and 64 ticks. The primary comparison is Carry against Recent after 32 missing frames. At 120k we also exchange or clear memory after gaps of 32 and 64 frames. Partners are copies eight apart at the same tick. A forecast earns one point if it is closer to its own future than to its partner’s and half for a tie. Remembering the paddle can identify a scene without locating the ball.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

![Two matched court forecasts around a paddle encounter](images/turn.png)

## What survives a gap

The two recurrent models use a spatial convolution and a shared gated recurrent unit at each of the 16 grid positions. A separate grid of 16 memory tokens accompanies the six latest visual grids. Each training sample has 64 input frames and eight targets. In half the windows on average the entire input is visible. In the rest the last 8, 16, 24 or 32 frames are replaced with zero grids and marked missing for prediction. Reconstruction uses the original images.

At evaluation we begin with 64 real frames and append the gap. At 32 or 64 missing ticks, no observed content remains in the direct 24-frame window. The 64-tick gap is longer than any training gap.

**The state still distinguishes scenes at 120k.** After a 32-frame gap, Carry’s image was closer to the correct future than to the paired future 90.8% of the time, with ties earning half credit. Exchanging the state gave 9.2%, and resetting it gave 50%. After a 64-frame gap the original score was 63.6%. A good scene match can coexist with a missing ball.

### Swapping the memory between two courts

The two rows for each training seed show copies 0 and 8 from exam 3001. Both histories end at tick 700. The first is the paddle hit example from the ordinary forecast movie. Yellow boxes mark the ball in the real future only. Compare the paddle positions in the original and swapped columns. At +40 the reader placed all four original Carry paddles correctly and could not detect any of the four balls. The reset forecasts match within a seed.

![Memory swap and reset at +40 after hiding 32 frames](images/gap32.png)

At twice the longest training gap, Carry’s paddle accuracy fell to 13.9% across the six saves. Single still located 42.2% of paddles. These images show only the final 120k checkpoint.

![Memory swap and reset at +72 after hiding 64 frames](images/gap64.png)

### Reading the gap tables

Position, missing and scene scores are fractions. The column `own` gives the share closer to the correct image with half credit for ties. The column `n` gives the mean number of eligible balls per recording. Distinct gives the share of paired clips that differed before swapping. Pixel error is RMSE in grey levels. A positive position difference favors Carry.

### Ball position differences in percentage points

| Comparison | Seed 1 | Seed 2 | Rule | Stable |
|---|---|---|---|---|
| Carry minus Recent ball gap 0 | -3.23 | +11.61 | unresolved | 6/6 |
| Carry minus Recent ball gap 8 | +7.11 | +21.07 | ahead | 6/6 |
| Carry minus Recent ball gap 16 | +8.01 | +9.64 | ahead | 6/6 |
| Carry minus Recent ball gap 32 | +0.97 | +1.19 | unresolved | 6/6 |
| Carry minus Recent ball gap 64 | +0.05 | +0.10 | unresolved | 6/6 |
| Carry minus Single ball gap 0 | -16.91 | -4.22 | behind | 5/6 |
| Carry minus Single ball gap 8 | -52.61 | -48.84 | behind | 6/6 |
| Carry minus Single ball gap 16 | -61.31 | -48.63 | behind | 6/6 |
| Carry minus Single ball gap 32 | -43.67 | -33.70 | behind | 6/6 |
| Carry minus Single ball gap 64 | -18.35 | -12.99 | behind | 6/6 |

### Eight frames after each gap, six saves

| Model | Seed | Gap | Offset | ball | paddle | lost | rmse | own | n |
|---|---|---|---|---|---|---|---|---|---|
| Carry | 1 | 0 | 8 | 0.7580 | 0.9912 | 0.2264 | 6.1970 | 0.9963 | 251.2500 |
| Carry | 1 | 8 | 16 | 0.3155 | 0.9554 | 0.6256 | 7.5518 | 0.9810 | 252.5000 |
| Carry | 1 | 16 | 24 | 0.0909 | 0.9087 | 0.8333 | 8.5301 | 0.9661 | 250.2500 |
| Carry | 1 | 32 | 40 | 0.0097 | 0.6657 | 0.9369 | 10.5457 | 0.8940 | 248.7500 |
| Carry | 1 | 64 | 72 | 0.0005 | 0.0614 | 0.9780 | 14.7910 | 0.5660 | 252.0000 |
| Carry | 2 | 0 | 8 | 0.8479 | 0.9925 | 0.1262 | 6.1397 | 0.9969 | 251.2500 |
| Carry | 2 | 8 | 16 | 0.2767 | 0.9536 | 0.6739 | 7.8130 | 0.9775 | 252.5000 |
| Carry | 2 | 16 | 24 | 0.1046 | 0.9160 | 0.8481 | 8.4048 | 0.9665 | 250.2500 |
| Carry | 2 | 32 | 40 | 0.0119 | 0.7562 | 0.9586 | 9.7643 | 0.9154 | 248.7500 |
| Carry | 2 | 64 | 72 | 0.0010 | 0.2176 | 0.9683 | 13.7068 | 0.7046 | 252.0000 |
| Recent | 1 | 0 | 8 | 0.7904 | 0.9925 | 0.1939 | 6.0752 | 0.9953 | 251.2500 |
| Recent | 1 | 8 | 16 | 0.2444 | 0.9588 | 0.7082 | 7.6358 | 0.9788 | 252.5000 |
| Recent | 1 | 16 | 24 | 0.0108 | 0.8706 | 0.9625 | 8.8035 | 0.9526 | 250.2500 |
| Recent | 1 | 32 | 40 | 0.0000 | 0.0000 | 1.0000 | 14.2447 | 0.5000 | 248.7500 |
| Recent | 1 | 64 | 72 | 0.0000 | 0.0000 | 1.0000 | 14.2808 | 0.5000 | 252.0000 |
| Recent | 2 | 0 | 8 | 0.7318 | 0.9899 | 0.2377 | 6.3476 | 0.9961 | 251.2500 |
| Recent | 2 | 8 | 16 | 0.0660 | 0.9266 | 0.9008 | 8.2593 | 0.9665 | 252.5000 |
| Recent | 2 | 16 | 24 | 0.0082 | 0.8289 | 0.9672 | 9.1169 | 0.9437 | 250.2500 |
| Recent | 2 | 32 | 40 | 0.0000 | 0.0000 | 1.0000 | 14.2437 | 0.5000 | 248.7500 |
| Recent | 2 | 64 | 72 | 0.0000 | 0.0000 | 1.0000 | 14.2804 | 0.5000 | 252.0000 |
| Single | 1 | 0 | 8 | 0.9272 | 0.9951 | 0.0569 | 5.7019 | 0.9972 | 251.2500 |
| Single | 1 | 8 | 16 | 0.8416 | 0.9647 | 0.0635 | 7.4652 | 0.9836 | 252.5000 |
| Single | 1 | 16 | 24 | 0.7040 | 0.9258 | 0.0767 | 8.9926 | 0.9608 | 250.2500 |
| Single | 1 | 32 | 40 | 0.4463 | 0.7677 | 0.1356 | 11.1796 | 0.9119 | 248.7500 |
| Single | 1 | 64 | 72 | 0.1840 | 0.4539 | 0.3316 | 14.5766 | 0.7910 | 252.0000 |
| Single | 2 | 0 | 8 | 0.8900 | 0.9907 | 0.0796 | 6.1040 | 0.9958 | 251.2500 |
| Single | 2 | 8 | 16 | 0.7652 | 0.9582 | 0.0929 | 7.9232 | 0.9804 | 252.5000 |
| Single | 2 | 16 | 24 | 0.5909 | 0.8999 | 0.1201 | 9.3756 | 0.9552 | 250.2500 |
| Single | 2 | 32 | 40 | 0.3488 | 0.7059 | 0.1836 | 11.5007 | 0.9047 | 248.7500 |
| Single | 2 | 64 | 72 | 0.1309 | 0.3903 | 0.4116 | 14.6525 | 0.7659 | 252.0000 |

### Paired histories at 120k

| Model | Seed | Gap | State | ball | paddle | lost | rmse | own | n | Distinct |
|---|---|---|---|---|---|---|---|---|---|---|
| Carry | 1 | 32 | original | 0.0110 | 0.6797 | 0.9008 | 10.7615 | 0.8979 | 248.7500 | 1.0000 |
| Carry | 1 | 32 | swap | 0.0020 | 0.1025 | 0.9667 | 18.2245 | 0.1021 | 248.7500 | — |
| Carry | 1 | 32 | reset | 0.0040 | 0.0918 | 0.9568 | 17.2942 | 0.5000 | 248.7500 | — |
| Carry | 1 | 64 | original | 0.0010 | 0.1055 | 0.9593 | 14.9335 | 0.5942 | 252.0000 | 1.0000 |
| Carry | 1 | 64 | swap | 0.0000 | 0.0576 | 0.9871 | 16.0728 | 0.4058 | 252.0000 | — |
| Carry | 1 | 64 | reset | 0.0020 | 0.0889 | 0.9693 | 17.4011 | 0.5000 | 252.0000 | — |
| Carry | 2 | 32 | original | 0.0201 | 0.7480 | 0.9358 | 9.7529 | 0.9189 | 248.7500 | 1.0000 |
| Carry | 2 | 32 | swap | 0.0020 | 0.1025 | 0.9738 | 17.9397 | 0.0811 | 248.7500 | — |
| Carry | 2 | 32 | reset | 0.0000 | 0.0000 | 1.0000 | 14.6275 | 0.5000 | 248.7500 | — |
| Carry | 2 | 64 | original | 0.0010 | 0.2031 | 0.9653 | 13.8603 | 0.6787 | 252.0000 | 1.0000 |
| Carry | 2 | 64 | swap | 0.0000 | 0.0596 | 0.9851 | 16.1412 | 0.3213 | 252.0000 | — |
| Carry | 2 | 64 | reset | 0.0000 | 0.0000 | 1.0000 | 14.6619 | 0.5000 | 252.0000 | — |
| Recent | 1 | 32 | original | 0.0000 | 0.0000 | 1.0000 | 14.2396 | 0.5000 | 248.7500 | 0.0000 |
| Recent | 1 | 32 | swap | 0.0000 | 0.0000 | 1.0000 | 14.2396 | 0.5000 | 248.7500 | — |
| Recent | 1 | 32 | reset | 0.0000 | 0.0000 | 1.0000 | 14.3056 | 0.5000 | 248.7500 | — |
| Recent | 1 | 64 | original | 0.0000 | 0.0000 | 1.0000 | 14.2746 | 0.5000 | 252.0000 | 0.0000 |
| Recent | 1 | 64 | swap | 0.0000 | 0.0000 | 1.0000 | 14.2746 | 0.5000 | 252.0000 | — |
| Recent | 1 | 64 | reset | 0.0000 | 0.0000 | 1.0000 | 14.3456 | 0.5000 | 252.0000 | — |
| Recent | 2 | 32 | original | 0.0000 | 0.0000 | 1.0000 | 14.2352 | 0.5000 | 248.7500 | 0.0000 |
| Recent | 2 | 32 | swap | 0.0000 | 0.0000 | 1.0000 | 14.2352 | 0.5000 | 248.7500 | — |
| Recent | 2 | 32 | reset | 0.0000 | 0.0000 | 1.0000 | 14.2386 | 0.5000 | 248.7500 | — |
| Recent | 2 | 64 | original | 0.0000 | 0.0000 | 1.0000 | 14.2740 | 0.5000 | 252.0000 | 0.0000 |
| Recent | 2 | 64 | swap | 0.0000 | 0.0000 | 1.0000 | 14.2740 | 0.5000 | 252.0000 | — |
| Recent | 2 | 64 | reset | 0.0000 | 0.0000 | 1.0000 | 14.2780 | 0.5000 | 252.0000 | — |

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Carry minus Recent | +8 | +0.70 | unresolved (6/6) | +4.19 | unresolved (6/6) |
| Carry minus Recent | +16 | +0.23 | unresolved (6/6) | +7.06 | unresolved (6/6) |
| Carry minus Single | +8 | -1.28 | unresolved (6/6) | -10.57 | behind (5/6) |
| Carry minus Single | +16 | -2.12 | unresolved (6/6) | -9.45 | unresolved (3/6) |
| Recent minus Single | +8 | -1.98 | unresolved (6/6) | -14.75 | behind (6/6) |
| Recent minus Single | +16 | -2.35 | unresolved (6/6) | -16.51 | behind (6/6) |

### Eight frames after a gap

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Carry minus Recent | gap 0 | +0.70 | unresolved (6/6) | +4.19 | unresolved (6/6) |
| Carry minus Recent | gap 8 | +0.18 | unresolved (6/6) | +14.09 | ahead (6/6) |
| Carry minus Recent | gap 16 | +0.11 | unresolved (6/6) | +8.82 | ahead (6/6) |
| Carry minus Recent | gap 32 | +0.00 | unresolved (6/6) | +1.08 | unresolved (6/6) |
| Carry minus Recent | gap 64 | +0.00 | unresolved (6/6) | +0.07 | unresolved (6/6) |
| Carry minus Single | gap 0 | -1.28 | unresolved (6/6) | -10.57 | behind (5/6) |
| Carry minus Single | gap 8 | -8.47 | behind (6/6) | -50.72 | behind (6/6) |
| Carry minus Single | gap 16 | -8.13 | behind (6/6) | -54.97 | behind (6/6) |
| Carry minus Single | gap 32 | -1.95 | unresolved (6/6) | -38.68 | behind (6/6) |
| Carry minus Single | gap 64 | -0.54 | unresolved (6/6) | -15.67 | behind (6/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 70k–120k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 90.9 | 80.3 | 50.7 | 19.6 | 8.8 |
| Carry | 80.3 | 70.9 | 41.0 | 12.6 | 5.0 |
| Recent | 76.1 | 63.8 | 37.0 | 11.4 | 4.3 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 70k–120k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 99.3 | 96.1 | 84.1 | 48.1 | 27.3 |
| Carry | 99.2 | 96.1 | 84.8 | 46.4 | 25.6 |
| Recent | 99.1 | 95.8 | 81.5 | 42.9 | 22.2 |
| Straight line | 47.0 | 21.5 | 10.7 | 3.1 | 4.3 |

Each exam, training seed and checkpoint has equal weight. The straight line extends the motion measured in the last two observed frames.

### Eligible balls out of 256 starts per exam

| Exam | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| 1001 | Forecast | 251 | 252 | 252 | 250 | 249 |
| 1001 | Straight line | 248 | 247 | 247 | 245 | 244 |
| 3001 | Forecast | 256 | 253 | 248 | 248 | 250 |
| 3001 | Straight line | 249 | 246 | 241 | 241 | 243 |
| 3002 | Forecast | 249 | 253 | 254 | 250 | 253 |
| 3002 | Straight line | 245 | 248 | 249 | 245 | 248 |
| 3003 | Forecast | 249 | 252 | 251 | 249 | 247 |
| 3003 | Straight line | 238 | 241 | 240 | 238 | 236 |

Inactive and partially clipped balls are excluded. The straight line also requires a whole ball in both observed frames. A missed detection counts as a miss.

### Ball accuracy by seed and at the 120k endpoint (%)

| Forecast | Seed | 70k–120k +8 | 70k–120k +16 | 120k +8 | 120k +16 |
|---|---|---|---|---|---|
| Single | 1 | 92.7 | 84.2 | 93.7 | 87.7 |
| Single | 2 | 89.0 | 76.5 | 92.5 | 85.0 |
| Carry | 1 | 75.8 | 67.7 | 88.3 | 82.5 |
| Carry | 2 | 84.8 | 74.1 | 90.4 | 78.8 |
| Recent | 1 | 79.0 | 66.5 | 84.7 | 71.5 |
| Recent | 2 | 73.2 | 61.2 | 87.5 | 79.6 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Carry minus Recent | +8 | -3.2 | +11.6 | unresolved | 6/6 |
| Carry minus Recent | +16 | +1.2 | +13.0 | unresolved | 6/6 |
| Carry minus Single | +8 | -16.9 | -4.2 | behind | 5/6 |
| Carry minus Single | +16 | -16.5 | -2.4 | unresolved | 3/6 |
| Recent minus Single | +8 | -13.7 | -15.8 | behind | 6/6 |
| Recent minus Single | +16 | -17.7 | -15.4 | behind | 6/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|---|
| Single | 1 | +8 | 92.2 | 89.5 | 93.4 | 93.9 | 93.4 | 93.7 |
| Single | 1 | +16 | 83.7 | 71.8 | 85.1 | 88.1 | 88.5 | 87.7 |
| Single | 2 | +8 | 83.1 | 88.6 | 90.5 | 90.7 | 88.7 | 92.5 |
| Single | 2 | +16 | 63.3 | 72.2 | 80.4 | 81.2 | 77.0 | 85.0 |
| Carry | 1 | +8 | 68.4 | 61.8 | 75.6 | 77.2 | 83.5 | 88.3 |
| Carry | 1 | +16 | 58.1 | 49.5 | 68.1 | 71.5 | 76.2 | 82.5 |
| Carry | 2 | +8 | 79.6 | 82.6 | 82.2 | 89.8 | 84.2 | 90.4 |
| Carry | 2 | +16 | 68.6 | 74.3 | 65.8 | 85.1 | 72.1 | 78.8 |
| Recent | 1 | +8 | 75.7 | 59.2 | 82.9 | 86.5 | 85.3 | 84.7 |
| Recent | 1 | +16 | 60.5 | 50.3 | 67.7 | 71.6 | 77.4 | 71.5 |
| Recent | 2 | +8 | 51.9 | 68.6 | 74.8 | 85.5 | 70.7 | 87.5 |
| Recent | 2 | +16 | 35.5 | 53.9 | 70.1 | 68.4 | 59.4 | 79.6 |

### Missed detections and fixed reconstructions, 70k–120k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Single | Ball missing | 6.8 | 7.8 | 12.6 | 31.9 | 52.8 |
| Single | Paddle missing | 0.0 | 1.1 | 3.3 | 12.3 | 26.5 |
| Single | Still ball | 0.6 | 0.3 | 0.5 | 0.4 | 0.4 |
| Single | Still paddle | 26.5 | 12.0 | 9.6 | 5.8 | 12.0 |
| Carry | Ball missing | 17.6 | 16.5 | 20.1 | 36.9 | 56.4 |
| Carry | Paddle missing | 0.0 | 1.1 | 2.9 | 10.5 | 23.5 |
| Carry | Still ball | 0.6 | 0.3 | 0.6 | 0.4 | 0.4 |
| Carry | Still paddle | 26.5 | 12.0 | 9.6 | 5.8 | 12.0 |
| Recent | Ball missing | 21.6 | 23.1 | 27.6 | 46.6 | 66.0 |
| Recent | Paddle missing | 0.0 | 1.1 | 3.6 | 11.8 | 27.8 |
| Recent | Still ball | 0.6 | 0.3 | 0.5 | 0.4 | 0.4 |
| Recent | Still paddle | 26.6 | 12.1 | 9.6 | 5.8 | 12.0 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 70k–120k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Single | Rollout | 5.90 | 7.69 | 10.32 | 13.90 | 16.55 |
| Single | Still | 16.08 | 18.96 | 19.90 | 20.35 | 19.48 |
| Carry | Rollout | 6.17 | 7.85 | 10.35 | 13.94 | 16.85 |
| Carry | Still | 16.15 | 19.03 | 19.96 | 20.41 | 19.55 |
| Recent | Rollout | 6.21 | 7.93 | 10.43 | 14.22 | 17.17 |
| Recent | Still | 16.18 | 19.06 | 19.99 | 20.44 | 19.58 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 10k | 20k | 30k | 40k | 50k | 60k | 120k | 120k spread |
|---|---|---|---|---|---|---|---|---|---|
| Single | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.56 |
| Single | 2 | 1 | 4 | 256 | 256 | 256 | 256 | 256 | 13.52 |
| Carry | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.28 |
| Carry | 2 | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 13.29 |
| Recent | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.32 |
| Recent | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.45 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Carry | 1 | 4,176,004 | 68.8 | 29.1 | 879 |
| Carry | 2 | 4,176,004 | 59.7 | 33.5 | 883 |
| Recent | 1 | 4,176,004 | 68.6 | 29.2 | 876 |
| Recent | 2 | 4,176,004 | 60.0 | 33.3 | 882 |

## Verification

We recounted 288 ordinary court records, six comparisons and 36 checkpoint omissions. The separate gap test covered 144 records, ten decisions and 60 omissions. At +40 there were 995 eligible balls across the four recordings per checkpoint and seed. Over all 12 readings Carry had 129 hits, Recent zero and Single 4,748. These counts reuse the same starts. The percentages above give each exam equal weight.

At 120k we checked both gap lengths and the full eight-frame clip hashes. Swapping the recurrent state exchanged the paired forecasts and resetting made both members of each pair identical. This establishes that the state carried scene information. It does not identify the contribution of each object to the image comparison.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Keep the forecast running on predicted grids when observations stop. A future test could carry the recurrent state alongside that rollout during a gap and check whether the combination preserves the ball longer.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00178/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j4 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`. Run `make -j2 probe` and `make probe-check` for the gap and memory tests. Single comes from vm-00175.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00168"` to print the matched comparisons. The run directories are absolute, as in the Makefile.
5. After the gap tests, use `OMP_NUM_THREADS=8 ../dev/venv/bin/python -B ../dev/court_memory_media.py --out "$OUT" --single "$HOME/data/research/visual-motor-agent/exp_00175" --images "$OUT/images" --gaps 32 64` to reproduce the gap figures on CPU.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
