# vm-00168 — Persistent tokens beside the observed clips

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00182](../tasks/00182-persistent-tokens.md) · [Makefile](Makefile) · [Model](../dev/memory_wm.py)

**The recurrent state retained some information about the scene, but the model lost the discs.** After 32 missing frames, neither Carry nor Recent located a single food disc within two pixels at the eighth frame beyond the gap. This is +40 from the last observation. The [primary comparison](../tasks/00182-persistent-tokens.md) stayed unresolved at zero across all six saves from 70k to 120k.

At the 120k checkpoint, Carry’s image after this gap was closer to its own future than to the future of a paired scene **58.7%** of the time, with half credit for ties. Resetting the state gave 50%. Exchanging the states exchanged the predicted clips and reduced the score to 41.3%. After 64 missing frames, the original score was 50.7%.

**Feeding predicted grids forward remains useful.** After an eight-frame gap the existing Single model placed 29.8% of food discs correctly at +16. Carry with explicit missing frames reached 21.3%. Both seeds favored Single under the planned test at gaps of eight and sixteen frames. With continuous observations up to the forecast start, the ordinary +8 and +16 comparisons were unresolved.

![Food and poison position accuracy by model, training seed and forecast horizon](images/forecast.png)

## What is carried

A 4 × 4 grid of 64 values per cell accompanies the six most recent visual grids into the transformer. Those extra 16 tokens come from a recurrent layer. A spatial convolution mixes each four-frame grid with a flag for missing observations. A shared gated recurrent unit updates each spatial position. Each forecast uses one memory grid. To predict on every tick the live stream keeps four alignments, each updated when its next four-frame clip is complete. A forecast rolls a copy forward on predicted grids.

**Carry** updates its memory across all available clips. **Recent** uses the same weights at initialization and the same samples, but constructs its recurrent state from the last six grids only. In a long forecast Recent recomputes that state from its rolling window. **Single** is the historical [vm-00159 Four](../00159-long-clips/README.md) model rescored in [vm-00165](../00165-progressive/README.md). It rolls predicted grids forward through the entire missing interval. Its training and architecture differ.

Every training update uses the latest 72-frame sample plus seven replay windows. The model reconstructs all 72 frames. To forecast the final eight, each training window starts with an empty state. Half the time all 64 input frames are visible. Otherwise, the final 8, 16, 24 or 32 input frames are masked with equal probability. The masked frames become zero grids and their missing flags are set. Only the forecast losses use this restricted view.

In the gap test, both new models first receive all 64 real frames. Then we append a period of missing input, so Carry runs longer than it did in training. The longest gap of 64 is also twice the largest training gap. We score eight frames after each gap. After 32 missing frames the direct 24-frame window is empty of observed content. Any remaining distinction between histories has to reach the transformer through the recurrent state.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## What happens during a gap

The panels show the same tick from two independent worlds. The two rows per seed exchange only the carried state. The rims mark the true object locations. After a gap of 32 the first model paints faint patches. The swap moves those patches between rows. Single still paints solid discs, though it can put them in the wrong place.

![The matched scene, exchanged state and reset after 32 missing frames](images/gap32.png)

Over the six saves at this gap, the reader could not detect 99.84% of food discs for Carry and 49.63% for Single. Single placed 1.95% of all food discs within two pixels. Single’s small position advantage stayed below the three-point threshold. Its image RMSE was higher, 34.78 against 28.47. The nearly blank images illustrate the limitation of measuring pixel error alone.

![The same paired comparison after 64 missing frames](images/gap64.png)

At 120k every paired Carry clip differed from its partner at both long gaps. Every pair for Recent was identical. The two seeds of Carry scored 56.25% and 61.13% for their own scene after 32 missing frames, then 51.76% and 49.61% after 64. This test distinguishes scenes. It cannot establish which particular objects contributed to the difference.

### Gap readings

Each gap is followed by eight forecast frames. The table gives shares on a scale of zero to one. Lost refers to missing food. Own compares pixel errors with ties worth half credit. Each partner comes from the same tick eight copies away. The score counts both directions of each pair. The last column of the comparison table counts omissions that agree out of six.


### Paired comparisons at 70k–120k

| Comparison | Seed 1 | Seed 2 | Rule | Omissions agreeing |
|---|---|---|---|---|
| Carry minus Recent food gap 0 | -0.0088 | 0.0229 | unresolved | 6 |
| Carry minus Recent food gap 8 | -0.0118 | 0.0154 | unresolved | 6 |
| Carry minus Recent food gap 16 | -0.0051 | 0.0073 | unresolved | 6 |
| Carry minus Recent food gap 32 | 0.0000 | 0.0000 | unresolved | 6 |
| Carry minus Recent food gap 64 | 0.0000 | 0.0000 | unresolved | 6 |
| Carry minus Recent centre gap 0 | -0.0057 | 0.0227 | unresolved | 6 |
| Carry minus Recent centre gap 8 | -0.0092 | 0.0192 | unresolved | 6 |
| Carry minus Recent centre gap 16 | -0.0015 | 0.0072 | unresolved | 6 |
| Carry minus Recent centre gap 32 | 0.0000 | 0.0000 | unresolved | 6 |
| Carry minus Recent centre gap 64 | 0.0000 | 0.0000 | unresolved | 6 |
| Carry minus Single food gap 0 | -0.0170 | -0.0085 | unresolved | 6 |
| Carry minus Single food gap 8 | -0.0962 | -0.0732 | behind | 6 |
| Carry minus Single food gap 16 | -0.0899 | -0.0726 | behind | 6 |
| Carry minus Single food gap 32 | -0.0192 | -0.0199 | unresolved | 6 |
| Carry minus Single food gap 64 | -0.0045 | -0.0063 | unresolved | 6 |
| Carry minus Single centre gap 0 | -0.0153 | -0.0090 | unresolved | 6 |
| Carry minus Single centre gap 8 | -0.0971 | -0.0763 | behind | 6 |
| Carry minus Single centre gap 16 | -0.0891 | -0.0745 | behind | 6 |
| Carry minus Single centre gap 32 | -0.0186 | -0.0200 | unresolved | 6 |
| Carry minus Single centre gap 64 | -0.0044 | -0.0059 | unresolved | 6 |

### Mean over four exams and six saves

| Model | Seed | Gap | Tick | food | centre | lost | poison | rmse | own | tie |
|---|---|---|---|---|---|---|---|---|---|---|
| Carry | 1 | 0 | 8 | 0.6938 | 0.6967 | 0.0011 | 0.7979 | 15.4724 | 1.0000 | 0.0000 |
| Carry | 1 | 8 | 16 | 0.2059 | 0.2016 | 0.1301 | 0.3739 | 22.0747 | 0.9937 | 0.0000 |
| Carry | 1 | 16 | 24 | 0.0288 | 0.0289 | 0.6921 | 0.1194 | 26.6026 | 0.8872 | 0.0000 |
| Carry | 1 | 32 | 40 | 0.0000 | 0.0000 | 0.9972 | 0.0005 | 28.6448 | 0.5430 | 0.0000 |
| Carry | 1 | 64 | 72 | 0.0000 | 0.0000 | 0.9998 | 0.0000 | 28.7130 | 0.5153 | 0.0000 |
| Carry | 2 | 0 | 8 | 0.7077 | 0.7068 | 0.0028 | 0.8110 | 15.3315 | 1.0000 | 0.0000 |
| Carry | 2 | 8 | 16 | 0.2199 | 0.2171 | 0.1013 | 0.4047 | 21.6472 | 0.9946 | 0.0000 |
| Carry | 2 | 16 | 24 | 0.0392 | 0.0376 | 0.6532 | 0.1449 | 26.0545 | 0.9110 | 0.0000 |
| Carry | 2 | 32 | 40 | 0.0000 | 0.0000 | 0.9997 | 0.0008 | 28.2986 | 0.5793 | 0.0000 |
| Carry | 2 | 64 | 72 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.4332 | 0.5029 | 0.0000 |
| Recent | 1 | 0 | 8 | 0.7026 | 0.7024 | 0.0015 | 0.8083 | 15.3344 | 1.0000 | 0.0000 |
| Recent | 1 | 8 | 16 | 0.2177 | 0.2108 | 0.1122 | 0.3904 | 21.8324 | 0.9927 | 0.0000 |
| Recent | 1 | 16 | 24 | 0.0339 | 0.0304 | 0.6651 | 0.1353 | 26.1409 | 0.9090 | 0.0000 |
| Recent | 1 | 32 | 40 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3808 | 0.5000 | 0.0000 |
| Recent | 1 | 64 | 72 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3853 | 0.5000 | 0.0000 |
| Recent | 2 | 0 | 8 | 0.6848 | 0.6841 | 0.0025 | 0.8188 | 15.5311 | 1.0000 | 0.0000 |
| Recent | 2 | 8 | 16 | 0.2045 | 0.1979 | 0.1217 | 0.4107 | 21.7739 | 0.9937 | 0.0000 |
| Recent | 2 | 16 | 24 | 0.0319 | 0.0304 | 0.6835 | 0.1408 | 26.1599 | 0.8994 | 0.0000 |
| Recent | 2 | 32 | 40 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3879 | 0.5000 | 0.0000 |
| Recent | 2 | 64 | 72 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3931 | 0.5000 | 0.0000 |
| Single | 1 | 0 | 8 | 0.7109 | 0.7120 | 0.0028 | 0.8206 | 15.4702 | 1.0000 | 0.0000 |
| Single | 1 | 8 | 16 | 0.3021 | 0.2987 | 0.0426 | 0.4690 | 22.2123 | 0.9950 | 0.0000 |
| Single | 1 | 16 | 24 | 0.1187 | 0.1180 | 0.1764 | 0.2350 | 28.4963 | 0.9123 | 0.0000 |
| Single | 1 | 32 | 40 | 0.0192 | 0.0186 | 0.5021 | 0.0576 | 34.7893 | 0.6484 | 0.0000 |
| Single | 1 | 64 | 72 | 0.0045 | 0.0044 | 0.6611 | 0.0129 | 35.9847 | 0.5215 | 0.0000 |
| Single | 2 | 0 | 8 | 0.7162 | 0.7157 | 0.0019 | 0.8082 | 15.3363 | 1.0000 | 0.0000 |
| Single | 2 | 8 | 16 | 0.2931 | 0.2935 | 0.0424 | 0.4435 | 22.1729 | 0.9930 | 0.0000 |
| Single | 2 | 16 | 24 | 0.1118 | 0.1121 | 0.1833 | 0.2300 | 28.5730 | 0.9165 | 0.0000 |
| Single | 2 | 32 | 40 | 0.0199 | 0.0200 | 0.4906 | 0.0542 | 34.7615 | 0.6401 | 0.0000 |
| Single | 2 | 64 | 72 | 0.0063 | 0.0059 | 0.6384 | 0.0133 | 36.0509 | 0.5173 | 0.0000 |

### Paired histories at 120k

| Model | Seed | Gap | State | food | centre | lost | poison | rmse | own | tie | Distinct from partner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Carry | 1 | 32 | original | 0.0000 | 0.0000 | 0.9966 | 0.0000 | 28.5859 | 0.5625 | 0.0000 | 1.0000 |
| Carry | 1 | 32 | swap | 0.0000 | 0.0000 | 0.9976 | 0.0000 | 28.8387 | 0.4375 | 0.0000 | — |
| Carry | 1 | 32 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.6126 | 0.5000 | 0.0000 | — |
| Carry | 1 | 64 | original | 0.0000 | 0.0000 | 0.9995 | 0.0000 | 28.6533 | 0.5176 | 0.0000 | 1.0000 |
| Carry | 1 | 64 | swap | 0.0000 | 0.0000 | 0.9995 | 0.0000 | 28.6658 | 0.4824 | 0.0000 | — |
| Carry | 1 | 64 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.5869 | 0.5000 | 0.0000 | — |
| Carry | 2 | 32 | original | 0.0000 | 0.0000 | 0.9985 | 0.0005 | 28.2472 | 0.6113 | 0.0000 | 1.0000 |
| Carry | 2 | 32 | swap | 0.0000 | 0.0000 | 1.0000 | 0.0010 | 28.7663 | 0.3887 | 0.0000 | — |
| Carry | 2 | 32 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.8817 | 0.5000 | 0.0000 | — |
| Carry | 2 | 64 | original | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.5223 | 0.4961 | 0.0000 | 1.0000 |
| Carry | 2 | 64 | swap | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.5430 | 0.5039 | 0.0000 | — |
| Carry | 2 | 64 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.8880 | 0.5000 | 0.0000 | — |
| Recent | 1 | 32 | original | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3762 | 0.5000 | 0.0000 | 0.0000 |
| Recent | 1 | 32 | swap | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3762 | 0.5000 | 0.0000 | — |
| Recent | 1 | 32 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.8257 | 0.5000 | 0.0000 | — |
| Recent | 1 | 64 | original | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3795 | 0.5000 | 0.0000 | 0.0000 |
| Recent | 1 | 64 | swap | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3795 | 0.5000 | 0.0000 | — |
| Recent | 1 | 64 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.8347 | 0.5000 | 0.0000 | — |
| Recent | 2 | 32 | original | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3782 | 0.5000 | 0.0000 | 0.0000 |
| Recent | 2 | 32 | swap | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3782 | 0.5000 | 0.0000 | — |
| Recent | 2 | 32 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.4433 | 0.5000 | 0.0000 | — |
| Recent | 2 | 64 | original | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3843 | 0.5000 | 0.0000 | 0.0000 |
| Recent | 2 | 64 | swap | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.3843 | 0.5000 | 0.0000 | — |
| Recent | 2 | 64 | reset | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 28.4448 | 0.5000 | 0.0000 | — |

Own is the share closer to the original future than to the paired future, with half credit for ties. Swapping exchanged all paired clips and resetting made each pair identical.

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 70k–120k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 71.4 | 29.8 | 4.5 | 0.6 | 0.4 |
| Carry | 70.1 | 27.6 | 4.0 | 0.7 | 0.5 |
| Recent | 69.4 | 27.4 | 3.9 | 0.6 | 0.5 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 120k endpoint (%)

| Forecast | Seed | 70k–120k +8 | 70k–120k +16 | 120k +8 | 120k +16 |
|---|---|---|---|---|---|
| Single | 1 | 71.1 | 30.2 | 74.6 | 35.1 |
| Single | 2 | 71.6 | 29.3 | 73.1 | 31.2 |
| Carry | 1 | 69.4 | 27.1 | 72.5 | 30.5 |
| Carry | 2 | 70.8 | 28.2 | 73.5 | 31.6 |
| Recent | 1 | 70.3 | 28.3 | 73.1 | 31.7 |
| Recent | 2 | 68.5 | 26.5 | 72.1 | 30.1 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Carry minus Recent | +8 | -0.9 | +2.3 | unresolved | 6/6 | unresolved |
| Carry minus Recent | +16 | -1.2 | +1.7 | unresolved | 6/6 | unresolved |
| Carry minus Single | +8 | -1.7 | -0.9 | unresolved | 6/6 | unresolved |
| Carry minus Single | +16 | -3.2 | -1.1 | unresolved | 6/6 | unresolved |
| Recent minus Single | +8 | -0.8 | -3.1 | unresolved | 6/6 | unresolved |
| Recent minus Single | +16 | -1.9 | -2.8 | unresolved | 6/6 | unresolved |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|---|
| Single | 1 | +8 | 68.0 | 69.6 | 70.4 | 72.1 | 71.9 | 74.6 |
| Single | 1 | +16 | 26.6 | 28.0 | 29.5 | 30.0 | 32.1 | 35.1 |
| Single | 2 | +8 | 69.4 | 70.2 | 71.1 | 74.0 | 71.9 | 73.1 |
| Single | 2 | +16 | 26.1 | 28.0 | 28.6 | 31.0 | 31.0 | 31.2 |
| Carry | 1 | +8 | 69.3 | 68.3 | 68.0 | 69.3 | 68.9 | 72.5 |
| Carry | 1 | +16 | 26.3 | 25.5 | 24.3 | 28.3 | 27.5 | 30.5 |
| Carry | 2 | +8 | 66.4 | 69.0 | 71.2 | 72.5 | 72.0 | 73.5 |
| Carry | 2 | +16 | 21.5 | 26.7 | 28.4 | 30.7 | 30.5 | 31.6 |
| Recent | 1 | +8 | 69.7 | 67.1 | 68.9 | 71.7 | 71.0 | 73.1 |
| Recent | 1 | +16 | 27.1 | 25.4 | 26.0 | 29.1 | 30.6 | 31.7 |
| Recent | 2 | +8 | 65.7 | 67.3 | 67.8 | 70.8 | 67.2 | 72.1 |
| Recent | 2 | +16 | 22.2 | 25.2 | 26.9 | 28.5 | 26.1 | 30.1 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 15.40 | 22.19 | 32.73 | 35.99 | 36.15 |
| Carry | 15.40 | 22.36 | 32.99 | 36.35 | 36.67 |
| Recent | 15.43 | 22.24 | 32.69 | 35.97 | 36.19 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Single | +8 | 71.4 | 71.4 | 0.2 | 81.4 | 71.3 | 71.5 | 89.9 | 51.0 | 1.1 |
| Single | +16 | 29.8 | 29.6 | 4.3 | 45.6 | 30.0 | 29.5 | 57.1 | 20.0 | 0.8 |
| Carry | +8 | 70.1 | 70.2 | 0.2 | 80.4 | 69.6 | 70.7 | 87.8 | 50.7 | 1.0 |
| Carry | +16 | 27.6 | 27.6 | 4.0 | 43.7 | 27.5 | 27.8 | 51.1 | 19.2 | 0.8 |
| Recent | +8 | 69.4 | 69.3 | 0.2 | 81.4 | 69.0 | 69.9 | 88.0 | 48.9 | 1.0 |
| Recent | +16 | 27.4 | 27.3 | 4.0 | 45.4 | 27.4 | 27.4 | 51.7 | 18.7 | 0.8 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Single | +8 | 1.01 | -0.28 | 0.80 |
| Single | +16 | 1.00 | -0.59 | 1.94 |
| Carry | +8 | 1.00 | -0.36 | 0.86 |
| Carry | +16 | 1.00 | -0.73 | 2.09 |
| Recent | +8 | 1.00 | -0.33 | 0.87 |
| Recent | +16 | 0.99 | -0.67 | 2.10 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 10k | 20k | 30k | 40k | 50k | 60k | 120k |
|---|---|---|---|---|---|---|---|---|
| Single | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Single | 2 | 2 | 256 | 256 | 256 | 256 | 256 | 256 |
| Carry | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Carry | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Recent | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Recent | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Carry | 1 | 4,176,004 | 70.7 | 28.3 | 879 |
| Carry | 2 | 4,176,004 | 59.3 | 33.7 | 883 |
| Recent | 1 | 4,176,004 | 70.9 | 28.2 | 876 |
| Recent | 2 | 4,176,004 | 59.3 | 33.7 | 882 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

The code review and tests covered gradients from earlier clips, isolation of hidden inputs, equality with the live stream, and preserving its state during a forecast. An independent recount verified 288 ordinary records and 144 gap records. The 12 ordinary decisions held in all 72 paired omissions. The 20 gap decisions held in all 120 omissions. The main and centre readers agreed. Stable in the ordinary tables counts the main reader.

For each seed the gap figures show the same two histories from the 120k probe. The generator compared the eight-frame hashes for each recurrent forecast, swap and reset with the archived readings. For Single it checked the image errors against both possible futures.

## Next

Use predicted feedback as a comparison for any future memory design. The new memory can influence the picture yet fail to preserve a moving object. A useful follow-up would test a memory that continues to predict motion while observations are missing. The results here compare different training inputs and architectures, so they do not isolate the cause of the loss.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00168/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j4 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. Use vm-00165’s Single links and CPU readings as the reference.
3. Run `make tables` and `make check` to summarize and recount the measurements. Run `make -j2 probe` and `make probe-check` for the gap tests. Run `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` to print the common tables.
4. Run `make media` to reproduce the figures and video.
5. After the 120k probe, produce the two gap figures with `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ../dev/venv/bin/python -B ../dev/memory_media.py --out "$OUT" --gaps 32 64`. Use the same absolute paths as above and add `--single` if the vm-00165 archive is elsewhere.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
