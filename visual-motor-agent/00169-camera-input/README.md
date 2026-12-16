# vm-00169 — A second input for scripted camera motion

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00183](../tasks/00183-camera-input.md) · [Makefile](Makefile) · [Model](../dev/camera_wm.py)

**The transformer uses a second input to steer the predicted video.** With the camera plan, the model located **38.9%** of food discs within two pixels eight ticks ahead. The image-only control reached **8.4%**. Withholding commands from the trained model at test time brought it down to **10.5%**. These are means over the six saves from 70k to 120k and four open exams.

The two training seeds gained 43.3 and 17.7 percentage points over the image-only control. Both +8 comparisons passed the [planned rule](../tasks/00183-camera-input.md) on both position readers and held up when leaving out any one checkpoint. At +16 the three means were 8.2% with commands, 0.8% for the image-only control and 0.5% with commands withheld. Neither comparison at +16 met the rule with all six saves. Leaving out 70k, 80k or 90k individually gave a lead over Hidden on both readers. Only removing 70k did so against Silent.

**The same image history can lead to different predictions.** When the script could turn the camera either left or right, the forecast with commands was closer to the correct image 99.1% and 90.8% of the time at +1 and 99.9% and 99.4% at +8, by training seed. Both blind controls scored exactly 50%. Choosing the right side is easier than predicting each object. The commanded model located 38.1% of food discs at +8 on those paired paths.

**The apparent recovery at +100 is misleading.** One training seed produced nearly white images. The template reader credited those images with many hits even when we swapped the scene. See the [additional check](#why-the-long-range-score-rises).

![Prediction accuracy at each horizon by model and seed](images/scores.png)

## Two input channels

A script controls the camera. Each command translates the entire 64 × 64 image, wrapping around the edges. It takes the model no closer to choosing actions. One quarter of the draws are rest commands. The rest move by one pixel per axis diagonally, or by one or two pixels horizontally or vertically. Draws last 4–16 ticks and adjacent draws can repeat.

The image encoder compresses each four-frame clip to 16 tokens of 64 values. A second encoder reads the clip’s four ordered movement vectors and a bit indicating whether the channel is present. It adds a shared feature to all spatial positions of the corresponding clip, including planned movements at future positions. The transformer still predicts eight frames jointly from 24 observed frames. Once it generates a block, it appends the predicted grids to history.

The forecasts have advance access to **commands for the entire block**. For example, +1 has commands through +8, and +100 through +104. Future pixels are always targets. No view falls outside the world and a translation loses no pixels.

- **Given** trains with movement available, omitting the channel on one eighth of training windows in expectation.
- **Hidden** is the same trained model evaluated with its movement input withheld.
- **Silent** trains on the same moving images and identical replay draws with the movement channel always absent.

For the position score we undo the exact integer camera translation and use the usual project reader. Pixel errors are checked in both coordinate systems. The paired challenge shows the exact same moving history twice, then asks for eight moves to the left or eight to the right. For each forecast we compare the errors against the two possible true images. A tie earns half credit. The test asks for 90% on both seeds at each horizon. The controls must score exactly 50%.

![Two camera paths after an identical visual history](images/branches.png)

## Why the long-range score rises

Seed 2 averaged 35.6% on food at +100 with commands and 38.9% without them. The corresponding pixel errors were 209 and 214 grey levels. This prompted a **post hoc check** using the terminal 120k weights only. We repeated those forecasts on all four exams and checked both position scores against the archived records. After reversing the camera motion we also exchanged images between copies eight apart at the same tick. This tests whether the score depends on which scene the model saw.

With commands, seed 2 at +8 scored **36.47%** in its own scene and **0.39%** in another. At +100 the same comparison gave **46.83%** and **46.24%**. At that offset 88.74% of the predicted pixels were exactly white (255). None of the corresponding true pixels were white. Withholding commands made the saturation more severe.

The [reader](../dev/wm_measures.py) searches near the true location, comparing the true shape with the background that would be visible without that object. A broad bright region can favor a disc at many positions. The closest shift wins a tie. Averaging nearly tied shifts in the centre reader still gives credit on mismatched scenes. These long-horizon scores do not demonstrate tracking. The check cannot say what caused the saturation or which individual detections were genuine.

All six measurements below are percentages at 120k. “Other” uses the other copy’s forecast. White means the pixel equals 255 after conversion to bytes.

| Model | Seed | Tick | Food | Centre | Other food | Other centre | White forecast pixels | White true pixels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Given | 1 | +8 | 56.40 | 55.96 | 0.54 | 0.34 | 0.00 | 0.00 |
| Given | 1 | +16 | 15.72 | 15.97 | 0.73 | 0.63 | 0.00 | 0.00 |
| Given | 1 | +32 | 2.39 | 2.49 | 0.24 | 0.24 | 0.00 | 0.00 |
| Given | 1 | +64 | 0.49 | 0.39 | 0.63 | 0.59 | 0.00 | 0.00 |
| Given | 1 | +100 | 0.39 | 0.39 | 0.44 | 0.34 | 0.00 | 0.00 |
| Given | 2 | +8 | 36.47 | 36.57 | 0.39 | 0.34 | 0.00 | 0.00 |
| Given | 2 | +16 | 6.98 | 6.84 | 0.59 | 0.49 | 0.00 | 0.00 |
| Given | 2 | +32 | 1.46 | 1.03 | 1.17 | 0.49 | 0.02 | 0.00 |
| Given | 2 | +64 | 34.42 | 10.30 | 34.81 | 10.94 | 57.49 | 0.00 |
| Given | 2 | +100 | 46.83 | 20.02 | 46.24 | 21.04 | 88.74 | 0.00 |
| Hidden | 1 | +8 | 14.21 | 13.18 | 0.39 | 0.39 | 0.00 | 0.00 |
| Hidden | 1 | +16 | 1.12 | 1.12 | 0.29 | 0.20 | 0.00 | 0.00 |
| Hidden | 1 | +32 | 0.05 | 0.05 | 0.10 | 0.10 | 0.00 | 0.00 |
| Hidden | 1 | +64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hidden | 1 | +100 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hidden | 2 | +8 | 8.98 | 9.13 | 0.49 | 0.59 | 0.00 | 0.00 |
| Hidden | 2 | +16 | 0.24 | 0.15 | 0.15 | 0.15 | 0.00 | 0.00 |
| Hidden | 2 | +32 | 15.58 | 6.84 | 14.50 | 5.96 | 0.77 | 0.00 |
| Hidden | 2 | +64 | 36.77 | 12.35 | 37.40 | 12.89 | 81.52 | 0.00 |
| Hidden | 2 | +100 | 53.61 | 23.05 | 53.08 | 22.27 | 91.14 | 0.00 |

## Measurements

Scores are fractions. Pixel errors are RMSE in grey levels.

### Paired comparisons at 70k–120k

| Comparison | Seed 1 | Seed 2 | Rule | Omissions agreeing |
|---|---|---|---|---|
| Given minus Silent food +8 | 0.4333 | 0.1774 | ahead | 6 |
| Given minus Silent food +16 | 0.1229 | 0.0256 | unresolved | 5 |
| Given minus Silent centre +8 | 0.4295 | 0.1797 | ahead | 6 |
| Given minus Silent centre +16 | 0.1215 | 0.0245 | unresolved | 5 |
| Given minus Hidden food +8 | 0.3840 | 0.1842 | ahead | 6 |
| Given minus Hidden food +16 | 0.1238 | 0.0306 | unresolved | 3 |
| Given minus Hidden centre +8 | 0.3846 | 0.1840 | ahead | 6 |
| Given minus Hidden centre +16 | 0.1213 | 0.0295 | unresolved | 3 |

### Ordinary camera path over six saves

| Model | Seed | Tick | food | centre | lost | poison | rmse |
|---|---|---|---|---|---|---|---|
| Given | 1 | 1 | 0.9884 | 0.9899 | 0.0000 | 0.8593 | 12.6660 |
| Given | 1 | 8 | 0.5079 | 0.5038 | 0.0086 | 0.2232 | 18.9458 |
| Given | 1 | 16 | 0.1328 | 0.1298 | 0.1025 | 0.0347 | 25.9947 |
| Given | 1 | 32 | 0.0162 | 0.0160 | 0.4976 | 0.0062 | 33.2886 |
| Given | 1 | 64 | 0.0050 | 0.0044 | 0.6818 | 0.0069 | 34.2139 |
| Given | 1 | 100 | 0.0042 | 0.0042 | 0.6941 | 0.0062 | 34.6189 |
| Given | 2 | 1 | 0.9674 | 0.9679 | 0.0000 | 0.2801 | 15.2520 |
| Given | 2 | 8 | 0.2705 | 0.2681 | 0.0854 | 0.0298 | 21.8151 |
| Given | 2 | 16 | 0.0315 | 0.0302 | 0.5845 | 0.0010 | 27.5298 |
| Given | 2 | 32 | 0.0081 | 0.0068 | 0.4242 | 0.0134 | 49.7062 |
| Given | 2 | 64 | 0.2658 | 0.0797 | 0.0007 | 0.3999 | 181.2699 |
| Given | 2 | 100 | 0.3560 | 0.1147 | 0.0000 | 0.5473 | 209.1936 |
| Hidden | 1 | 1 | 0.9658 | 0.9653 | 0.0000 | 0.8393 | 13.0687 |
| Hidden | 1 | 8 | 0.1239 | 0.1192 | 0.0955 | 0.0262 | 24.4655 |
| Hidden | 1 | 16 | 0.0090 | 0.0085 | 0.7297 | 0.0022 | 29.0127 |
| Hidden | 1 | 32 | 0.0004 | 0.0004 | 0.9892 | 0.0005 | 29.3611 |
| Hidden | 1 | 64 | 0.0000 | 0.0000 | 0.9992 | 0.0001 | 29.1977 |
| Hidden | 1 | 100 | 0.0000 | 0.0000 | 0.9996 | 0.0002 | 29.5287 |
| Hidden | 2 | 1 | 0.9467 | 0.9485 | 0.0000 | 0.2647 | 15.3357 |
| Hidden | 2 | 8 | 0.0863 | 0.0841 | 0.2425 | 0.0033 | 25.1667 |
| Hidden | 2 | 16 | 0.0009 | 0.0007 | 0.9641 | 0.0002 | 28.6709 |
| Hidden | 2 | 32 | 0.0329 | 0.0173 | 0.1794 | 0.0679 | 72.7750 |
| Hidden | 2 | 64 | 0.3230 | 0.0973 | 0.0000 | 0.4827 | 199.5366 |
| Hidden | 2 | 100 | 0.3891 | 0.1268 | 0.0000 | 0.5789 | 213.6783 |
| Silent | 1 | 1 | 0.9568 | 0.9583 | 0.0000 | 0.7508 | 13.4950 |
| Silent | 1 | 8 | 0.0746 | 0.0743 | 0.1117 | 0.0160 | 25.7523 |
| Silent | 1 | 16 | 0.0099 | 0.0083 | 0.6379 | 0.0028 | 30.2758 |
| Silent | 1 | 32 | 0.0020 | 0.0020 | 0.8944 | 0.0032 | 30.3093 |
| Silent | 1 | 64 | 0.0013 | 0.0013 | 0.9259 | 0.0017 | 30.0448 |
| Silent | 1 | 100 | 0.0011 | 0.0014 | 0.9022 | 0.0021 | 30.4563 |
| Silent | 2 | 1 | 0.9599 | 0.9596 | 0.0000 | 0.5110 | 14.1511 |
| Silent | 2 | 8 | 0.0931 | 0.0884 | 0.1416 | 0.0053 | 24.8803 |
| Silent | 2 | 16 | 0.0059 | 0.0057 | 0.8084 | 0.0020 | 29.0543 |
| Silent | 2 | 32 | 0.0002 | 0.0002 | 0.9896 | 0.0002 | 29.0578 |
| Silent | 2 | 64 | 0.0000 | 0.0001 | 0.9947 | 0.0003 | 28.9192 |
| Silent | 2 | 100 | 0.0004 | 0.0002 | 0.9880 | 0.0002 | 29.2873 |

### Left and right over six saves

| Model | Seed | Tick | food | centre | lost | poison | rmse | own | tie |
|---|---|---|---|---|---|---|---|---|---|
| Given | 1 | 1 | 0.9896 | 0.9906 | 0.0000 | 0.1084 | 15.2837 | 0.9909 | 0.0000 |
| Given | 1 | 8 | 0.5082 | 0.5076 | 0.0081 | 0.3007 | 18.5198 | 0.9994 | 0.0000 |
| Given | 2 | 1 | 0.9530 | 0.9558 | 0.0000 | 0.0844 | 15.9098 | 0.9082 | 0.0000 |
| Given | 2 | 8 | 0.2547 | 0.2514 | 0.0848 | 0.0317 | 21.7553 | 0.9944 | 0.0000 |
| Hidden | 1 | 1 | 0.6970 | 0.6978 | 0.0000 | 0.0699 | 17.7483 | 0.5000 | 0.0000 |
| Hidden | 1 | 8 | 0.0232 | 0.0214 | 0.1960 | 0.0024 | 28.1267 | 0.5000 | 0.0000 |
| Hidden | 2 | 1 | 0.6837 | 0.6812 | 0.0000 | 0.0559 | 17.3727 | 0.5000 | 0.0000 |
| Hidden | 2 | 8 | 0.0182 | 0.0171 | 0.3301 | 0.0008 | 27.9094 | 0.5000 | 0.0000 |
| Silent | 1 | 1 | 0.7056 | 0.7040 | 0.0000 | 0.0989 | 17.6491 | 0.5000 | 0.0000 |
| Silent | 1 | 8 | 0.0214 | 0.0208 | 0.1770 | 0.0021 | 28.5825 | 0.5000 | 0.0000 |
| Silent | 2 | 1 | 0.7002 | 0.7026 | 0.0000 | 0.0946 | 17.2295 | 0.5000 | 0.0000 |
| Silent | 2 | 8 | 0.0201 | 0.0189 | 0.2281 | 0.0017 | 28.0953 | 0.5000 | 0.0000 |

Own gives half credit to ties when comparing pixel errors against the two possible futures.

### Given compared with the 90% target

| Tick | Seed 1 | Seed 2 | Both reach target |
|---|---|---|---|
| 1 | 0.9909 | 0.9082 | yes |
| 8 | 0.9994 | 0.9944 | yes |

## Verification

The model and scoring code received an independent reading. We checked the camera scripts, input statistics, initial weights and replay order for the four training runs. The project reader reproduced the scores from all 144 archived exam records, eight paired decisions and 48 omissions. The controls gave identical predictions for both future plans with commands withheld. The extra image check above uses only 120k models. We did not train the models again.

We use 256 starts from each of recordings 1001 and 3001–3003, with two food discs per start. Missing detections count as misses. Each exam, seed and save contributes equally. A lead needs at least three percentage points on both seeds in the same three or more exams, before rounding. These two seeds give an exploratory result. The final exam stays closed.

## Next

Repeat the camera test on Breakout with the same controls. There the moving walls alone can reveal the camera direction, so the separate ball score matters. For longer forecasts, check whether the latent predictions and decoded brightness stay in range before interpreting position scores.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00169/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j2 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. Use the vm-00154 archive for disc exam fingerprints.
3. Run `make tables` and `make check` to summarize and recount the measurements.
4. Run `make media` to reproduce the figures and video.
5. From the experiment directory run `OMP_NUM_THREADS=8 ../dev/venv/bin/python -B ../dev/camera_diagnostic.py "$OUT"` to repeat the post hoc 120k image check.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/camera_forecast.mp4`. Only the small report figures are in Git.
