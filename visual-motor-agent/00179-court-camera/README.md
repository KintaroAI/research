# vm-00179 — Breakout — Camera commands

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00193](../tasks/00193-court-camera.md) · [Makefile](Makefile) · [Model](../dev/camera_wm.py)

**The second input steered the court image. The ball was usually missing.** On the same history with opposite movement plans, the forecast was closer to its own true future in every paired comparison at +1 and +8. Both training seeds reached 100%. Both blind controls reached 50%. The walls move with the camera and could identify the correct view by themselves. At +8 on these paired paths, the model with commands located just 2.6% of eligible balls.

**On the ordinary moving camera path**, the model with commands placed **92.2% of paddles** within two pixels at +8. The image-only control reached 5.8%, and withholding the commands from the trained model gave 4.7%. The corresponding **ball** scores were 2.63%, 0.01% and 0.03%, averaged over four exams, two seeds and six checkpoints from 70k to 120k. The reader could not detect 94.3% of eligible balls in the commanded forecasts.

The +8 gain over the image-only control was 3.66 points on seed 1 and 1.58 points on seed 2. The ball comparison was unresolved with either control at both planned horizons. At +16, the commanded model reached only 0.77%. At 120k alone the commanded ball scores reached 5.73% at +8 and 1.93% at +16.

The [Discs camera experiment](../00169-camera-input/README.md) also showed that commands steer the predicted image. There the +8 position gain on food discs passed the two-seed test. The [summary of all 19 experiments](../notes/forecast-worlds.md) compares the changes across the two worlds.

![Ball and paddle accuracy with and without scripted motion](images/scores.png)

## On the court

The [disc comparison](../00169-camera-input/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids and planned movements, with no new images.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

## Two input channels

A script controls the camera. Each command translates the entire 64 × 64 image, wrapping around the edges. One quarter of the draws are rest commands. The rest move by one pixel per axis diagonally, or by one or two pixels horizontally or vertically. Draws last 4–16 ticks and adjacent draws can repeat.

The image encoder compresses each four-frame clip to 16 tokens of 64 values. A second encoder reads the clip’s four ordered movement vectors and a bit indicating whether the channel is present. It adds a shared feature to all spatial positions of the corresponding clip, including planned movements at future positions. The transformer still predicts eight frames jointly from 24 observed frames. Once it generates a block, it appends the predicted grids to history.

The forecasts have advance access to **commands for the entire block**. For example, +1 has commands through +8, and +100 through +104. Future pixels are always targets. No view falls outside the world and a translation loses no pixels.

- **Given** trains with movement available, omitting the channel on one eighth of training windows in expectation.
- **Hidden** is the same trained model evaluated with its movement input withheld.
- **Silent** trains on the same moving images and identical replay draws with the movement channel always absent.

For the position score we undo the exact integer camera translation and use the usual project reader. Pixel errors are checked in both coordinate systems. The paired challenge shows the exact same moving history twice, then asks for eight moves to the left or eight to the right. For each forecast we compare the errors against the two possible true images. A tie earns half credit. Movement of the walls alone could identify a branch. The test asks for 90% on both seeds at each horizon. The controls must score exactly 50%.

![One history followed by leftward and rightward camera commands](images/branches.png)

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Given minus Silent | +8 | +30.53 | ahead (6/6) | +2.62 | unresolved (6/6) |
| Given minus Silent | +16 | +7.43 | unresolved (5/6) | +0.77 | unresolved (6/6) |
| Given minus Hidden | +8 | +28.41 | ahead (6/6) | +2.60 | unresolved (6/6) |
| Given minus Hidden | +16 | +7.72 | unresolved (3/6) | +0.77 | unresolved (6/6) |

## Court measurements

### Ball within two pixels, 70k–120k (%)

| Forecast | +1 | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Given | 28.8 | 2.6 | 0.8 | 0.2 | 0.1 | 0.1 |
| Hidden | 13.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Silent | 5.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paddle within two pixels, 70k–120k (%)

| Forecast | +1 | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Given | 98.2 | 92.2 | 64.0 | 24.9 | 7.3 | 4.7 |
| Hidden | 92.3 | 4.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| Silent | 90.3 | 5.8 | 0.0 | 0.0 | 0.0 | 0.0 |

### Eligible balls out of 256 starts per exam

| Exam | +1 | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| 1001 | 251 | 251 | 252 | 252 | 250 | 249 |
| 3001 | 253 | 256 | 253 | 248 | 248 | 250 |
| 3002 | 251 | 249 | 253 | 254 | 250 | 253 |
| 3003 | 247 | 249 | 252 | 251 | 249 | 247 |

Positions use the original court after reversing camera motion. Inactive and partially clipped balls are excluded. Each exam has equal weight.

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Given minus Silent | +8 | +3.7 | +1.6 | unresolved | 6/6 |
| Given minus Silent | +16 | +1.1 | +0.5 | unresolved | 6/6 |
| Given minus Hidden | +8 | +3.6 | +1.6 | unresolved | 6/6 |
| Given minus Hidden | +16 | +1.1 | +0.5 | unresolved | 6/6 |

### Ball accuracy by seed and checkpoint (%)

| Forecast | Seed | Tick | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|---|
| Given | 1 | +8 | 0.7 | 2.9 | 3.4 | 2.9 | 3.7 | 8.6 |
| Given | 1 | +16 | 0.2 | 0.7 | 1.2 | 1.0 | 0.6 | 2.7 |
| Given | 2 | +8 | 0.1 | 0.3 | 1.4 | 2.8 | 2.0 | 2.9 |
| Given | 2 | +16 | 0.1 | 0.1 | 0.4 | 0.6 | 0.5 | 1.2 |
| Hidden | 1 | +8 | 0.0 | 0.1 | 0.1 | 0.0 | 0.1 | 0.0 |
| Hidden | 1 | +16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Hidden | 2 | +8 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Hidden | 2 | +16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Silent | 1 | +8 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Silent | 1 | +16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Silent | 2 | +8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Silent | 2 | +16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Ordinary camera path, positions in percent and RMSE in grey levels

| Model | Seed | Tick | Ball | Paddle | Ball missing | Paddle missing | RMSE |
|---|---|---|---|---|---|---|---|
| Given | 1 | +1 | 40.3 | 99.0 | 56.7 | 0.5 | 8.80 |
| Given | 1 | +8 | 3.7 | 93.4 | 92.7 | 2.2 | 10.29 |
| Given | 1 | +16 | 1.1 | 65.3 | 91.0 | 6.9 | 12.94 |
| Given | 1 | +32 | 0.2 | 25.1 | 93.8 | 31.3 | 17.66 |
| Given | 1 | +64 | 0.0 | 7.6 | 96.9 | 74.6 | 21.55 |
| Given | 1 | +100 | 0.1 | 4.4 | 96.5 | 84.7 | 23.59 |
| Given | 2 | +1 | 17.2 | 97.5 | 80.0 | 1.5 | 9.48 |
| Given | 2 | +8 | 1.6 | 90.9 | 96.0 | 2.2 | 10.39 |
| Given | 2 | +16 | 0.5 | 62.6 | 94.2 | 6.7 | 13.03 |
| Given | 2 | +32 | 0.1 | 24.8 | 94.2 | 31.0 | 17.74 |
| Given | 2 | +64 | 0.1 | 7.0 | 96.7 | 71.6 | 21.69 |
| Given | 2 | +100 | 0.1 | 5.0 | 96.3 | 82.8 | 23.64 |
| Hidden | 1 | +1 | 21.2 | 93.2 | 76.0 | 5.7 | 10.77 |
| Hidden | 1 | +8 | 0.0 | 7.2 | 99.5 | 90.2 | 22.54 |
| Hidden | 1 | +16 | 0.0 | 0.0 | 100.0 | 100.0 | 25.07 |
| Hidden | 1 | +32 | 0.0 | 0.0 | 100.0 | 100.0 | 25.57 |
| Hidden | 1 | +64 | 0.0 | 0.0 | 100.0 | 100.0 | 25.44 |
| Hidden | 1 | +100 | 0.0 | 0.0 | 99.6 | 100.0 | 25.68 |
| Hidden | 2 | +1 | 6.2 | 91.5 | 92.3 | 7.5 | 11.14 |
| Hidden | 2 | +8 | 0.0 | 2.2 | 99.8 | 96.8 | 22.55 |
| Hidden | 2 | +16 | 0.0 | 0.0 | 100.0 | 100.0 | 25.04 |
| Hidden | 2 | +32 | 0.0 | 0.0 | 100.0 | 100.0 | 25.48 |
| Hidden | 2 | +64 | 0.0 | 0.0 | 100.0 | 100.0 | 25.55 |
| Hidden | 2 | +100 | 0.0 | 0.0 | 100.0 | 100.0 | 25.78 |
| Silent | 1 | +1 | 4.8 | 89.9 | 93.2 | 8.0 | 11.36 |
| Silent | 1 | +8 | 0.0 | 7.2 | 98.7 | 86.9 | 22.84 |
| Silent | 1 | +16 | 0.0 | 0.0 | 100.0 | 99.9 | 25.50 |
| Silent | 1 | +32 | 0.0 | 0.0 | 100.0 | 100.0 | 25.41 |
| Silent | 1 | +64 | 0.0 | 0.0 | 100.0 | 100.0 | 25.39 |
| Silent | 1 | +100 | 0.0 | 0.0 | 100.0 | 100.0 | 25.57 |
| Silent | 2 | +1 | 6.8 | 90.8 | 91.3 | 7.1 | 11.18 |
| Silent | 2 | +8 | 0.0 | 4.3 | 99.7 | 92.2 | 22.33 |
| Silent | 2 | +16 | 0.0 | 0.0 | 100.0 | 100.0 | 24.98 |
| Silent | 2 | +32 | 0.0 | 0.0 | 100.0 | 100.0 | 25.83 |
| Silent | 2 | +64 | 0.0 | 0.0 | 100.0 | 100.0 | 26.58 |
| Silent | 2 | +100 | 0.0 | 0.0 | 99.7 | 100.0 | 27.43 |

### Left and right, positions in percent and RMSE in grey levels

| Model | Seed | Tick | Ball | Paddle | Ball missing | Paddle missing | Own | Tie | RMSE |
|---|---|---|---|---|---|---|---|---|---|
| Given | 1 | +1 | 41.2 | 99.4 | 56.2 | 0.2 | 100.0 | 0.0 | 8.19 |
| Given | 1 | +8 | 3.8 | 93.6 | 91.9 | 1.1 | 100.0 | 0.0 | 9.85 |
| Given | 2 | +1 | 19.1 | 99.1 | 78.8 | 0.1 | 100.0 | 0.0 | 8.52 |
| Given | 2 | +8 | 1.4 | 92.5 | 96.0 | 1.0 | 100.0 | 0.0 | 9.73 |
| Hidden | 1 | +1 | 17.5 | 52.1 | 69.8 | 41.8 | 50.0 | 0.0 | 19.65 |
| Hidden | 1 | +8 | 0.0 | 1.4 | 99.3 | 90.9 | 50.0 | 0.0 | 25.58 |
| Hidden | 2 | +1 | 4.8 | 50.3 | 86.1 | 44.4 | 50.0 | 0.0 | 19.50 |
| Hidden | 2 | +8 | 0.0 | 0.4 | 99.8 | 96.1 | 50.0 | 0.0 | 25.16 |
| Silent | 1 | +1 | 3.7 | 51.7 | 87.6 | 40.5 | 50.0 | 0.0 | 19.43 |
| Silent | 1 | +8 | 0.1 | 1.7 | 98.3 | 89.2 | 50.0 | 0.0 | 25.66 |
| Silent | 2 | +1 | 5.1 | 48.0 | 85.1 | 44.7 | 50.0 | 0.0 | 19.58 |
| Silent | 2 | +8 | 0.0 | 0.8 | 99.3 | 94.0 | 50.0 | 0.0 | 25.17 |

Own gives half credit to ties when comparing pixel errors against the two possible futures. Camera motion also shifts the walls, so this score alone cannot establish ball accuracy.

### Given compared with the 90% target

| Tick | Seed 1 (%) | Seed 2 (%) | Both reach target |
|---|---|---|---|
| +1 | 100.0 | 100.0 | yes |
| +8 | 100.0 | 100.0 | yes |

## Verification

We checked initial weights, camera scripts, input streams, replay and the four training runs. The project reader verified 144 camera records and all four decisions with 24 checkpoint omissions. On the ordinary path at +8 there were 1,005 eligible balls per seed and save. Across all 12 readings the model with commands had 317 hits, the same model without commands had four, and the image-only control had one. The same starts recur at every save. The reported means give each exam equal weight.

Both blind controls gave identical forecasts for opposite plans with the same history. For the model with commands, all recorded image comparisons at +1 and +8 favored the correct plan without ties. These are comparisons of pixel errors with two possible futures. No model classifies its actions or chooses the next command.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Use the [matched results](../notes/forecast-worlds.md) to select a longer run of the masked and unmasked models. For the camera input, a useful follow-up would score a moving target separately from the background throughout the rollout. The current study does not explain why the small ball disappeared.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00179/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j2 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00169"` to print the matched comparisons. The run directories are absolute, as in the Makefile.
5. For the chart of all nine matched comparisons, keep the completed `decisions.json` files in their numbered experiment directories under a shared data root. Run `../dev/venv/bin/python -B ../dev/court_overview.py --data "$HOME/data/research/visual-motor-agent" --output "$OUT/images/worlds.png"`.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/camera_forecast.mp4`. Only the small report figures are in Git.
