# vm-00208 · Following motion across patch boundaries

**Complete · 2026-12-20.** Source `exp/vm-00208` · [Task 00223](../tasks/00223-motion.md) · [Router](../dev/motion_model.py) · [Training](../dev/composite_train.py) · [Forecasts](../dev/motion_eval.py) · [Makefile](Makefile)

**Holding the winning pair made routing more stable. Forecasts were about even with the simpler fixed router.** Across tile boundaries, the same two experts appeared at the square's center 27.82% of the time with Persist and 1.78% with Motion. After subtracting matches with other squares, the gain was 24.97 percentage points. This cleared the ten-point target. The rule is fixed, so the two seeds make identical choices on the same observed images.

**Neither change met the forecast target.** On unfamiliar combinations of appearance and motion, accuracy 16 frames ahead averaged 14.20% for Persist, 14.10% for Fixed, 12.86% for Motion and 12.54% for Dense. Persist trailed Fixed by 0.10 points in seed 1, led by 0.30 in seed 2 and took 22.96 ms versus 18.08 ms for a 32-frame forecast. The 0.10-point average difference is a near tie. Keep Dense as the main reference and Fixed as the sparse control.

## Following a square across a boundary

The same expert pair can repeat just because those experts are popular. We compared a square's current pair with its own previous pair and then with the other two squares' previous pairs. Of 1,338 eligible four-frame crossings, 1,180 also had both comparison squares visible and in distinct tiles at the earlier endpoint. These counts precede repetitions across recolorings and checkpoints. Tracking and the link breakdown use held-out assignments 3–5. Only the lookup in the last two columns uses all six assignments.

**Same pair** and **Other square** are match rates in percent on those 1,180 crossings. **Adjusted** is the difference in points. The next three columns use the same subtraction for centers staying in one tile, crossings in the last four observed frames and crossings over eight frames. The last two columns show how often a lookup from the pair predicts motion or shade on separate recordings, in percent. Chance is 33.33%.

| Router | Same pair | Other square | Adjusted | Stayed | Last crossing | 8 frames | Motion law | Shade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 1.16 | 2.28 | -1.12 | 2.59 | -2.56 | -0.87 | 36.60 | 33.08 |
| Motion | 1.78 | 1.57 | 0.21 | 7.30 | -0.03 | -0.11 | 33.78 | 33.33 |
| Persist | 27.82 | 2.64 | 25.18 | 78.16 | 56.01 | 14.40 | 33.81 | 33.74 |
| Learned 1 | 1.47 | 1.95 | -0.48 | 37.93 | -0.42 | 0.00 | 35.38 | 45.75 |
| Learned 2 | 1.96 | 5.44 | -3.48 | 27.64 | -3.10 | -2.36 | 34.13 | 37.14 |

With Persist, adjusted retention over the five successive four-frame transitions was **2.81, 60.56, 0.46, 6.62 and 56.01 points**. Looking only at the last transition would more than double the pooled estimate. A continuous link that starts on the first grid competes again on the fourth. New links can start at other times. The peaks are consistent with the timing of the hold, and they show how much the reading depends on where a crossing falls in the observation window.

The motion and shade lookup uses all six assignments, fully visible targets and distinct center tiles on the last grid. It fits the most frequent class per unordered pair on recording 1001 and scores on 3001–3003. The lowest tied class index wins. Unseen pairs map to class zero. Motion and Persist were close to chance on both questions. The pair alone gives little indication that the experts divide up the motion laws. Branch activations could still carry information.

![Forecasts by checkpoint, adjusted retention across observed grid transitions and forecasts after crossings](images/curves.png)

### Which part of the square carried the signal?

A crossing can happen in stages. The leading edge enters a neighboring tile, then the center follows. If the neighboring tile already had a different pair, keeping that pair there can still look like a switch at the center.

In an [exploratory check](../dev/motion_links.py) after training, we traced the link from the new center tile on the paired crossings. In **92.39%** of cases it pointed to another tile that already contained part of the same square at the earlier endpoint. The previous center tile supplied the pair directly in only **4.97%** of crossings. In 1.62% the link reached that center tile but the hold had expired. Another 0.68% linked outside the square, and 0.34% lacked a link. The rates matched across seeds. We separately checked the seed 2 result using the actual pixels of the square.

A link tells us where the router looked. The timer can still force a new choice. Two tiles can also have the same pair already, so matching IDs alone overstates direct transfers from the old center. A tile may contain parts of multiple objects. This diagnostic cannot identify which one caused a particular pixel change.

![One observed crossing with the selected pairs and later decoded predictions](images/crossing.png)

The 72-second video in `~/data/research/visual-motor-agent/exp_00208/videos/motion.mp4` shows nine seed 1 examples at 60k on recording 1001, held-out assignment 3. The [selector](../dev/motion_media.py) uses visible history alone, before looking at expert choices or predictions. The target crosses once and stays fully visible with no other center in its tile. Yellow corners in the forecast panels mark its true position. The figure shows the first example, the only one of these nine in which Persist kept the pair across the crossing. The retention estimate comes from the full set of paired crossings.

## Forecasting unfamiliar combinations

Each row averages the last six saves. Position accuracy in percent requires the right shade within two pixels. The first five scores cover unseen combinations. Original and Trained use assignment 0 and assignments 0–2 respectively. The two seed numbers identify separate trainings. Dense, Fixed and Learned use the six frozen reference runs from vm-00207.

| Model | Seed | +8 | +16 | +32 | All three +8 | All three +16 | Original +16 | Trained +16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1 | 49.48 | 14.15 | 2.57 | 14.35 | 0.27 | 13.95 | 14.04 |
| Fixed | 1 | 51.17 | 14.37 | 2.29 | 15.17 | 0.30 | 14.57 | 14.38 |
| Motion | 1 | 47.39 | 12.03 | 1.98 | 12.76 | 0.20 | 11.89 | 11.89 |
| Persist | 1 | 49.52 | 14.27 | 2.65 | 14.55 | 0.28 | 14.41 | 14.56 |
| Learned | 1 | 49.66 | 13.25 | 2.31 | 13.74 | 0.23 | 13.16 | 13.39 |
| Dense | 2 | 49.85 | 10.92 | 1.58 | 16.16 | 0.25 | 11.22 | 10.89 |
| Fixed | 2 | 48.77 | 13.83 | 2.33 | 13.29 | 0.34 | 13.95 | 13.86 |
| Motion | 2 | 50.32 | 13.70 | 2.15 | 15.25 | 0.37 | 13.79 | 13.64 |
| Persist | 2 | 49.85 | 14.13 | 2.30 | 15.44 | 0.43 | 13.66 | 13.80 |
| Learned | 2 | 39.52 | 8.46 | 1.36 | 8.54 | 0.08 | 8.90 | 8.65 |

- **Motion versus Fixed** lost 2.34 and 0.13 points at +16. It also lost 2.69 points on the original assignment in seed 1, outside the two-point tolerance.
- **Persist versus Motion** gained 2.24 and 0.43 points. Only seed 1 cleared the two-point target. Dropping one late save at a time moved the gains to 1.91–2.46 and −0.02–0.61 points. Against Fixed, those ranges were −0.50 to +0.11 and +0.11 to +0.47.
- **Against Dense**, Motion changed accuracy by −2.12 and +2.78 points. Persist gained 0.11 and 3.21 points. The large seed 2 differences narrowed by the final save.
- Original accuracy rose relative to the 20k checkpoint for both new models. Motion gained 3.87 and 2.75 points, Persist 2.90 and 4.39. Replay continued to include the original examples.

| Unseen +16 | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| Dense 1 | 12.14 | 13.54 | 12.91 | 13.54 | 16.39 | 16.39 |
| Fixed 1 | 12.95 | 13.15 | 13.28 | 14.72 | 15.16 | 16.94 |
| Motion 1 | 9.54 | 10.23 | 12.07 | 12.69 | 12.64 | 14.99 |
| Persist 1 | 11.77 | 14.13 | 15.18 | 13.81 | 14.44 | 16.26 |
| Dense 2 | 7.56 | 8.81 | 10.21 | 9.38 | 14.35 | 15.21 |
| Fixed 2 | 10.61 | 13.80 | 13.32 | 15.03 | 14.46 | 15.75 |
| Motion 2 | 12.05 | 12.82 | 13.81 | 14.91 | 12.69 | 15.93 |
| Persist 2 | 11.86 | 13.76 | 13.37 | 14.49 | 15.36 | 15.95 |

### Does repetition help specifically after a crossing?

Consider the 257 eligible targets that crossed on the last observed transition, and the 986 that stayed. The first four columns give +16 accuracy in each seed for these subsets over six saves. The last four cover **all** eligible targets on unseen assignments at **60k only**, before and after removing the selected branches while leaving the shared part in place.

| Model | Crossed 1 | Stayed 1 | Crossed 2 | Stayed 2 | 60k full 1 | Removed 1 | 60k full 2 | Removed 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 14.31 | 16.20 | 13.92 | 11.83 | 16.39 | — | 15.21 | — |
| Fixed | 16.22 | 15.86 | 16.99 | 14.96 | 16.94 | 15.89 | 15.75 | 15.51 |
| Motion | 13.66 | 13.58 | 15.77 | 15.23 | 14.99 | 14.11 | 15.93 | 15.78 |
| Persist | 15.46 | 16.36 | 16.88 | 15.67 | 16.26 | 15.87 | 15.95 | 15.36 |
| Learned | 14.68 | 14.78 | 10.07 | 9.15 | 14.55 | 9.95 | 11.74 | 3.33 |

Persist trailed Fixed on crossing targets in both seeds, despite repeating more pairs. At 60k, removing the branches reduced Persist's accuracy by less than one point in either seed. This checks reliance on the branches, with the caveat that removing them also reduces active width.

### Where forecasting breaks down

These percentages average both seeds at +16 except the final column. The identity-free score still requires a detectable shape, with a one-to-one match to targets.

| Model | +16 | Bounce | Orbit | Varying speed | Overlap | Clear | Ignore shade | Detected | Joint +32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 12.54 | 16.96 | 9.80 | 10.91 | 10.61 | 14.98 | 14.24 | 70.37 | 0.00 |
| Fixed | 14.10 | 20.56 | 10.71 | 11.10 | 12.06 | 16.67 | 15.31 | 76.31 | 0.00 |
| Motion | 12.86 | 17.14 | 9.56 | 11.94 | 10.79 | 15.49 | 14.28 | 72.97 | 0.00 |
| Persist | 14.20 | 20.57 | 10.70 | 11.41 | 11.95 | 17.05 | 15.37 | 75.20 | 0.00 |
| Learned | 10.85 | 15.36 | 8.36 | 8.90 | 9.31 | 12.80 | 12.47 | 68.48 | 0.00 |

The gap between detection and correct placement is large. Detected squares averaged roughly 38–39 retained pixels versus 49 for a solid square. Allowing the wrong shade helped little. All three objects were correct together in only 0.36% of Persist's eligible forecasts at +16. The corresponding +8 rate was 14.99%. The joint measure at +32 is at its floor.

### Processing cost

Timing covers a 32-frame forecast on the RTX 4090, averaging two per-seed medians from 40 repetitions after six warm-ups. Inputs are resident on the card. This includes routing and decoding and excludes scoring. The last column times the entire batch. Updates per second come from each training run. We timed all five models again here.

| Model | Updates/s 3090 | Updates/s 4090 | One clip, ms | 32 clips, ms |
|---|---:|---:|---:|---:|
| Dense | 115.61 | 185.04 | 13.11 | 13.11 |
| Fixed | 103.41 | 163.13 | 18.08 | 18.35 |
| Motion | 102.55 | 161.08 | 21.05 | 21.75 |
| Persist | 101.61 | 159.72 | 22.96 | 23.34 |
| Learned | 105.37 | 166.42 | 16.87 | 17.15 |

## What the pair can follow

In [vm-00207](../00207-composite/README.md), a fixed vote picked two small feedforward branches for each tile. It used only four frames of local contrast. A square crossing a boundary could look like two unrelated events. Here we try linking changes in the pixels over time and then test what happens when we give the winners eight extra frames before they have to compete again.

The input is 24 grayscale images of three 7 × 7 squares moving on a 64 × 64 field. One bounces, one orbits, and the third changes speed and direction. They can cover each other. The model gets no track IDs, motion labels, center coordinates or velocities. Six groups of four frames form six successive grids. Each grid has 16 tiles, each covering 16 × 16 pixels.

- **Fixed** is the earlier control. For each tile, 176 values describe contrast, its magnitude and absolute changes. A fixed random projection creates 32 groups of ten scores. The largest score in each group casts a fixed random vote over 20 experts. The two highest totals win.
- **Motion** divides each tile into 16 bins, each 4 × 4 pixels. It subtracts the temporal mean in each bin, keeps signed and absolute deviations and absolute changes, then normalizes the vector. A tile participates if at least one bin changes by more than two gray levels between successive frames in its group. The center of the changing pixels is the weighted average of bin locations, using absolute changes as weights. The nearest active center in the preceding grid supplies a link up to ten pixels away. Add 0.8 times the linked tile's accumulated vector, then apply the same projection and vote as Fixed. Compete again in each grid. Earlier grids can contribute up to the full 24 frames.
- **Persist** starts with Motion's votes. A linked tile inherits the chosen pair for up to two more grids, then holds a fresh competition. Losing the link ends the hold immediately. Two current tiles can inherit from the same previous tile. Splits, merges and mistaken matches are possible. A tile without change gets the default pair, experts 4 and 12.

These choices affect only the third of six Transformer blocks. Its feedforward layer uses a shared width of 384 plus two branches of 192 each. Only 10% of this bank runs at one position. Many different experts can run in one scene, and the rest of the network is dense. The three fixed rules each have 5,443,908 trainable parameters with identical starting weights for a given seed. We reuse Dense and Learned from vm-00207 for context. All five have active feedforward width 768.

The model predicts eight frames jointly. **Fixed, Motion and Persist copy the latest pair at the same tile into both blank future grids.** Learned chooses from its contextual state instead. A moving square can enter a different tile before those eight frames are over. For longer forecasts, the Transformer appends predicted codes. The router sees the decoded predictions, keeps decisions on the four overlapping grids and computes two new ones from the shifted 24-frame window. Persist carries the hold timer too. Every independent example starts fresh. The pair measurements describe the observed history. They cannot establish that an expert follows an object into unobserved frames.

## Training and measurement

Each seed gets 120 episodes of 500 ticks. The first 20k ticks use one assignment of shades to motions. Two other assignments alternate for 40k ticks. Replay retains earlier windows. All nine individual shade and motion pairings occur in training. Three of the six ways of combining them in one scene are held out. The [earlier report](../00207-composite/README.md#what-changes-in-the-movies) gives the exact assignments.

The [trainer](../dev/composite_train.py) uses the newest complete 32-frame window and seven uniformly replayed windows per update. No example crosses an episode boundary. This yields 56,280 updates per run. Two AdamW optimizers use a learning rate of 0.0003 and no weight decay. Reconstruction and eight predicted images train the encoder and decoder. Prediction losses on codes and images train the Transformer. The two new routing rules have no learned weights.

Four open recordings (1001 and 3001–3003) each supply 128 starts. All six assignments reuse the same paths and drawing order, giving 3,072 forecasts per save. These are paired comparisons. The final exam stays sealed. The [detector](../dev/composite_score.py) sees only forecast images. A hit requires a compact detection with the correct shade within two pixels of the true center. Targets must be at least half visible. An undetected eligible target counts as a miss. Joint accuracy requires all three eligible and correct. A scene has overlap if any square is obscured at any point from the start of the history through the scoring frame.

The [plan](../tasks/00223-motion.md) calls for at least two percentage points more individual accuracy at +16 on unseen assignments in **each** seed, losing at most two points on the original assignment. Compare Motion with Fixed, then Persist with Motion. Weight recordings, held-out assignments and saves equally over the six saves from 35k to 60k. A separate target is ten points more adjusted pair retention across tile boundaries for Persist over Motion.

For [tracking](../dev/motion_tracking.py), compare the unordered pair in the tile containing a square's center at the end of each four-frame group. Keep targets fully visible and alone in their center tile at both endpoints. To estimate the background match rate, require both other squares to meet the same conditions at the earlier endpoint. Compare the target's current pair with each of their earlier pairs and average the two indicators. Subtract this rate from the target's own match rate. Pool eligible transitions within each recording and assignment before taking equal means. A crossing means different center tiles at the two endpoints. Eight-frame comparisons can include a change and a return. For the separate +16 forecast split, use the last observed transition and apply the visibility rule at +16. This split does not require the two comparison squares.

## Reproduce

Use the [Makefile](Makefile) with the unmodified vm-00207 archive, including its checksum manifest. For faster input, point `PREVIOUS` at a local copy. The archive for this run is `~/data/research/visual-motor-agent/exp_00208/`. Use a fresh local output folder for a new run.

```sh
cd visual-motor-agent/00208-motion
export OUT=$(mktemp -d)
export PREVIOUS=$HOME/data/research/visual-motor-agent/exp_00207
make regression
make -j2 parity
make -j2 run
make score
make latency
make tables
make links
make check
make media
make verify
```

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090 in PCI order. Frozen scoring and timing use the 4090. To run serially on one card, set `CARD1=0 CARD2=0 EVALCARD=0` and use `-j1`. The two Python environments are described in [the project instructions](../CLAUDE.md#build-test-run-from-dev). `make verify` checks exact pixels and first-pass choices using the same GPU and software as the original evaluation. Different hardware or libraries can change rounding.

All 171 regression tests passed. On both GPUs, the grouped operations and gradients agreed with the reference within tolerance, and the captured training graph matched eleven eager updates exactly. True frames scored 100% and blank frames 0% on eligible targets. Copying the last frame scored 0.53% at +16 on unseen combinations.

The [independent recount](../dev/motion_check.py) checked 151 frozen files, the inputs, initialization, replay and optimizer records. It counted 903,168 scored frames in 98 archives and checked 3,840 corresponding movie frames. It reproduced the forecast and removal tables and the four-frame pooled retention and control rates. It also rebuilt Persist's decisions on observed grids using the saved fresh choices from Motion and independently computed pixel changes. This check does not independently reconstruct the random projection or later choices during the forecast.

From a clean export of `exp/vm-00208`, we matched all 333 source and configuration digests and repeated the tests, GPU parity checks and recount. [Replaying the four new runs from their checkpoints](../dev/motion_verify.py) reproduced all 368,640 scored images, 110,592 first-pass route maps and 16,384 movie-source frames exactly. The summaries, link breakdowns, figures and video matched byte for byte. We did not retrain the models or repeat the timing measurements.

## Next

Test whether **nearby tiles can agree on one pair before a crossing**. Pool votes among neighboring patches with compatible changes, then let the group compete for two branches. Keep the expert budget unchanged. Compare against Persist and Fixed, including scenes with two nearby squares to check for mistaken merges. Keep the same forecast criterion and report crossings at every position in the window. This pilot gives little reason to extend the timer alone.
