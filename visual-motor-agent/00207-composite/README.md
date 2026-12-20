# vm-00207 · Can local experts share a scene?

**Complete · 2026-12-20.** Source `exp/vm-00207` · [Task 00222](../tasks/00222-composite.md) · [Model](../dev/composite_experts.py) · [Training](../dev/composite_train.py) · [Forecasts](../dev/composite_eval.py) · [Makefile](Makefile)

**Fixed routing is worth another test. Neither router cleared the planned bar.** With unfamiliar combinations, Fixed raised individual position accuracy at +16 by 0.22 percentage points in seed 1 and 2.91 in seed 2. The planned improvement was at least two points in each. Learned trailed Dense by 0.90 and 2.47 points. Both routed implementations took longer to run than Dense.

**Predicting three objects together remains hard.** At +8 the models placed about half the squares correctly. At +16 even Fixed placed all three correctly only 0.32% of the time. At +32 no arm placed all three correctly on unseen assignments across the final six saves. The 48-second video in `~/data/research/visual-motor-agent/exp_00207/videos/composite.mp4` shows eight scenes selected by visibility alone.

## Forecasts on new combinations

A hit requires the correct shade within two pixels. The table averages the six saves from 35k through 60k, three held-out assignments and four open recordings. Joint accuracy requires every object to be eligible and correct. The original column uses assignment 0 at +16. The change compares it with that same model at 20k, immediately before the switch. Values are percentages apart from changes in percentage points.

| Model | Seed | +8 | +16 | +32 | Joint +16 | Original | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1 | 49.48 | 14.15 | 2.57 | 0.27 | 13.95 | +3.63 |
| Fixed | 1 | 51.17 | 14.37 | 2.29 | 0.30 | 14.57 | +4.45 |
| Learned | 1 | 49.66 | 13.25 | 2.31 | 0.23 | 13.16 | +6.72 |
| Dense | 2 | 49.85 | 10.92 | 1.58 | 0.25 | 11.22 | +8.20 |
| Fixed | 2 | 48.77 | 13.83 | 2.33 | 0.34 | 13.95 | +3.69 |
| Learned | 2 | 39.52 | 8.46 | 1.36 | 0.08 | 8.90 | +7.26 |

On average Dense, Fixed and Learned scored **12.54%, 14.10% and 10.85%** at +16. The apparent gain from Fixed was concentrated in seed 2, where Dense developed more slowly. By 60k, Fixed led Dense by just 0.55 and 0.54 points. Omitting one of the six late saves at a time gave a Fixed advantage of 0.02–0.50 points in seed 1 and 2.36–3.47 in seed 2. The small seed 1 difference is a near tie.

| Unseen +16 | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| Dense 1 | 12.14 | 13.54 | 12.91 | 13.54 | 16.39 | 16.39 |
| Fixed 1 | 12.95 | 13.15 | 13.28 | 14.72 | 15.16 | 16.94 |
| Learned 1 | 11.02 | 11.90 | 14.81 | 13.43 | 13.81 | 14.55 |
| Dense 2 | 7.56 | 8.81 | 10.21 | 9.38 | 14.35 | 15.21 |
| Fixed 2 | 10.61 | 13.80 | 13.32 | 15.03 | 14.46 | 15.75 |
| Learned 2 | 6.05 | 4.93 | 8.48 | 8.79 | 10.74 | 11.74 |

All six runs improved on their first assignment while replay continued. Learned in seed 2 nevertheless trailed Dense by 2.32 points on that assignment, beyond the two-point tolerance. Seen and held-out combinations had very similar scores. We found little evidence of a penalty for swapping appearances in these particular scenes. There is no test here of a new law or a new appearance.

![Accuracy across checkpoints for unseen combinations, the original assignment and the three training assignments](images/curves.png)

### Where predictions fail

Equal means over both seeds at +16 on unseen assignments. Overlap covers the entire observed and forecast interval. The motion columns cover all starts, including overlaps.

| Model | Bounce | Orbit | Varying speed | Overlap | Clear | Ignore shade | Detected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 16.96 | 9.80 | 10.91 | 10.61 | 14.98 | 14.24 | 70.37 |
| Fixed | 20.56 | 10.71 | 11.10 | 12.06 | 16.67 | 15.31 | 76.31 |
| Learned | 15.36 | 8.36 | 8.90 | 9.31 | 12.80 | 12.47 | 68.48 |

Detection is much more frequent than accurate localization. Relaxing identity does little to close the gap. The one-to-one identity-free score still requires detectable shapes. Across individual runs detected shapes averaged about 39 retained pixels versus a full square's 49. The joint measure at +16 is close to its floor. It is more informative at +8, where all three squares were correct in 15.25% of Dense, 14.23% of Fixed and 11.14% of Learned forecasts.

![Actual trajectories and predictions in two held-out scenes, one clear and one with a crossing](images/examples.png)

## What did the gate learn?

The table shows the effective number of experts, exp(entropy) of the selection frequencies, on the first prediction pass. This would be 20 under equal use. The center column uses only the tiles containing fully visible object centers in the last observed grid, with the three centers in distinct tiles. The last two columns ask how accurately the selected pair alone identifies the motion or shade on separate recordings. Chance is 33.33%. All entries average the last six saves.

| Router | All positions | Center tiles | Future slots | Motion | Shade |
|---|---:|---:|---:|---:|---:|
| Fixed, both seeds | 5.63 | 13.52 | 5.61 | 36.60% | 33.08% |
| Learned 1 | 19.49 | 10.26 | 13.04 | 35.38% | 45.75% |
| Learned 2 | 19.48 | 6.97 | 14.03 | 34.13% | 37.14% |

The learned gate spread work broadly in aggregate. On object centers it used fewer experts than Fixed. The pair gave little information about the motion law in either seed. Shade was easier to read from the learned pair, particularly in seed 1. These numbers leave open the possibility that the shared Transformer encodes motion, or that the branch activations carry information absent from their IDs.

Two [follow-up checks](../dev/composite_probe.py) help interpret these numbers. Tile location alone gave **38.41%** motion accuracy with the same lookup method, better than the expert pair. Some locations favor particular paths. The probe used 1,782 examples for fitting and 5,202 for scoring. These reuse 99 and 289 starts respectively, each with three centers in six assignments.

We compared each center across all 15 pairs of recolorings of the same scene. When the object's own shade changed, Learned switched the unordered expert pair 44.29% and 28.37% of the time in the two seeds. When only the other two shades changed, the rates were 15.33% and 12.66%. Fixed changed pairs 6.89% and 5.84% of the time in those two conditions, identically across seeds. This comparison includes changes to other objects and does not isolate one pixel-level cause. It suggests that the learned choice depends on appearance. Mixing weights can change even if the selected pair stays the same.

The fixed projection is identical across runs. An empty patch selects experts 4 and 12. They dominate the total while the occupied patches use a wider range. Below, changing the shades kept all three highlighted pairs the same for Fixed in this example. Learned changed the highlighted pair in the second row of the grid.

![Experts selected for each spatial position before and after a change of appearance](images/routes.png)

### Removing the branches and measuring cost

At **60k only**, removing both selected contributions in block three reduced +16 accuracy on unseen assignments from 16.94% to 15.89% and 15.75% to 15.51% for Fixed. The corresponding changes for Learned were 14.55% to 9.95% and 11.74% to 3.33%. Learned relied more heavily on its branches in these tests, while scoring below Dense. The removal reduces active width, so it does not isolate the value of selecting the correct pair.

Training updates per second are from each full run, including intermediate saves. Latency is the mean of the two per-seed medians on the RTX 4090, 40 repetitions after six warm-ups. It covers a 32-frame forecast with resident inputs, including routing and decoding, excluding detection. Batch latency covers the entire batch.

| Model | Updates/s on 3090 | Updates/s on 4090 | One clip, ms | 32 clips, ms |
|---|---:|---:|---:|---:|
| Dense | 115.6 | 185.0 | 13.24 | 13.27 |
| Fixed | 103.4 | 163.1 | 18.51 | 19.02 |
| Learned | 105.4 | 166.4 | 17.45 | 17.39 |

## Question

[vm-00206](../00206-sparse-routing/README.md) could route two unrelated half-images when we supplied the seam. Here the objects move throughout a single image. There are no supplied boundaries. Does a sparse gate improve forecasting when familiar motion laws appear in unfamiliar combinations?

## What changes in the movies

Three 7 × 7 squares move independently on a 64 × 64 field. The first moves at constant velocity and reflects off the walls. The second follows a circle. The third has a steady drift plus a rotating velocity component and reflects off the walls. Their paths can cross. A random drawing order per episode allows one square to occlude another. There is no collision response between squares. [World and renderer](../dev/composite_world.py).

The three shades are dark, medium and light (104, 174, 244 on a background of 20). Each row specifies their assignment **in the order bouncing, orbiting, varying velocity**.

| Assignment | Bouncing | Orbiting | Varying velocity | When used for training |
|---|---|---|---|---|
| 0 | Dark | Medium | Light | First 20,000 ticks |
| 1 | Medium | Light | Dark | Next 40,000, alternating with 2 |
| 2 | Light | Dark | Medium | Next 40,000, alternating with 1 |
| 3 | Dark | Light | Medium | Never |
| 4 | Light | Medium | Dark | Never |
| 5 | Medium | Dark | Light | Never |

All nine individual shade and motion pairings occur in training. The test holds out **three combinations of the pairings**. At evaluation the six assignments use identical paths and depth orders within a recording. New trajectories come from the four open seeds 1001 and 3001–3003. The final examination remains sealed.

## Training and routing

Each model starts from scratch with the same underlying Eight initialization for a given seed. Every 500 ticks a new episode begins. After 32 observations in the episode, each tick gives one update on the latest 32 frames and seven uniform samples from all valid windows seen through that tick. No example crosses a reset. Each arm receives the same 56,280 updates per seed. Replay includes assignment 0 after the switch, so retention measures the whole learning system with replay.

The model encodes every four images into a 4 × 4 grid of 64-dimensional codes. Six grids supply 24 observations. A six-block Transformer of width 192 predicts two new grids in one pass. Two blank future grids query the observed history. The decoder turns the two predicted grids into eight images. For a longer forecast, append predicted grids to the history and roll forward in blocks of eight. Models see only pixels. Use the joint Eight losses and two AdamW optimizers at 0.0003 with zero weight decay.

| Model | Third feedforward layer | Trainable parameters |
|---|---|---:|
| Dense | Original 768 hidden units | 4,113,348 |
| Fixed | Shared 384 and two branches of 192 chosen by a fixed patch signature | 5,443,908 |
| Learned | Shared 384 and two branches of 192 chosen by a learned gate | 5,447,768 |

All three use the same attention, residual structure, encoder, decoder and five remaining dense feedforward layers. For routed arms each position uses two of twenty branches. The [grouped matrix operations](../dev/composite_gemm.py) sort selected rows by branch, evaluate only assigned rows, and restore the original order, with no per-expert capacity limit. The active feedforward width is 768 in every arm. The routed models store more weights and must compute and apply a gate. The 10% budget refers to the expert bank at one position. Many more branches can run across a batch. AdamW maintains one clock per bank parameter tensor, so an idle slice can still move under its accumulated moments.

- **Fixed** uses four observed images for each tile. It subtracts the tile mean from averages over 4 × 4 pixel cells and combines these contrasts, their magnitudes and absolute temporal differences. A fixed projection maps 176 values to 320. One of every ten wins. The 32 winners cast fixed random votes for 20 branches. The two highest get equal weights. Constant inputs tie and share a default pair. The blank future positions reuse the last known tile choices. During long forecasts the gate uses decoded predictions for the added history. The predictor itself still advances on latent codes.
- **Learned** scores the contextual representation after attention and normalization. Its linear gate selects the two largest logits and weights their outputs by twice their two-way softmax. The forecast objective trains the selected weights. A load penalty of 0.0001 times 20 times the dot product of mean softmax probabilities and empirical selection fractions encourages wider use. The latter fractions have no gradient. Blank positions route from their contextual states.
- These designs also differ in their input and mixing weights. A comparison between them alone cannot isolate learning the gate. Neither uses world identifiers, positions of objects, switch signals or a rule assigning which expert should learn a motion.

## Measurement

There are 16 trajectories per open recording, eight starts per trajectory, six permutations and four recordings. This gives 3,072 forecasts at each save. The same trajectories recur across permutations, saves and models. The starts and comparisons are paired, so the count is not a number of independent experiments.

The [detector](../dev/composite_score.py) assigns pixels to the nearest shade, cleans scattered pixels and thin halos and looks for a compact group in a 7 × 7 neighborhood. It requires at least 16 supported pixels and a majority of the retained shade. Detections at almost the same center compete. This procedure sees the predicted images only. A hit requires the right shade within two pixels of the true center. At least half of the target must be visible at the scoring tick. An eligible target that goes undetected is a miss. The joint score requires all three targets eligible and correct. The identity-free check matches the same detections one to one, ignoring shade. Blur can cause a missed detection or a wrong shade.

Score +8, +16 and +32, averaging rates over recordings and assignments equally. Overlap means at least one partially or wholly obscured square at some point from the start of the 24 observed frames through the forecast tick. The primary score is individual accuracy at +16 on unseen combinations averaged over the last six saves, 35k through 60k. A promising arm must beat Dense by at least two percentage points in each seed with no drop greater than two points on assignment 0 relative to Dense. Change from the 20k checkpoint describes retention separately.

At 60k remove the two expert contributions and leave the shared path intact. The score change tests reliance on the branches and includes the effect of reducing active width. For a separate diagnostic, inspect the unordered pair of winners in the tile containing each center in the last observed grid. Only use starts with all three objects fully visible in distinct tiles. A lookup table fitted on recording 1001 predicts the most frequent motion law or shade associated with each pair. Score on the other three recordings, using all six assignments. Ties take the lowest tied class index. A pair absent from the fit takes class zero. Both tasks have balanced labels, with a one-third baseline. This is a test of information available in the pair. It does not establish what the branch computes.

## Reproduce

Use a new local directory. Running both seeds in parallel requires both cards. The installed GPU Python includes PyTorch and Triton. CPU checks and plots use the topic's CPU environment.

```sh
cd visual-motor-agent/00207-composite
export OUT=$(mktemp -d)
make test
make -j2 parity
make -j2 run
make check
make score
make latency
make tables
make recount
make media
```

For one card use `make -j1` with `CARD1=0 CARD2=0 EVALCARD=0`. The original run used the RTX 3090 for seed 1 and the RTX 4090 for seed 2. The RTX 4090 ran all frozen forecasts. The commands read checkpoints from the output folder. The [training audit](../dev/composite_check.py) independently regenerates replay and checks tape hashes, initialization, checkpoints, update counts and AdamW state. The [parity test](../dev/composite_parity.py) compares the GPU projections and gradients with ordinary linear layers and compares graph replay with eleven eager updates.

All 156 tests passed, including the earlier routing and specialist tests. True images scored 100% and blank images 0% on every eligible target. Copying the last frame reached 0.53% on unseen assignments at +16. The [independent recount](../dev/composite_recount.py) read 534,528 images from 58 archives, checked 2,304 corresponding video-source frames, rebuilt eligibility and overlaps from pixels, and matched the [main tables](../dev/composite_tables.py) and all four branch-removal summaries. From a clean export of the source tag we checked the model and scripts against the run, reproduced all 24,576 held-out movie-source frames from the six final checkpoints, and reproduced both summaries, all three figures and the video. We did not repeat the training runs. The data archive is `~/data/research/visual-motor-agent/exp_00207/`.

## Next

Try making the expert choice depend on changes over the full 24 observations. Compare a motion-based input to the current contextual gate with the same branches, weights per prediction and optimization schedule. Include a stable random assignment as a control. Test whether the chosen pair follows an object through a tile boundary and whether holding that pair for one forecast block helps. Score +8 joint accuracy and +16 individual accuracy. Both have headroom here.
