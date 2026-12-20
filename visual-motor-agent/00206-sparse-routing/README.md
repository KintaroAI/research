# vm-00206 · Can local competition route a movie?

**Complete · 2026-12-20.** Source `exp/vm-00206` · [Task 00221](../tasks/00221-sparse-routing.md) · [Brain research and designs](../notes/cortical-routing.md) · [Router](../dev/sparse_route.py) · [Live dispatch](../dev/sparse_dispatch.py) · [Channel masks](../dev/sparse_hidden.py) · [Makefile](Makefile)

**Use the signature to choose where to send an input.** A readout trained on whole clips sent both halves of a two-world clip to their designated specialists in 99.76% of cases. The dense control managed 76.58%. The split was given. The test checks two routing decisions, without asking either predictor to simulate a composite scene.

**Keep the trained predictor intact.** Forcing each group of 48 feedforward channels to keep only its five largest responses by magnitude dropped ball accuracy from 88.69% to 25.00% at +16. The comparison used frozen weights. A model trained with sparse branches from the start could behave differently.

These are two diagnostics on the same two sets of specialist weights from [vm-00205](../00205-spare/README.md). No new lives. No test of forgetting, autonomous discovery of specialists or elapsed-time savings. The 48-second video is in `~/data/research/visual-motor-agent/exp_00206/videos/hidden.mp4`.

## One visual input, many local decisions

![A Breakout tile keeps 21 of 32 winners across two ticks. A stitched clip sends the left half to Breakout and the right half to Discs.](images/signature.png)

Each tile picks one winner in each of 32 groups of ten. The same 320 fixed projections apply everywhere. Nearby clips can share some winners without matching exactly. The readout sees the **average of the tile codes**. To read one half of the image, average just its eight tiles. The weights stay the same.

We used Known at tick 340,000 in both seeds. The original trainers gave one path each to Breakout, Discs and Orbit. Each path has a fixed mask with half of the model's coefficients active. A and C use the same coordinates with independent values. At calibration time all three predicted the last eight observed frames from the previous 24. The path with the lowest squared pixel error supplied the training target for a small readout. Training the readout used no world names or future frames. The **specialists themselves were trained with world labels**.

For each world, the first 4,096 frames of the original training stream gave 509 overlapping examples at stride eight. The teacher chose A on every Breakout example and B on every Discs example. It chose C on 497 and 501 of the 509 Orbit examples in the two seeds, sending the rest to B. One fit per seed and representation, with no fitting on the four open recordings.

- Sample eight frames four ticks apart ending at the current observation. Divide each image into 16 squares of 16 × 16 pixels. Average 4 × 4 pixel cells inside each square.
- For each tile subtract its space-time mean. Concatenate the centered values, their magnitudes and the absolute differences between consecutive sampled images. This gives the **368 dense features**. Brightness alone uses the mean gray value and its square after pooling.
- Project the dense features with the same fixed Gaussian matrix in all sparse variants. Keep 32 of 320 scores per tile as binary ones. Compare one per ten, two per twenty and the largest 32 across the tile. Ties favor earlier indices. A blank tile therefore carries a fixed pattern.
- Fit a linear ridge readout with an unpenalized intercept, unit ridge penalty after scaling centered vectors to unit mean squared length, and three output scores. Choose the largest before forecasting. The sparse versions include a projection and a nonlinear selection. The dense comparison cannot attribute the result to sparsity alone.

### Can the readout handle just part of a scene?

The test takes the left half of Breakout and right half of Discs, Discs and Orbit, then Orbit and Breakout. For each pair use matching recording and start indices. A pair counts only if **both** halves go to the correct specialist. The seam is always known at column 32. Computation within a tile never crosses it. Scoring each source half independently thus gives the same inputs as actually stitching the clips. We checked this on all pairs with the one-of-ten implementation.

| Readout fitted on whole clips | Both right, seed 1 of 3,072 | Both right, seed 2 of 3,072 | Both right, mean | Individual halves, mean |
|---|---:|---:|---:|---:|
| Brightness | 696 | 702 | 22.75% | 54.98% |
| Dense | 2,327 | 2,378 | 76.58% | 87.90% |
| One of ten | 3,061 | 3,068 | 99.76% | 99.88% |
| Two of twenty | 3,063 | 3,070 | 99.82% | 99.91% |
| Top 32 per tile | 3,067 | 3,070 | 99.89% | 99.94% |

Every sparse variant did well. **We have no evidence that separate groups of ten are necessary.** One competition over the entire tile also worked. The same scenes and projection were used in both seeds. These are repeated tests of a fixed example set. There is no test yet of two objects occupying the same tile or learning the boundary.

### Does the signature preserve similarity?

Fraction of the 32 winners shared at matching tile positions. The second column includes constant tiles. The third pools only pairs in which both tiles vary in the sampled, downsampled clip. A second copy is a different trajectory at the same time in the same world. A different world uses the next world in the cycle above.

| Comparison | All tiles | Both have contrast |
|---|---:|---:|
| One tick apart | 83.23% | 77.67% |
| Another copy of the same world | 46.26% | 40.41% |
| Different worlds | 16.37% | 17.23% |

This is a property of the fixed projection and these recordings. It does not depend on training seed. Adjacent raw histories share 31 frames. Sampling every fourth frame leaves the eight sampled times offset by one tick, with no identical timestamps. Common layout and texture can also make two clips similar. The experiment did not isolate motion.

### Whole clips and real forecasts

For each seed, 256 starts × three worlds × four open recordings (1001 and 3001–3003) gave 3,072 routing decisions. Dense and all sparse readouts selected the designated specialist on all 3,072, including when 16 levels of gray were added with saturation to the router input alone. Brightness alone sent every Breakout example to C. Under the shift it sent every example to B. The whole-world test is easy enough that it cannot distinguish dense from sparse features.

The table reports the share of eligible objects located within two pixels at +16. Missing predictions count as misses. Average the recordings equally. For each start use its selected path's stored vm-00205 predictions. The recent-error rule runs three retrospective predictions before choosing. The router uses the observed images directly.

| Rule | Seed | Ball | Food | Square |
|---|---:|---:|---:|---:|
| Designated, dense or any sparse readout | 1 | 87.13% | 32.08% | 17.77% |
| Recent error | 1 | 87.13% | 32.08% | 17.68% |
| Brightness | 1 | 0.00% | 32.08% | 17.77% |
| Designated, dense or any sparse readout | 2 | 86.83% | 31.98% | 27.54% |
| Recent error | 2 | 86.83% | 31.98% | 27.54% |
| Brightness | 2 | 0.00% | 31.98% | 27.54% |

As a separate implementation check, we fed the live one-of-ten router interleaved inputs from recording 1001, gathered only winning readout rows, ran **one of the three predictors per clip**, then restored the original order. All 768 forecasts in each seed matched the unmodified GPU reference pixel for pixel at +16. The signature keeps 10% of its output bits. Computing all candidate scores and running a predictor still cost work. There is no 10× speed claim.

## Inside the Transformer

On recording 1001 alone, bypass the visual router and use the designated path. Predict 16 frames from the last 24 observations in two autoregressive blocks of eight, decoding in mode with a single pass per block. Apply a mask after GELU at every position in all six feedforward layers, for both blocks of eight. Rank by magnitude and preserve the signed values without rescaling. Local groups are consecutive channels. No spatial or functional neighborhood was learned for them. The fixed random control uses a different subset in each layer and the same subsets in both seeds. All dense operations still run.

The two numbers in each cell are seeds 1 and 2. Each seed has 252 eligible balls, 512 food discs and 256 squares. The planned tolerance for both diagnostics was a loss of at most one percentage point on every target in both seeds relative to the unchanged predictor.

| Channels retained per position | Ball at +16 | Food at +16 | Square at +16 |
|---|---:|---:|---:|
| All 768 | 88.10 / 89.29% | 30.86 / 32.23% | 20.31 / 29.69% |
| 24 of 48 per group, 50% | 86.90 / 82.54% | 29.88 / 26.76% | 19.53 / 25.00% |
| 5 of 48 per group, 10.42% | 39.29 / 10.71% | 15.23 / 10.74% | 14.45 / 17.58% |
| Top 80 of 768, 10.42% | 47.22 / 13.49% | 15.23 / 12.89% | 15.63 / 14.84% |
| Fixed random 80, 10.42% | 0 / 0% | 0.20 / 0.20% | 0 / 0% |

No mask passed. Even keeping half cost 6.75 points on the ball in seed 2. Local 10.42% missed the ball entirely on 133 and 191 of 252 starts, up from 20 and 11. Food accuracy also fell with a center-based detector, from 30.86% in both seeds to 16.60% and 11.33%. There was no consistent advantage for local groups over global selection.

![Ground truth and forecasts from the unmodified model, two local masks, global selection and fixed random masks](images/hidden.png)

## Checks and reproduction

The [tables](../dev/sparse_tables.py) use the project's original measurements. An independent recount rebuilt all five readouts, checked choices and overlaps, and rescored all 7,680 saved +16 images with the original detectors. Dense GPU hits matched the previous CPU hits for every target. An initial live check found gray values differing by one level with different GPU precision settings. Matching deterministic settings and disabling cuDNN TF32 across the scripts resolved this. No calibration winner or routing decision changed. All eight synthetic tests passed. A clean run of the source tag reproduced all 220 arrays, both figures and the video. The combined test suite for this and the preceding specialist models passed all 133 tests.

Use a fresh destination and the earlier data under `~/data/research/visual-motor-agent`. The training prefixes come from vm-00196 and the Orbit generator. Checkpoints, masks and per-path exam files come from vm-00205. The task uses the GPU PyTorch environment for prediction and the CPU environment for tests, tables and media. No final exam data are used.

```sh
cd visual-motor-agent/00206-sparse-routing
export OUT=$(mktemp -d)
make test
make -j2 run CARD1=0 CARD2=1
make tables media
```

For a single card use `make -j1 run CARD1=0 CARD2=0`. The original run used the RTX 3090 for seed 1 and RTX 4090 for seed 2. Data, model source checksums and the video are under `~/data/research/visual-motor-agent/exp_00206/`. The source tag includes the model and scoring code. Images are generated under `$OUT/images`.

## Next

Train on scenes containing two moving objects with swappable motion rules and test unseen combinations without a supplied split. Compare a shared Transformer, the fixed sparse gate and a learned pair of feedforward experts per patch. Keep attention and a small common path active, match the active width and measure joint forecast accuracy, retention and latency. See the [design note](../notes/cortical-routing.md).
