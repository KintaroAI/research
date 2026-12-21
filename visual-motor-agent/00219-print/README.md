# vm-00219 · Can one visual system preserve letters and moving objects?

**Complete · 2026-12-20.** Source `exp/vm-00219` · [Plan](../tasks/00234-printed-world.md) · [Printed world](../dev/world/printed_world.py) · [Training](../dev/printed_train.py) · [Letter scoring](../dev/printed_scores.py) · [Object scoring](../dev/printed_objects.py) · [Makefile](Makefile)

**Yes, for reconstruction.** A single encoder and decoder recovered 16,377 of 16,384 newly printed characters (99.96%) on the opening Shakespeare passage. They also recovered 99.60% of the visible Breakout balls and 100% of the food discs within two pixels. Both older visual systems recovered about 1.2% of printed characters at best on the same passage. These tests supply the real target frames to the encoder. A Transformer still has to predict what comes next.

[Original visual system](/home/user/data/research/visual-motor-agent/exp_00219/videos/inputs.mp4) · [Shared visual system after training](/home/user/data/research/visual-motor-agent/exp_00219/videos/learned.mp4)

## What training changed

The visual architecture is the same as in [vm-00218](../00218-challenge/README.md). A four-frame clip at 64 × 64 pixels becomes a 4 × 4 grid with 64 continuous values per location. The decoder reconstructs the four frames together. One common pair of networks has 1,414,148 trainable parameters. Training begins from a fresh seed 1 initialization. There is no predictor in this model.

Each update samples 16 four-frame clips from each world without crossing 500-frame cuts. The visual loss is mean squared pixel error weighted by one plus eight times the pixel’s intensity range over the clip, using normalized grayscale. We divide each world’s weighted sum by its total weight and give each world one third of the update. This emphasizes small moving objects and newly printed strokes. AdamW uses zero weight decay and a learning rate of 0.0003 for the first 30k steps and 0.0001 for the last 10k.

The two moving worlds use seed 1 frames 120000–151999 of the archived vm-00196 recordings. Text uses 24,000 consecutive characters from the training split starting at 120000 and 8,000 shuffled characters balanced across the 65-symbol alphabet. Cells are 16 × 16 pixels. Each new page starts with a single printed symbol. Every tick adds one character in reading order. Spaces use a low rule and line breaks a bent arrow. No token IDs, world identity, object labels or classification objectives reach the model. The first 90% of the corpus is reserved for training and development. The last 10% stays out of visual pretraining and these tests.

## What survives a round trip?

All entries are percentages. The printed columns measure the newly revealed cell. A hit is the nearest of 65 templates in squared pixel distance, with blank paper and ties counted as misses. Clear hits also require root mean squared error no greater than 20% of the ink-to-paper contrast. The final checkpoint was chosen in advance. It needed 95% on both character tests and 90% each on ball and food recovery.

| Update | Balanced alphabet | Natural passage | Non-whitespace | Clear hits on passage | Ball | Food |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 95.41 | 97.05 | 96.64 | 95.41 | 86.93 | 98.29 |
| 20k | 97.67 | 99.20 | 99.03 | 97.65 | 98.51 | 99.27 |
| 30k | 98.99 | 99.84 | 99.81 | 99.11 | 99.70 | 99.76 |
| 40k | 99.42 | 99.96 | 99.95 | 99.64 | 99.60 | 100.00 |

![Original and reconstructed first page at four checkpoints](images/learned.png)

The left column shows the raw page, the right its reconstruction. Rows run from 10k to 40k. The balanced test places each character once in each cell. The natural sample uses the first 4,096 training characters, separate from the vision training slice. Four offsets of the entire stream place each target in all four temporal positions, so there are 4,160 balanced and 16,384 natural presentations. These are repeated alignments. The 40k model matched 4,136 balanced presentations and 13,341 of 13,348 non-whitespace presentations. Raw text decoded perfectly and the final model made no false marks on blank paper.

The two motion tests use the established object detector on frame +16 after showing the true clip from +13 through +16. Each recording has 256 forecast origins. We average rates equally across recordings 1001 and 3001–3003, with 1,010 eligible ball targets and 2,048 food targets in all. The final exam stays closed.

## Could we have kept an older model?

| Existing weights | Cell size | Balanced hits | Natural hits | Ball (%) | Food (%) |
|---|---:|---:|---:|---:|---:|
| Raw frames | 16 | 4,160 | 16,384 | 100.00 | 100.00 |
| vm-00207 Dense 1 | 8 | 1 | 1 | 0.00 | 92.63 |
| vm-00207 Dense 2 | 8 | 13 | 1 | 0.00 | 89.55 |
| vm-00207 Dense 1 | 16 | 54 | 110 | 0.00 | 92.63 |
| vm-00207 Dense 2 | 16 | 57 | 197 | 0.00 | 89.55 |
| vm-00186 Shared 1 | 8 | 11 | 7 | 99.70 | 100.00 |
| vm-00186 Shared 2 | 8 | 11 | 8 | 99.60 | 100.00 |
| vm-00186 Shared 1 | 16 | 6 | 87 | 99.70 | 100.00 |
| vm-00186 Shared 2 | 16 | 3 | 148 | 99.60 | 100.00 |

The balanced denominator for 8-pixel cells is 16,640. Object rates are repeated because changing the font leaves both motion inputs unchanged. The [moving-square model](../00207-composite/README.md) turns the letters into patches. The [Breakout and Discs model](../00186-shared-mask/README.md) preserves both moving objects, but its best text match rate was 0.90%. We chose 16-pixel cells for the new training run so each cell spans one spatial stride of the encoder. The new training, initialization, stream mixture and pixel weighting changed together. We cannot attribute the improvement to any one of them.

![Older moving-square codec, seed 1 then 2, 8 and 16 pixels per cell](images/codec.png)

## How did those same weights handle moving squares?

After the main study the owner asked about the blur in the first movie. We checked exactly the same Dense seed 1 visual weights on recording 1001, assignment 3. At +16 they recovered **374 of 383** eligible squares (97.65%) from the true clips. The vm-00218 Warm team at 60k forecast **44 of 383** (11.49%) correctly on the same starts. Forecasting uses the six observed latent grids and then the predicted grids. Decoded pixels are used for display and scoring. This is one recording and one mapping. The [video](/home/user/data/research/visual-motor-agent/exp_00219/preflight/squares/squares.mp4) shows the first eight of the 128 starts. The [comparison script](../dev/printed_squares.py) checks the archived forecasts against the movie data.

![Actual, reconstructed and forecast frames at the first start](images/example.png)

## Reproduction

Run in this directory with the project CPU environment and the GPU environment from the Makefile. The archived corpus is the Tiny Shakespeare input used in the repository's existing TextWorld. The reader checks the complete SHA-256 digest. Set CORPUS to use the local copy in llm-fundamentals. The Makefile also uses the original vm-00186, vm-00196 and vm-00207 archives. The optional squares target also uses the vm-00218 Warm seed 1 archives. Use a fresh output directory. The frozen checkpoints contain encoder and decoder weights. Replay training from the start to reproduce the optimizer trajectory.

```sh
export OUT="$(mktemp -d)"
make test preflight prepare parity train score media squares
```

Training used an RTX 4090. The optimized path matched 32 direct updates exactly, including AdamW state on both sides of the rate change. An independent check confirmed the source pixels, all 1.92 million sampled clips, weighting and loss gradients. Both 576-frame videos and the additional 256-frame comparison were decoded and compared against their source images.

A clean export of `exp/vm-00219` matched the source hashes, passed all 34 tests and repeated the full 40k training run. The sampled starts, losses, four vision checkpoints, reconstruction scores, all three figures and all three videos matched byte for byte.

## Next

Freeze this exact pair for the forecast experiment. Separate letter reconstruction, predicting an unseen character, and keeping that skill through a stretch without text. Compare the same predictor IDs before and after the break, as well as the deployed teams.
