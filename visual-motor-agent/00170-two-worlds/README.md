# vm-00170 — Interleaving two watched worlds

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00184](../tasks/00184-two-worlds.md) · [Makefile](Makefile) · [Model](../dev/worlds_train.py)

**One set of weights can forecast both worlds if training keeps returning to each.** At the final checkpoint, the same encoder, transformer and decoder located **84.0% of balls** and **28.1% of food discs** within two pixels at +16. It saw only images. Each forecast began with a history from one world.

**Switching worlds lost nearly all the earlier skill.** The sequential model reached **86.4%** on the ball at +16 after 120k court ticks. After 20k ticks of discs without court replay, that score was **zero** in all four exams on both seeds. Across all six post-switch saves it located none of 12,120 eligible balls at +16. These are repeated readings on the same starts. At +8 the score fell from 93.1% to 0.03% on average after the switch. This is evidence of catastrophic forgetting in the tested order. We did not test the reverse order or measure how quickly the model could relearn the court.

## Last checkpoint, equal exposure to each world

These percentages average both seeds and all four exams. Each model has seen 120k ticks of the tested world. Separate uses a different model for each world.

| Training | Ball +8 | Ball +16 | Food +8 | Food +16 |
|---|---:|---:|---:|---:|
| Separate | 93.1 | 86.4 | 73.9 | 33.1 |
| Mixed | 92.3 | 84.0 | 70.2 | 28.1 |
| Sequence | 0.0 | 0.0 | 72.9 | 31.2 |

**There may be a cost to sharing.** Over the six exposure-matched saves, Mixed averaged 80.7% on the ball at +16 versus 80.3% for Separate. On food discs the means were 25.7% and 29.8%. Mixed lost 9.0 percentage points on seed 1 and gained 1.0 on seed 2 for food. Neither world gave a consistent difference between Mixed and Separate at +8 or +16 under the [planned rule](../tasks/00184-two-worlds.md). That leaves the cost unresolved.

Comparing Mixed with Sequence at matching global ticks, Mixed led on the ball at +8 and +16. For food the primary comparison was unresolved at both horizons. At +8 only two of six omissions preserved that unresolved decision. The centre reader gave Mixed a lead at +8, surviving four of six omissions. Earlier saves give Mixed more disc experience than Sequence. The endpoint table removes this difference.

![Prediction accuracy at each horizon by model and seed](images/scores.png)

## The two training orders

Both models receive exactly 120,000 ticks per world. They use the joint encoder, transformer and decoder from [vm-00161 Eight](../00161-forecast-length/README.md). Each update uses the latest complete window plus seven windows drawn from the same world. No window straddles a world change. Both worlds give 64 × 64 grey images and the model receives no world label. The paddle follows the existing script. The model only watches.

- **Mixed** alternates, beginning with the court. Each world advances only on its own ticks.
- **Sequence** trains on the court first, then the discs. The model and both optimizer states continue through the switch. The second half contains no court replay.
- **Separate** uses Sequence before the switch for the court and the first 120k ticks of [vm-00159 Four](../00159-long-clips/README.md) for the discs. The latter is a historical run.

Mixed at 140k, 160k, 180k, 200k, 220k and 240k has seen 70k to 120k ticks per world. We compare with Separate at those exposures and Sequence at the same overall tick. Sequence has seen 120k court frames and only 20k to 120k disc frames at those saves. At the endpoint all methods have matched experience per world. We also compare Sequence’s six court scores after the switch with its fixed court score at 120k.

![Court accuracy before and after the switch to the disc world](images/court.png)

## Measurements

Shares run from zero to one. Each mean weights the four exams equally.

### Six-save paired differences

| Comparison | Seed 1 | Seed 2 | Rule | Omissions agreeing |
|---|---|---|---|---|
| discs Mixed minus Separate food +8 | -0.0869 | -0.0013 | unresolved | 6 |
| discs Mixed minus Sequence food +8 | 0.0313 | 0.1102 | unresolved | 2 |
| discs Mixed minus Separate food +16 | -0.0903 | 0.0095 | unresolved | 6 |
| discs Mixed minus Sequence food +16 | 0.0032 | 0.0814 | unresolved | 6 |
| discs Mixed minus Separate centre +8 | -0.0864 | -0.0012 | unresolved | 6 |
| discs Mixed minus Sequence centre +8 | 0.0335 | 0.1104 | ahead | 4 |
| discs Mixed minus Separate centre +16 | -0.0886 | 0.0053 | unresolved | 6 |
| discs Mixed minus Sequence centre +16 | 0.0014 | 0.0807 | unresolved | 6 |
| court Mixed minus Separate ball +8 | -0.0244 | 0.0075 | unresolved | 6 |
| court Mixed minus Sequence ball +8 | 0.9021 | 0.8975 | ahead | 6 |
| court Sequence minus Pre ball +8 | -0.9366 | -0.9253 | behind | 6 |
| court Mixed minus Separate ball +16 | -0.0318 | 0.0385 | unresolved | 6 |
| court Mixed minus Sequence ball +16 | 0.8097 | 0.8036 | ahead | 6 |
| court Sequence minus Pre ball +16 | -0.8772 | -0.8505 | behind | 6 |

### Discs over six saves

| Model | Seed | Tick | food | poison | lost | second_lost | rmse | n | centre |
|---|---|---|---|---|---|---|---|---|---|
| Mixed | 1 | 8 | 0.6239 | 0.7585 | 0.0055 | 0.0059 | 16.5278 | 512.0000 | 0.6256 |
| Mixed | 1 | 16 | 0.2118 | 0.3735 | 0.0790 | 0.0430 | 23.8935 | 512.0000 | 0.2100 |
| Mixed | 1 | 32 | 0.0276 | 0.0803 | 0.4464 | 0.1626 | 32.8563 | 512.0000 | 0.0275 |
| Mixed | 1 | 64 | 0.0045 | 0.0141 | 0.6939 | 0.3916 | 34.9364 | 512.0000 | 0.0044 |
| Mixed | 1 | 100 | 0.0039 | 0.0109 | 0.7529 | 0.4482 | 35.0993 | 512.0000 | 0.0035 |
| Mixed | 2 | 8 | 0.7149 | 0.8117 | 0.0019 | 0.0037 | 15.4532 | 512.0000 | 0.7145 |
| Mixed | 2 | 16 | 0.3026 | 0.4659 | 0.0371 | 0.0263 | 22.0645 | 512.0000 | 0.2987 |
| Mixed | 2 | 32 | 0.0443 | 0.1130 | 0.3520 | 0.1295 | 32.5861 | 512.0000 | 0.0428 |
| Mixed | 2 | 64 | 0.0065 | 0.0155 | 0.6288 | 0.3805 | 35.9091 | 512.0000 | 0.0063 |
| Mixed | 2 | 100 | 0.0050 | 0.0099 | 0.6788 | 0.4312 | 36.1093 | 512.0000 | 0.0046 |
| Sequence | 1 | 8 | 0.5926 | 0.7042 | 0.0101 | 0.0134 | 16.8980 | 512.0000 | 0.5920 |
| Sequence | 1 | 16 | 0.2087 | 0.3458 | 0.0921 | 0.0669 | 24.2940 | 512.0000 | 0.2087 |
| Sequence | 1 | 32 | 0.0299 | 0.0803 | 0.4400 | 0.2002 | 33.0507 | 512.0000 | 0.0301 |
| Sequence | 1 | 64 | 0.0048 | 0.0125 | 0.6607 | 0.4111 | 35.5166 | 512.0000 | 0.0041 |
| Sequence | 1 | 100 | 0.0059 | 0.0108 | 0.6953 | 0.4537 | 35.8779 | 512.0000 | 0.0058 |
| Sequence | 2 | 8 | 0.6047 | 0.7209 | 0.0100 | 0.0103 | 16.7410 | 512.0000 | 0.6041 |
| Sequence | 2 | 16 | 0.2212 | 0.3630 | 0.0822 | 0.0524 | 24.0505 | 512.0000 | 0.2180 |
| Sequence | 2 | 32 | 0.0319 | 0.0866 | 0.4195 | 0.1747 | 33.4002 | 512.0000 | 0.0318 |
| Sequence | 2 | 64 | 0.0083 | 0.0133 | 0.6395 | 0.3945 | 36.0315 | 512.0000 | 0.0078 |
| Sequence | 2 | 100 | 0.0047 | 0.0099 | 0.6837 | 0.4269 | 36.3305 | 512.0000 | 0.0043 |
| Separate | 1 | 8 | 0.7109 | 0.8206 | 0.0028 | 0.0045 | 15.4702 | 512.0000 | 0.7120 |
| Separate | 1 | 16 | 0.3021 | 0.4690 | 0.0426 | 0.0366 | 22.2123 | 512.0000 | 0.2987 |
| Separate | 1 | 32 | 0.0470 | 0.1116 | 0.3658 | 0.1345 | 32.7501 | 512.0000 | 0.0463 |
| Separate | 1 | 64 | 0.0045 | 0.0160 | 0.6478 | 0.3923 | 36.0454 | 512.0000 | 0.0047 |
| Separate | 1 | 100 | 0.0037 | 0.0117 | 0.7067 | 0.4451 | 36.0841 | 512.0000 | 0.0040 |
| Separate | 2 | 8 | 0.7162 | 0.8082 | 0.0019 | 0.0023 | 15.3363 | 512.0000 | 0.7157 |
| Separate | 2 | 16 | 0.2931 | 0.4435 | 0.0424 | 0.0257 | 22.1729 | 512.0000 | 0.2935 |
| Separate | 2 | 32 | 0.0431 | 0.1126 | 0.3620 | 0.1315 | 32.7068 | 512.0000 | 0.0414 |
| Separate | 2 | 64 | 0.0068 | 0.0160 | 0.6187 | 0.3634 | 35.9321 | 512.0000 | 0.0066 |
| Separate | 2 | 100 | 0.0052 | 0.0125 | 0.6632 | 0.4076 | 36.2080 | 512.0000 | 0.0050 |

### Food at matched final exposures

| Model | Seed | 8 | 16 | 32 | 64 | 100 |
|---|---|---|---|---|---|---|
| Mixed | 1 | 0.6621 | 0.2363 | 0.0347 | 0.0034 | 0.0039 |
| Mixed | 2 | 0.7427 | 0.3267 | 0.0430 | 0.0044 | 0.0054 |
| Sequence | 1 | 0.7280 | 0.3110 | 0.0474 | 0.0059 | 0.0083 |
| Sequence | 2 | 0.7300 | 0.3125 | 0.0459 | 0.0063 | 0.0059 |
| Separate | 1 | 0.7456 | 0.3506 | 0.0581 | 0.0029 | 0.0024 |
| Separate | 2 | 0.7314 | 0.3115 | 0.0439 | 0.0083 | 0.0063 |

### Court over six saves

| Model | Seed | Tick | ball | paddle | lost | second_lost | rmse | n |
|---|---|---|---|---|---|---|---|---|
| Mixed | 1 | 8 | 0.9028 | 0.9964 | 0.0735 | 0.0000 | 6.0431 | 251.2500 |
| Mixed | 1 | 16 | 0.8097 | 0.9642 | 0.0901 | 0.0122 | 7.6685 | 252.5000 |
| Mixed | 1 | 32 | 0.5226 | 0.8651 | 0.1290 | 0.0368 | 10.1847 | 251.2500 |
| Mixed | 1 | 64 | 0.1906 | 0.5107 | 0.3059 | 0.1138 | 13.7716 | 249.2500 |
| Mixed | 1 | 100 | 0.0801 | 0.2910 | 0.5237 | 0.2373 | 16.4160 | 249.7500 |
| Mixed | 2 | 8 | 0.8975 | 0.9938 | 0.0806 | 0.0000 | 5.9431 | 251.2500 |
| Mixed | 2 | 16 | 0.8036 | 0.9645 | 0.0949 | 0.0112 | 7.5759 | 252.5000 |
| Mixed | 2 | 32 | 0.5318 | 0.8734 | 0.1354 | 0.0319 | 10.1482 | 251.2500 |
| Mixed | 2 | 64 | 0.2071 | 0.5181 | 0.2986 | 0.1030 | 14.1593 | 249.2500 |
| Mixed | 2 | 100 | 0.0929 | 0.2900 | 0.5194 | 0.2472 | 17.0822 | 249.7500 |
| Sequence | 1 | 8 | 0.0007 | 0.0000 | 0.9652 | 1.0000 | 36.7116 | 251.2500 |
| Sequence | 1 | 16 | 0.0000 | 0.0000 | 0.9990 | 1.0000 | 32.5466 | 252.5000 |
| Sequence | 1 | 32 | 0.0000 | 0.0000 | 0.9993 | 1.0000 | 31.5802 | 251.2500 |
| Sequence | 1 | 64 | 0.0000 | 0.0000 | 0.9993 | 1.0000 | 31.5859 | 249.2500 |
| Sequence | 1 | 100 | 0.0002 | 0.0002 | 0.9992 | 0.9998 | 31.8633 | 249.7500 |
| Sequence | 2 | 8 | 0.0000 | 0.0000 | 0.9689 | 1.0000 | 29.5401 | 251.2500 |
| Sequence | 2 | 16 | 0.0000 | 0.0000 | 0.9967 | 1.0000 | 28.2447 | 252.5000 |
| Sequence | 2 | 32 | 0.0002 | 0.0000 | 0.9935 | 1.0000 | 27.2454 | 251.2500 |
| Sequence | 2 | 64 | 0.0005 | 0.0000 | 0.9886 | 1.0000 | 27.6538 | 249.2500 |
| Sequence | 2 | 100 | 0.0002 | 0.0000 | 0.9865 | 1.0000 | 27.8626 | 249.7500 |
| Separate | 1 | 8 | 0.9272 | 0.9951 | 0.0569 | 0.0000 | 5.7019 | 251.2500 |
| Separate | 1 | 16 | 0.8416 | 0.9647 | 0.0635 | 0.0078 | 7.4652 | 252.5000 |
| Separate | 1 | 32 | 0.5571 | 0.8664 | 0.1063 | 0.0234 | 10.1418 | 251.2500 |
| Separate | 1 | 64 | 0.2275 | 0.5106 | 0.2752 | 0.0965 | 13.8601 | 249.2500 |
| Separate | 1 | 100 | 0.1082 | 0.2979 | 0.4781 | 0.2210 | 16.6128 | 249.7500 |
| Separate | 2 | 8 | 0.8900 | 0.9907 | 0.0796 | 0.0000 | 6.1040 | 251.2500 |
| Separate | 2 | 16 | 0.7652 | 0.9582 | 0.0929 | 0.0135 | 7.9232 | 252.5000 |
| Separate | 2 | 32 | 0.4561 | 0.8148 | 0.1449 | 0.0422 | 10.5032 | 251.2500 |
| Separate | 2 | 64 | 0.1650 | 0.4521 | 0.3625 | 0.1497 | 13.9320 | 249.2500 |
| Separate | 2 | 100 | 0.0684 | 0.2480 | 0.5787 | 0.3096 | 16.4910 | 249.7500 |

### Ball at matched final exposures

| Model | Seed | 8 | 16 | 32 | 64 | 100 |
|---|---|---|---|---|---|---|
| Mixed | 1 | 0.9284 | 0.8455 | 0.5992 | 0.2537 | 0.1032 |
| Mixed | 2 | 0.9175 | 0.8337 | 0.5751 | 0.2046 | 0.0910 |
| Sequence | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| Sequence | 2 | 0.0000 | 0.0000 | 0.0000 | 0.0030 | 0.0010 |
| Separate | 1 | 0.9373 | 0.8772 | 0.6278 | 0.2697 | 0.1230 |
| Separate | 2 | 0.9253 | 0.8505 | 0.5991 | 0.2668 | 0.1259 |

### Ball positions before and after switching to discs

| Seed | Tick | Before at 120k | 140k–240k mean | After at 240k | 240k minus 120k |
|---|---|---|---|---|---|
| 1 | 8 | 0.9373 | 0.0007 | 0.0000 | -0.9373 |
| 1 | 16 | 0.8772 | 0.0000 | 0.0000 | -0.8772 |
| 1 | 32 | 0.6278 | 0.0000 | 0.0000 | -0.6278 |
| 1 | 64 | 0.2697 | 0.0000 | 0.0000 | -0.2697 |
| 1 | 100 | 0.1230 | 0.0002 | 0.0010 | -0.1220 |
| 2 | 8 | 0.9253 | 0.0000 | 0.0000 | -0.9253 |
| 2 | 16 | 0.8505 | 0.0000 | 0.0000 | -0.8505 |
| 2 | 32 | 0.5991 | 0.0002 | 0.0000 | -0.5991 |
| 2 | 64 | 0.2668 | 0.0005 | 0.0030 | -0.2638 |
| 2 | 100 | 0.1259 | 0.0002 | 0.0010 | -0.1249 |

## Verification

We checked the order of the two input streams, initial weights, replay and training ticks by seed. An independent reading covered the implementation and the report. The project scoring checks recounted 288 exam records and 14 paired comparisons. For both ball horizons, the loss after switching and the advantage of alternating over sequential training held up to all six checkpoint omissions.

Each exam contributes 256 starts, the last 24 observed frames and a forecast of 100 frames using predicted grids. The four exams use seeds 1001 and 3001–3003. We count two food discs per start, and only active, whole balls. At +8 and +16 that gives 1,005 and 1,010 eligible balls across the four recordings. Missed detections count as misses. We give each exam the same weight, then average over the specified saves per training seed. The rule requires a gap of at least three percentage points on both seeds in the same three or more exams. These are exploratory runs. The final exam stays closed.

## Next

Keep alternating when both worlds are available. If training must move on to a new world, test how much replay of the first is needed to retain its forecasts. Include the reverse order before generalizing the result.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00170/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j2 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. Use vm-00159 Four for the separate disc model and vm-00154 for the disc exam fingerprints.
3. Run `make tables` and `make check` to summarize and recount the measurements.
4. Run `make media` to reproduce the figures and both videos.

The archive includes the source snapshots, checksums, logs, weights and both movies `videos/court.mp4` and `videos/discs.mp4`. Only the small report figures are in Git.
