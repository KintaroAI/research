# vm-00248 · How long does the relearning advantage last?

**Complete · 2026-12-21.** Source `exp/vm-00248` · [Plan](../tasks/00263-long-gap.md) · [Model and schedule](../dev/trace_train.py) · [Forecasts](../dev/cross_eval.py) · [Scores](../dev/trace_scores.py) · [Audit](../dev/trace_check.py) · [Makefile](Makefile)

**After a million ticks away from Discs, the predictor needed more practice to show a clear relearning advantage.** It placed only 4 of 2,048 food targets correctly before returning. After 2,000 ticks back it scored 4.49%, below the planned threshold for a strong advantage. By 6,000 ticks it reached 29.25%. The two predictors with no previous Discs training reached 4.49% and 1.07% at that point.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00248/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00248/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00248/summary.json)

![Fixed open examples showing letter shifts at +7 and Discs at +8](images/forecast.png)

## Comparison

We extended the [vm-00241](../00241-discs/README.md) predictor at tick 1,200,000. It had already spent 240k ticks away from Discs. We continued with its original optimizer and 1,520 fresh episodes of A, adding 760k ticks and 712,880 updates. At tick 1,960,000 the absence totaled one million ticks. All branches used the RTX 3090.

At absences of 500k, 750k and 1M, we copied the predictor into independent branches, cleared AdamW state and trained each on the same 6,000 new Discs frames from [vm-00242](../00242-recall/README.md). Each branch made 5,628 updates. No Discs data or branch updates entered the main continuation. The 240k reference is the Experienced return in vm-00242. Letters and Fresh are its fixed controls. Letters practiced A and substitution for 1.2M ticks. Fresh had no prior predictor training. Both share the frozen visual system.

At 2k back, the 1M branch must beat each control by ten points both in food accuracy and gain over its own starting score to count as a retained relearning advantage. Separately we call a fall of ten points in 2k accuracy from the 240k reference substantial. These controls do not match the additional A experience.

## Results

![Discs scores during the absence and after brief return training on independent copies](images/return.png)

| Absence or control | Start % | 500 back % | 1k back % | 2k back % | 6k back % | 2k gain, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 240k | 8.59 | 43.31 | 45.26 | 48.97 | 49.46 | 40.38 |
| 500k | 0.44 | 11.57 | 27.54 | 37.84 | 44.19 | 37.40 |
| 750k | 0.20 | 2.64 | 4.25 | 21.97 | 38.53 | 21.78 |
| 1M | 0.20 | 1.56 | 1.56 | 4.49 | 29.25 | 4.30 |
| Letters | 0.83 | 0.63 | 0.88 | 1.46 | 4.49 | 0.63 |
| Fresh | 1.03 | 1.03 | 1.07 | 1.07 | 1.07 | 0.05 |

The table shows food accuracy at +8. The gain uses the score immediately before each branch returned to Discs.

The 750k and 1M copies started with the same score of 0.20% yet reached 21.97% and 4.49% respectively after 2k ticks back. Only the shorter of these two absences passed the planned test. For the million-tick copy the 2k score beat Letters and Fresh by 3.03 and 3.42 points. Its gain exceeded theirs by 3.66 and 4.25 points. Each margin fell below ten. Accuracy at 2k was 44.48 points lower than after the 240k gap, well beyond the ten-point threshold for a substantial decline.

The later measurement changes what we can say about forgetting. At 6k the million-tick copy had a 24.76-point lead over Letters and a 28.17-point lead over Fresh. That suggests some benefit of past experience was still available. The 6k observation is secondary and the controls had different training histories, so we cannot attribute the entire advantage to previous Discs practice.

## Reading the forecasts

A single six-layer Transformer observes 24 grayscale frames of 64 × 64 pixels and predicts the next eight jointly. The [shared visual weights](../00222-duration/README.md) stay frozen. All training used the newest complete 32-frame window, one AdamW update at 0.00003 with zero weight decay on latent plus pixel mean squared error. Each 500-tick episode starts with a clean observation window and gives 469 updates. The predictor received no world labels.

On the four open recordings (1001, 3001, 3002 and 3003), the [motion reader](../dev/cross_discs.py) tests food and poison positions at +8. A hit is a positive template match within two pixels. Undetected means no positive match within eight pixels per axis of the true center. Each kind has 2,048 targets, 512 per recording. The hits column counts food targets. A shifts all 16 letters one place to the right in reading order every seven ticks. We measure exact letters at +7 across 128 grids and seven ages, giving 14,336 cells. Clear hits also require pixel RMSE within 20% of ink-to-paper contrast. The pages column counts fully correct grids out of 896. Ages of one grid are correlated. The final exam remains closed.

Main ticks here count total time without Discs. Return ticks count only practice since copying the named predictor.

| Arm and ticks | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main 240,000 | 8.59 | 176 | 500 | 21.97 | 225 | 89.49 | 87.05 | 765 |
| Main 360,000 | 1.27 | 26 | 1277 | 4.83 | 563 | 89.66 | 87.13 | 768 |
| Main 500,000 | 0.44 | 9 | 1481 | 1.46 | 1069 | 89.27 | 86.96 | 767 |
| Main 625,000 | 0.44 | 9 | 1593 | 0.98 | 1321 | 89.01 | 86.85 | 767 |
| Main 750,000 | 0.20 | 4 | 1542 | 0.88 | 1384 | 89.81 | 87.21 | 768 |
| Main 875,000 | 0.29 | 6 | 1686 | 0.44 | 1455 | 89.51 | 87.14 | 768 |
| Main 1,000,000 | 0.20 | 4 | 1734 | 0.34 | 1552 | 89.86 | 87.14 | 768 |
| Back500 0 | 0.44 | 9 | 1481 | 1.46 | 1069 | 89.27 | 86.96 | 767 |
| Back500 500 | 11.57 | 237 | 277 | 27.73 | 251 | 88.77 | 86.41 | 761 |
| Back500 1,000 | 27.54 | 564 | 126 | 33.15 | 179 | 88.66 | 86.22 | 760 |
| Back500 2,000 | 37.84 | 775 | 153 | 42.72 | 225 | 88.81 | 86.02 | 751 |
| Back500 6,000 | 44.19 | 905 | 51 | 50.39 | 97 | 88.16 | 84.14 | 711 |
| Back750 0 | 0.20 | 4 | 1542 | 0.88 | 1384 | 89.81 | 87.21 | 768 |
| Back750 500 | 2.64 | 54 | 621 | 13.92 | 388 | 88.95 | 86.31 | 765 |
| Back750 1,000 | 4.25 | 87 | 354 | 19.63 | 226 | 89.25 | 86.23 | 762 |
| Back750 2,000 | 21.97 | 450 | 396 | 31.01 | 336 | 89.68 | 86.31 | 761 |
| Back750 6,000 | 38.53 | 789 | 80 | 43.85 | 145 | 87.96 | 81.98 | 637 |
| Back1000 0 | 0.20 | 4 | 1734 | 0.34 | 1552 | 89.86 | 87.14 | 768 |
| Back1000 500 | 1.56 | 32 | 859 | 8.06 | 587 | 88.14 | 85.97 | 765 |
| Back1000 1,000 | 1.56 | 32 | 398 | 11.08 | 206 | 88.23 | 85.48 | 758 |
| Back1000 2,000 | 4.49 | 92 | 975 | 21.29 | 412 | 88.49 | 85.58 | 756 |
| Back1000 6,000 | 29.25 | 599 | 196 | 38.04 | 217 | 86.82 | 80.71 | 585 |

During the absence, letter accuracy stayed above 89% at every recorded checkpoint from 240k through 1M. By the end, the reader could find no nearby positive match for 1,734 of the 2,048 food targets. After 6k ticks back, 196 had no nearby match and the reader located 599 within two pixels. An exploratory comparison by recording and frame using the [food reader](../dev/cross_retention.py) showed that 485 of those 599 targets had also been correct before the original absence. None of the four hits immediately before this return had been correct before the absence. Some examples may be intrinsically easier than others, so overlap alone cannot show memory of particular frames.

This recovery came with a cost on letters. Exact letter accuracy went from 89.86% to 86.82% and fully correct grids fell from 768 to 585 out of 896.

## Reproduction

From this experiment directory use the project’s CPU and GPU Python environments. The Makefile points to the archived parent results. Use a fresh output directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
../dev/venv/bin/python -B ../dev/trace_plot.py --out "$OUT"
```

The independent CPU audit checks predictor sources and scores, reconstructs relevant inputs, replays sampled predictions and recounts all saved forecasts. This is an exploratory result from one seed.

A clean export of `exp/vm-00248` matched the recorded source and configuration hashes and passed all 153 tests. We audited the stored 760k continuation and repeated all three 6k return branches, reproducing all their checkpoints and training traces byte for byte. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Repeat the 750k and 1M comparison on additional seeds. Give a letters-only control the same extra letter practice and measure the time to reach a fixed food score. Compare the ordinary predictor with [fast and slow weights](../00247-consolidate/README.md) and lower-rate AdamW over the same interval.
