# vm-00440 · Does a solid command square protect the board?

**Complete · 2026-12-25.** Source `exp/vm-00440` · [Plan](../tasks/00455-command-texture.md) · [Reproduce](Makefile)

**Starting with a solid command bought a few extra passes. The model soon drew speckles back into the square.** At pass 1,000 the solid start preserved 7 fewer clean boards and 24 more noisy boards than the usual speckled command. We had required a gain of at least 40 in both conditions. All commands stayed readable throughout, even as board objects disappeared.

[Compare the three displays](/home/user/data/research/visual-motor-agent/exp_00440/comparison.html) · [Watch the feedback test](/home/user/data/research/visual-motor-agent/exp_00440/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00440/summary.json)

![The solid Up square develops speckles. By pass 50 its cursor is gone. Only the unlit version keeps the cursor at pass 1,000.](images/accuracy.png)

The viewer opens on layout 37, zero obstacles, frame 1, clean start. Compare **Input**, **Pass 1**, **Pass 50** and **Pass 1,000**. The enlarged tiles show the Up square and the cursor below it. The first cursor error on this layout occurred at pass 37 with Uniform and 53 with Speckled. On this particular board the solid start lost the cursor earlier.

## What survived?

We froze the [40k board encoder and decoder](../00439-many-obstacles/README.md). Each condition used the same 792 layouts, including 0 through 10 obstacles. A correct board requires all objects in the right places in all four frames. Each cell is classified by its nearest sharp game template, with ties counted as errors. We tracked command readability separately.

| Initial command | Clean at 1,000 | Clean throughout | σ 25 at 1,000 | σ 25 throughout |
|---|---:|---:|---:|---:|
| Off | 792 (100%) | 792 | 792 (100%) | 792 |
| Uniform | 462 (58.3%) | 460 | 445 (56.2%) | 438 |
| Speckled | 469 (59.2%) | 459 | 421 (53.2%) | 413 |

Uniform passed the command and uninterrupted-count checks but missed the planned five-percentage-point improvement in final board accuracy. Only Off met the separate 99% board retention criterion. The brightest square identified every lit command at every pass and stayed above the activation threshold. No unlit strip falsely activated.

The small net difference hides changes in *which* boards survived. With clean inputs, 370 layouts were correct in both lit versions, 92 only with Uniform, 99 only with Speckled and 231 with neither. At σ 25 the corresponding counts were 353, 92, 68 and 279.

| Pass | Uniform clean | Speckled clean | Uniform σ 25 | Speckled σ 25 |
|---:|---:|---:|---:|---:|
| 1 | 792 | 792 | 792 | 792 |
| 2 | 792 | 792 | 792 | 792 |
| 5 | 792 | 788 | 792 | 791 |
| 10 | 764 | 730 | 734 | 683 |
| 50 | 586 | 552 | 524 | 512 |
| 100 | 534 | 503 | 497 | 463 |
| 1,000 | 462 | 469 | 445 | 421 |

The first failure anywhere appeared at pass 5 for Speckled in both conditions. Uniform delayed it to pass 9 on clean starts and pass 6 on noisy starts. At ten passes Uniform still had 34 additional clean boards and 51 additional noisy boards correct. The early advantage did not predict the final result.

## How quickly did the texture return?

For clean starts, spatial spread is the standard deviation of brightness within the active 8×8 square, measured in each frame and averaged over all frames and clips. Frame change is the average absolute difference at corresponding pixels between successive frames **within** the four-frame clip. Both are in gray levels.

| Pass | Uniform spread | Speckled spread | Uniform frame change | Speckled frame change |
|---:|---:|---:|---:|---:|
| Input | 0.0 | 76.6 | 0.0 | 66.8 |
| 1 | 7.7 | 40.5 | 8.6 | 32.2 |
| 2 | 20.4 | 44.1 | 17.0 | 35.9 |
| 5 | 48.0 | 52.9 | 39.8 | 45.2 |
| 10 | 56.4 | 58.3 | 49.1 | 51.1 |
| 1,000 | 64.1 | 64.3 | 57.4 | 57.4 |

The initially solid square also brightened from 181 to 212.4 on the first pass. By pass 1,000 its mean was 187.2, close to 187.0 for Speckled. The two starts produced similar average variation after ten passes, even with no added noise. This is consistent with the model learning to reconstruct the changing command pattern it saw in training. The experiment cannot determine whether that returning texture causes board drift or whether the lit signal alone is enough.

## Correct boards at pass 1,000 by obstacle count

Each cell covers 72 layouts. Off kept all 72 at every count. In the clean comparison Uniform lost ground with zero to four obstacles and gained ground with five to ten. These groups reuse the same base positions with more obstacles added, so they are correlated.

| Obstacles | Uniform clean | Speckled clean | Uniform σ 25 | Speckled σ 25 |
|---:|---:|---:|---:|---:|
| 0 | 58 | 59 | 57 | 56 |
| 1 | 50 | 57 | 53 | 52 |
| 2 | 46 | 56 | 49 | 49 |
| 3 | 45 | 52 | 46 | 45 |
| 4 | 38 | 46 | 41 | 38 |
| 5 | 44 | 40 | 38 | 36 |
| 6 | 41 | 35 | 35 | 31 |
| 7 | 37 | 32 | 34 | 30 |
| 8 | 37 | 32 | 35 | 30 |
| 9 | 32 | 30 | 28 | 27 |
| 10 | 34 | 30 | 29 | 27 |

## Method and limits

- We used the same 60 distinct cursor–target pairs and 12 overlaps as vm-00439, with one assigned command per base position. Off left all five squares dark at 48. Speckled lit 48 of 64 pixels at 225 in a different pattern each frame, leaving 16 at 48. Uniform used 181 throughout the assigned square, the closest 8-bit value to the speckled mean of 180.75. The model had trained on Off and Speckled.
- The three versions shared the old lit group's exact noise field before rounding and clipping. This changes the noisy Off inputs from vm-00439. Each of 1,000 passes, including the first, ran the encoder and decoder once. After the initial input every pass received the four previous output frames rounded to 8-bit pixels. Nothing refreshed the command, added noise or corrected the board.
- This is a test of repeated image reconstruction with one frozen checkpoint and a fixed set of probes. It changes spatial and temporal variation together. No learning, Transformer prediction or game action occurred. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm440-copy` from this directory with a fresh output path and the vm-00439 archive. The verifier checked all six inputs, 42 saved reconstructions per layout, histories, texture and paired counts. It matched all overlapping saved images and traces for clean Off and both Speckled cases to vm-00439. In 264 sampled CPU reconstructions the largest difference from GPU was one gray level.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00440/tag-verification.log) passed 93 tests, the visual audits and CPU checks. It regenerated the scores, still image, interactive viewer and video byte for byte. A separate clean replay of the same evaluation code reproduced all 4,752,000 pass records and all saved reconstructions byte for byte.

## Next

After each pass, replace the pixels in each command square with that square's own mean before feeding it back. Compare against ordinary feedback using the same starting images. This would remove spatial texture repeatedly while letting the model choose each square's brightness and the command. Score the raw output before the replacement. If the board still drifts, compare with clearing the strip after the first reconstruction to isolate the effect of a persistent command.
