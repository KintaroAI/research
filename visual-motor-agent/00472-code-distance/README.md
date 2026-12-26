# 00472 · Does visual distance indicate route progress?

**Complete · 2026-12-26.** Source `exp/vm-00472` · [Plan](../tasks/00487-code-distance.md) · [Reproduce](Makefile)

**Raw code distance is a weak guide to navigation.** Even with perfect knowledge of each legal successor, picking the one closest to the goal code gave 55.7% optimal choices. Simply counting horizontal and vertical squares gave 67.3%. When every shortest route began by moving away from the goal, the encoder score fell below random legal choice.

[Inspect the moves](/home/user/data/research/visual-motor-agent/exp_00472/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00472/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00472/summary.json)

![Goal distance on real neighboring boards](images/accuracy.png)

| Score minimized | 6,540 choices | 4,465 over four moves away | 925 required detours | Mean rank correlation |
| --- | ---: | ---: | ---: | ---: |
| Uniform legal move | 47.7% | 48.5% | 42.6% | — |
| Manhattan distance | 67.3% | 54.8% | 0% | 0.528 |
| Euclidean code distance | 55.7% | 49.9% | 39.7% | 0.099 |
| Cosine distance | 55.6% | 49.6% | 38.8% | 0.099 |
| True route length | 100% | 100% | 100% | 1.000 |

We enumerated 7,962 reachable cursor positions across the 288 open layouts. We repeated a neutral board four times and ran it through the frozen [vm451 encoder](../00451-paired-vision-tuning/README.md). A reference goal code uses the same walls and target with the cursor already on it. Spearman correlations compare scores to shortest distance within each layout, excluding the goal and averaging across layouts. No learning or closed exam was involved.

A choice requires both a shortest step and a worse legal alternative. Tied minima split credit uniformly. Required detours have a legal move toward the target by grid distance, yet every optimal step increases that distance. This explains the Manhattan score of zero by construction. The groups overlap. The simulator supplied real neighbors to isolate the score. These percentages describe individual decisions, not games won. The primary Euclidean score failed both the overall Manhattan comparison and the required-detour comparison against uniform choice. A learned readout could still recover useful information.

## A decoder caveat

All 7,674 off-goal boards reconstructed correctly in the first output frame. On all 288 goal boards that frame lost the cursor. A [supplementary check](/home/user/data/research/visual-motor-agent/exp_00472/slots.json) of the same saved codes showed the first two frames lost it and the last two recovered it in every case. All four were exact off-goal. The distance test uses codes directly. For static-board dynamics use the last output for diagnostic rendering and verify the reconstruction ceiling before scoring forecasts.

[Analysis](../dev/navprobe.py) · [Independent verification](../dev/navprobe_verify.py) · [Configuration](/home/user/data/research/visual-motor-agent/exp_00472/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00472/SHA256RESULT). Run `make test run OUT=/tmp/vm472-copy` with vm451 available. The CPU verifier checks the state set, transitions, scores, first-frame reconstructions and 192 sample encodings. The repeated-board convention isolates the encoder from the usual moving history.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00472/tag-verification.log) passed 76 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Train a small action-conditioned predictor on frozen codes from separate layouts. Feed the predicted code directly into the next step, with decoding used only to measure and show the result. Later, learn a route cost and compare it to these same neighbor choices.
