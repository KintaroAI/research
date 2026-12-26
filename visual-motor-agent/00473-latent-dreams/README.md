# 00473 · How long can the model dream entirely in code space?

**Complete · 2026-12-26.** Source `exp/vm-00473` · [Plan](../tasks/00488-latent-dreams.md) · [Reproduce](Makefile)

**The small action predictor kept 860 of 864 dreams correct for all 32 moves.** It got every board right through eight moves. No board pixels were fed back once a dream began. These are scripted directions on static mazes, with no click, reward, random reset or policy learning.

[Explore three matched scripts](/home/user/data/research/visual-motor-agent/exp_00473/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00473/videos/forecast.mp4) · [Full counts](/home/user/data/research/visual-motor-agent/exp_00473/summary.json)

![Intact dreams at five horizons](images/accuracy.png)

## How long did the imagined board stay correct?

Each entry counts intact sequences out of 288 for the new model followed by the [vm469 teacher at 12k](../00469-dream-reliability/README.md). The scripts and mazes match. The earlier Transformer used paired frames and restored the light strip between forecasts. Our new network specializes in movements from a single board and receives the direction explicitly. It also trained on a different distribution of examples. This comparison cannot isolate the effect of skipping image feedback.

| Moves | Legal walk | Eight wall attempts over 32 steps | Uniform directions |
| --- | ---: | ---: | ---: |
| 1 | 288 / 286 | 288 / 286 | 288 / 276 |
| 4 | 288 / 286 | 288 / 281 | 288 / 274 |
| 8 | 288 / 285 | 288 / 274 | 288 / 265 |
| 16 | 287 / 216 | 288 / 235 | 288 / 250 |
| 32 | 286 / 138 | 287 / 164 | 287 / 214 |

An intact sequence matches the simulator's cursor, target and all walls on every board. Scoring only the last board gave the same counts for the new model except for 288 at random step 32. In maze 13 the random dream showed extra cursors at steps 23–27, then recovered. All three scripts failed on maze 13 and the walk also failed on maze 108. The examples show one maze near the median intact length, so the viewer illustrates typical behavior. The full arrays preserve failures.

## One move from every reachable position

We tested all four directions from each of 7,962 reachable positions, including positions on the target. All 19,572 movements, 6,496 internal wall attempts and 5,780 edge stops gave correct boards. Copying the start would solve only the 12,276 stationary cases. Keeping the original board throughout a dream would preserve just 39 random sequences through four moves and none through 32. The new model met the 90% intact criteria at four and 16 moves in every script.

## How the model learned

[Training code](../dev/navlatent.py) uses a 397,216-parameter residual convolutional network. A frozen [vm451 encoder](../00451-paired-vision-tuning/README.md) turns one unlit board repeated four times into a 64 × 4 × 4 code. After concatenating a four-way direction, the network predicts a change to that code. Four predictions are chained during training. Each target is the frozen code of a simulated training state. The loss averages code errors over the four depths and scales them by the mean squared one-step change on the training split. There is no image loss or decoder in this loop.

We sampled from all reachable positions of the first 1,024 [vm465 layouts](../00465-long-mentor/README.md) with uniform directions. One seed, 4,000 updates of 192 sequences. No training wall layout occurs among the open probes. The decoder's fourth frame, chosen from [vm472](../00472-code-distance/README.md), read all 7,962 true codes correctly. Forecasts are decoded for inspection only. Exact refers to board contents, not identical grayscale values. The closed exam stayed sealed.

[Independent verification](../dev/navlatent_verify.py) checks the split, transitions, ceiling, saved scores, 256 one-step predictions and 48 complete CPU trajectories. The sampled pixels differed by at most one gray level. Run `make test run OUT=/tmp/vm473-copy` with vm451, vm465 and vm469 available. [Settings](/home/user/data/research/visual-motor-agent/exp_00473/config.json) · [Weights](/home/user/data/research/visual-motor-agent/exp_00473/model.pt) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00473/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00473/tag-verification.log) passed 83 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Use the frozen encoder to learn a separate estimate of remaining movements on training boards. Check it on real neighboring states before asking it to judge a dream.
