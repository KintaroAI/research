# vm-00319 · Can Breakout join three worlds in three slots?

**Complete · 2026-12-22.** Source `exp/vm-00319` · [Plan](../tasks/00334-breakout.md) · [Stream](../dev/fourth_inputs.py) · [Router](../dev/fourth_route.py) · [Training](../dev/fourth_train.py) · [Scores](../dev/fourth_eval.py) · [Checks](../dev/fourth_check.py) · [Makefile](Makefile)

**Breakout took over D’s slot. The model learned to predict the paddle but failed to locate the ball.** At 48k it placed 771 of 1,024 paddles and zero of 1,005 balls within two pixels of their true positions eight frames ahead. Accuracy on the old letter rule D fell from 88.05% to 6.70%. Forcing its original slot gave only 2.92%. A and Discs remained close to their starting scores.

[Watch the slot change, predictions and old skills](/home/user/data/research/visual-motor-agent/exp_00319/videos/forecast.mp4) · [Read the counts and scores](/home/user/data/research/visual-motor-agent/exp_00319/summary.json)

![Accuracy across checkpoints, slot use and an example Breakout prediction](images/accuracy.png)

## A fresh continuation from the same model

We asked whether the [31-tick pause](../00317-absence/README.md) protects an older rule when a very different fourth world arrives. The [letter pilot](../00318-competition/README.md) used another substitution. This comparison independently resumed vm-00317 Steady at tick 240,000, before either fourth world. It then watched 48,000 frames of the existing [scripted court](../dev/configs/W1_breakout.json) from seed 334. The [frozen vision model](../00222-duration/README.md) had already seen Breakout. The test concerns the continual learner.

One shared Transformer has 2,683,392 frozen values and three sets of 15,808 adjustable values. We retained all three sets, their AdamW moments and clocks, accumulated visual keys and familiarity counts, plus the preceding 31 frames and writer choices. On each tick the proposed slot can train once on the most recent 24 inputs and eight observed targets if the last 32 choices agree. The learning rate stayed at 0.00030. No replay, game state, world label, switch cue or test outcome entered learning.

## Forgetting started while retrieval was still correct

* **Tick 1.** The first example contained 31 Discs frames and one court frame. Its frozen prediction error was 0.03231, below the [0.03411 threshold](../00300-envelope/README.md). Slot three still matched the preceding writer choices, so Discs received one mixed update.
* **Ticks 2–32.** The writer changed to slot two. The pause skipped these 31 updates. Every error from tick 2 onward exceeded the threshold. Only slot two had a majority of unfamiliar observations, so it was the only eligible writer.
* **Ticks 33–48,000.** All 47,968 remaining updates reached slot two. Slot one stayed unchanged. At tick 500, after just 468 updates to slot two, correct D letters had fallen from 12,623 to 8,879 of 14,336. Visual lookup still chose that slot for every D history.

By 12k, only 1,627 D letters were correct despite all 896 histories still selecting slot two. By 24k every D history had switched to slot one, the spatial shift rule A. The final 6.70% D comes from this fallback. Directly testing slot two gave only 418 correct D letters. Choosing a slot by prediction error on the final eight already visible frames gave 3.63% D. This is evidence of a change in the stored skill as well as a later change in retrieval.

## What Breakout learned

Initially visual lookup selected slot three for all 1,024 court histories. At 6k it still did so, giving 1.86% paddle accuracy. Slot two already got 708 paddles right (69.14%) when forced. Choosing by observed error found slot two on all court histories at that reading. Visual lookup caught up at 12k with 1,018 of 1,024 routed to slot two and used it exclusively from 24k onward.

At 48k the paddle reached **75.29%**, compared with 26.66% for copying the last observed frame. The ball did worse than copying. The detector found no ball in 978 of 1,005 eligible predictions and found it too far away in the remaining 27. Even the best visual checkpoint had just one hit. All three forced slots scored zero ball hits at 48k. Copying scored six. The reader located every eligible ball and paddle when given the actual future frames. These measurements leave open why the model loses the small moving object.

## Open scores

A and D measure decoded letters at +7. Joint requires both answers on 13,349 conflicting positions. Food and poison score 2,048 targets each at +8. Motion hits require a predicted center within two pixels. Ball and paddle misses count absent detections, excluding detections at the wrong position. The 19 court cases without an eligible ball at +8 are excluded from the ball denominator. Fixed D always uses slot two. All other columns use visual lookup.

| Ticks | A % | Joint % | D % | Fixed D % | Food % | Poison % | Ball hits | Ball misses | Paddle % | Paddle misses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86.96 | 84.75 | 88.05 | 88.05 | 60.84 | 66.06 | 0 | 1,001 | 1.86 | 987 |
| 500 | 86.96 | 60.21 | 61.93 | 61.93 | 60.94 | 66.02 | 0 | 1,001 | 1.86 | 988 |
| 3,000 | 87.14 | 27.40 | 28.86 | 28.86 | 60.94 | 66.02 | 0 | 1,001 | 1.86 | 988 |
| 6,000 | 87.42 | 18.99 | 20.51 | 20.51 | 60.94 | 66.02 | 0 | 1,001 | 1.86 | 988 |
| 12,000 | 87.60 | 10.11 | 11.35 | 11.35 | 60.94 | 66.02 | 0 | 949 | 77.25 | 29 |
| 24,000 | 87.92 | 0.13 | 6.70 | 4.18 | 60.94 | 66.02 | 0 | 949 | 75.78 | 28 |
| 28,000 | 87.92 | 0.13 | 6.70 | 3.91 | 60.94 | 66.02 | 1 | 941 | 76.46 | 21 |
| 32,000 | 87.92 | 0.13 | 6.70 | 3.67 | 60.94 | 66.02 | 1 | 941 | 76.95 | 21 |
| 36,000 | 87.92 | 0.13 | 6.70 | 2.73 | 60.94 | 66.02 | 0 | 956 | 79.98 | 14 |
| 40,000 | 87.92 | 0.13 | 6.70 | 3.36 | 60.94 | 66.02 | 0 | 953 | 79.79 | 14 |
| 44,000 | 87.92 | 0.13 | 6.70 | 3.01 | 60.94 | 66.02 | 0 | 933 | 73.24 | 25 |
| 48,000 | 87.92 | 0.13 | 6.70 | 2.92 | 60.94 | 66.02 | 0 | 978 | 75.29 | 14 |

Every reading from 24k through 48k failed both tests. The ball had to beat opening and copying by at least two percentage points. Retention required 60% joint, 80% D, 45% food and at most two points lost on both visual and forced D. Only the food requirement held. A rose 0.96 points as its lookup shifted entirely to slot one. Food went from 1,246 to 1,248 hits. Poison fell 0.05 points. One recording cannot resolve such small differences or establish a general capacity limit.

## Could the writer have recognized the mismatch?

A follow-up measurement used the original D center before it moved. The cosine similarity of the 896 open D histories to that center ranged from 0.952 to 0.984. For the 47,969 windows containing only Breakout it ranged from 0.035 to 0.116. At the first actual update to D’s slot it was 0.059. These patterns were visually distinct even though the frozen predictor marked the court unfamiliar. The [selection rule](../dev/familiarity_run.py) uses its 0.5 similarity threshold to allocate an empty slot only while one is available. With three occupied slots and a single eligible writer, the low similarity could never veto a write.

This comparison uses a fixed opening center and the current data. It measures separation. It does not test a new gate or show that one threshold would work across future worlds. The mixed transition windows are excluded from the range.

## Verify and reproduce

All 171 tests passed. An independent run from a separate source tree reproduced every training frame, visual code, routing decision, optimizer checkpoint, loss, forecast and score byte for byte. The closed exam stayed sealed. We used only the four open recordings, with 256 histories per recording. The previous three worlds’ initial forecasts and scores matched vm-00317 byte for byte. The checker regenerates the recording and decisions, replays 1,000 ticks with optimizer state, checks sampled forecasts on CPU and independently counts hits and misses. In the saved test files Key denotes visual lookup, Second forces slot two and Auto selects by observed error.

Use the repository environments and the vm-00222, vm-00241, vm-00290, vm-00300 and vm-00317 archives. From this directory run the following commands to reproduce the experiment and the additional similarity check.

```sh
export OUT="$(mktemp -d)"
export PARENT="$HOME/data/research/visual-motor-agent/exp_00290"
make test run CARD=1
cd ../dev
OPENBLAS_NUM_THREADS=1 ./venv/bin/python - <<'PY'
import os
from pathlib import Path
import numpy as np
from spread_inputs import feature

out = Path(os.environ["OUT"])
clips = np.load(out/"clips.npy", mmap_mode="r")
d = np.load(out/"routing.npz")["sums"][0,1]
d = d/np.linalg.norm(d)
old = np.load(Path(os.environ["PARENT"])/"keys.npz")["D"] @ d
score = []
for i in range(0,48000,64):
    ix = i+np.arange(64)[:,None]+4*np.arange(6)
    score.extend(feature(clips[ix]) @ d)
new = np.array(score[31:])
for k,x in (("D",old),("Breakout",new)):
    print(k,len(x),x.min(),np.median(x),x.max(),(x<.5).sum())
print("first update for slot two",new[1])
PY
```

A clean export of `exp/vm-00319` matched the source manifest and passed 171 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Give the router one spare private slot and repeat the same recording from vm-00317. Test whether the existing low-similarity rule allocates the spare before D receives any updates. Check the first mixed windows, old D predictions and the ball separately. Protecting D and learning to forecast a small ball are distinct goals.
