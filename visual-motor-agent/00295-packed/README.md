# vm-00295 · Three small writable contexts in one Transformer

**Complete · 2026-12-22.** Source `exp/vm-00295` · [Plan](../tasks/00310-packed.md) · [Training](../dev/packed_train.py) · [Evaluation](../dev/packed_eval.py) · [Checks](../dev/packed_check.py) · [Makefile](Makefile)

**With 15,808 writable values per context, Guard averaged 86.42% joint across four visit ends, compared with 86.43% for three full predictors.** One misplaced A episode still cut D accuracy from 89.66% to 8.64%. D stayed there through the rest of A and recovered to 88.93% in one episode back on D. The final reading hid the damage.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00295/videos/forecast.mp4) · [All 43 readings per arm](/home/user/data/research/visual-motor-agent/exp_00295/summary.json)

![Forecast accuracy and the effects of one misplaced episode](images/accuracy.png)

## Hold the routing decisions fixed

We reused the exact images and writer assignments from [vm-00291](../00291-writers/README.md). The order was 96k ticks of D, 240k of Discs, 240k of A and 240k of D. Each known 500-tick episode gave one writer 469 updates on new windows of 24 inputs and eight targets. One seed, no replay, frozen vm-00222 vision.

Spread uses the first 24 images to choose a writer by visual similarity. Guard favors the previous writer when an occupied challenger wins by at most 0.05. That preference was chosen after seeing the disputed episode. The two policies differed once in 1,632 decisions. Spread gave the 28th A episode to the D slot. Guard gave it to A.

One working [vm-00241](../00241-discs/README.md) Transformer at 960k shared all matrices and position embeddings. Each slot inherited the one-dimensional parameters, their AdamW moments and the clock. We used the [winning rate](../00294-rates/README.md) of 0.00030. Full training used 0.00003, so the comparison changes both the writable subset and the learning rate.

## What survived

Each open history picked its own slot by visual similarity with no preference for the previous writer. Joint requires both +7 forecasts correct on the 13,349 positions where A and D disagree. D uses all 14,336 letters. Food and poison each use 2,048 targets at +8 with a two-pixel tolerance. Scores are percentages.

| Training | Writer | End D joint | End Discs joint | End A joint | Return D joint | Mean joint |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full | Spread | 86.51 | 86.51 | 25.01 | 86.19 | 71.05 |
| Packed | Spread | 86.64 | 86.64 | 1.66 | 86.07 | 65.25 |
| Full | Guard | 86.51 | 86.51 | 86.49 | 86.22 | 86.43 |
| Packed | Guard | 86.64 | 86.64 | 86.33 | 86.06 | 86.42 |

All four first passed at 6k ticks. The following minima are separate lows over the 38 readings from 24k through 816k.

| Training | Writer | Joint | A | D | Food | Poison | Passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | Spread | 24.32 | 63.80 | 27.71 | 53.03 | 60.99 | 30/38 |
| Packed | Spread | 1.51 | 64.54 | 8.64 | 55.91 | 61.33 | 30/38 |
| Full | Guard | 61.32 | 63.80 | 87.98 | 53.03 | 60.99 | 38/38 |
| Packed | Guard | 61.65 | 64.54 | 88.63 | 55.91 | 61.33 | 38/38 |

Packed Guard met all three floors of 60% joint, 80% D and 45% food at every required reading. Its mean joint was 0.01 points below full Guard, within the five-point allowance.

**A lookup error and a training error leave different evidence.** At 3k the visual lookup sent 868 of 896 A histories to D. Joint was 3.67%. Choosing by prediction error on the last eight observed frames gave 80.41% with the same weights.

At 349,500 ticks, forcing the D slot gave 89.66% D. After 469 misplaced updates, it fell 81.02 points in Packed Spread, well beyond the 30-point damage criterion. All eight readings from 350k through 576k showed 8.64% D. At 350k the alternative selector also failed, scoring 1.57% joint against 1.58% with visual lookup. Packed Guard kept 89.66% D through A.

## Storage and checks

The 2,683,392 shared weights and three private sets of 15,808 use 10,923,264 bytes in float32. Three full predictors use 32,390,400 bytes. Two private moments per value and three runtime clocks bring the logical training state to 11,302,668 bytes. One shared int64 index array adds 126,464 bytes. Each checkpoint stores 189,696 bytes of private weights, 379,392 of moments, 24 of int64 clocks and those indices, with the shared model supplied separately.

These counts exclude vision, routing state and temporary storage. Training loads each slot into a full 10,796,800-byte working weight buffer and stages 189,700 bytes of active parameters, moments and clock. It still computes full gradients. Evaluation reconstructs three full candidates for comparison. We did not measure peak memory.

The audit checked input hashes, routes, clocks, inactive states and the common prefix. Both arms matched the private weights, optimizer state and candidate forecasts of vm-00294 during initial D training. An independent optimizer reproduced all 469 disputed updates in each arm. The audit recounted all open readings and checked sample forecasts on CPU. In each test file Key is the primary visual lookup and Auto is the suffix comparison. The summary calls them auto and suffix. All 165 tests passed. The closed exam stayed sealed.

Use the project CPU and CUDA environments with vm-00222, vm-00241, the vm-00243 Discs tape, vm-00290, vm-00291 and vm-00294.

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

A clean export of `exp/vm-00295` matched the source manifest and passed 165 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the same small contexts when the letter rule changes without a supplied boundary. Score during each absence. This known order establishes neither automatic discovery of new contexts nor protection against new routing errors.
