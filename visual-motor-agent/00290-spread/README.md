# vm-00290 · Reserving a slot for an unfamiliar visual pattern

**Complete · 2026-12-22.** Source `exp/vm-00290` · [Plan](../tasks/00305-spread.md) · [Inputs](../dev/spread_inputs.py) · [Routing](../dev/spread_run.py) · [Checks](../dev/spread_check.py) · [Makefile](Makefile)

**With no teacher, the selector assigned 1,631 of 1,632 episodes consistently in the original order. It passed only four of twelve order and phase conditions.** This test assigned slots without training the predictors. Even one mistaken episode would send 469 updates to the wrong model.

[Watch the allocation decisions](/home/user/data/research/visual-motor-agent/exp_00290/videos/route.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00290/images/accuracy.png) · [All counts](/home/user/data/research/visual-motor-agent/exp_00290/summary.json)

![Slot allocation in two orders, the ambiguous A episode and the full comparison](images/accuracy.png)

## The rule

Start with three empty slots. The selector sees the in the original phase the first 24 frames of each 500-tick episode from [vm-00280](../00280-assignment/README.md), with no labels or visit boundaries. The frozen encoder converts them to six clips. [Lag](../00289-keys/README.md) measures how activity in each channel correlates with activity one clip later at the same location. Normalize the resulting 64 × 64 matrix to unit length.

Each occupied slot remembers a sum of these matrices and a count. Select the sum with the highest cosine similarity. If that similarity is below threshold and an unused slot remains, take the first unused slot instead. Add the current matrix to the chosen sum. Each episode affects just one of the three sums.

- **Half** and **High** use thresholds of 0.50 and 0.75.
- **Spread** starts at 0.50. Once the winning slot has at least eight examples, its threshold is the length of its sum divided by the count, minus 0.20. A slot whose examples resemble one another therefore rejects more unfamiliar inputs. These thresholds were motivated by the earlier calibration examples.

## Visit order matters

A shifts letters, D substitutes letters in place, and M denotes motion in Discs. The first three blocks contain 480 A, 192 D and 480 M episodes, in the orders below. Every schedule ends with the same 480 additional D episodes. Offset draws a start zero to six frames later in each episode. All conditions reuse one training stream. Consecutive D blocks occur in two orders.

The scoring code finds the best one-to-one assignment of slots to skills for the entire stream. The table counts **wrong episodes out of 1,632** under that assignment. The selector never sees this mapping.

| First blocks | Half | High | Spread | Half, offset | High, offset | Spread, offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D M A | 480 | 481 | **1** | 7 | 481 | **3** |
| D A M | 480 | 374 | 373 | 7 | 422 | 479 |
| M D A | 480 | 958 | **1** | 7 | 957 | **3** |
| M A D | 480 | 483 | 480 | 480 | 484 | 479 |
| A D M | 480 | 412 | 480 | 480 | 390 | 959 |
| A M D | 480 | 412 | 480 | 480 | 390 | 479 |

Passing required 99% correct assignments, at most two consecutive errors and at least 95% correct on the final held-out histories for each world. Only Spread passed any condition, always with A as the third block. Half's seven-error cases included three consecutive mistakes.

### The original order

Spread allocated the first D episode, the first Discs episode and the first A episode to three different slots. D and Discs stayed in their own slots throughout. In A, the D slot briefly won the 28th episode by 0.6754 to 0.6737. The selector immediately returned to the A slot. It made two changes inside that visit and none inside any other visit. With the offset there were three isolated errors in A and six changes. Both final selectors chose the intended slot on 891/896 A, 896/896 D and 1,024/1,024 Discs histories. Half merged A and D. High allocated the third slot to one motion episode, leaving no unused slot for A.

### Why the same rule broke elsewhere

- In D A M at the original phase, the same 28th A input arrived with one slot still empty. The highest similarity was below the D threshold of 0.7849. Spread consumed the last slot, splitting A across all three slots (1, 372 and 107 episodes). It changed slots 167 times within A. Discs then took the slot that had received 372 A episodes. The longest incorrect run lasted 34 episodes.
- In A D M the original A examples formed a broader group. The A threshold at the end of the first block was 0.5734. The first D input matched that sum at 0.8006, so the selector kept A's slot. Both D blocks used it throughout. The scoring permutation assigns this shared slot to D, which contributes more episodes. This is a failure to separate the two rules even though there were no changes inside any visit.

**Advance to an actual learning test on the original stream only.** High agreement with a retrospective slot mapping cannot establish retention. These results use known episode boundaries and a small fixed number of skills. The overlapping conditions measure sensitivity to order and phase.

## Verification

The independent CPU audit regenerated all 6,080 keys and replayed 58,752 training assignments and 405,504 open choices. All counts, mappings, longest error runs and pass decisions matched. The closed exam stayed unopened.

From this directory use the project CPU environment with the vm-00222 vision and vm-00243 motion tape.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00290` passed 47 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Apply the assignments to three trainable copies. Measure D immediately before and after the one disputed A episode. In parallel test a preference for the previous writer when two occupied slots are close. Separately, test why a broad group can absorb a tighter one when visit order changes.
