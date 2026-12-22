# vm-00283 · Can a predicted hold prevent errors at the first frame?

**Complete · 2026-12-22.** Source `exp/vm-00283` · [Plan](../tasks/00298-alignment.md) · [Model](../dev/alignment_run.py) · [Scoring](../dev/alignment_scores.py) · [Checks](../dev/alignment_check.py) · [Makefile](Makefile)

**No.** Filling the last four-frame clip with copies of a newly arrived image made the first change harder to predict. Joint accuracy at that age fell from 4.67% to 0.89%. Even telling the controller the upcoming rule left most of those errors on the continuous stream.

[See all eight forecast times](/home/user/data/research/visual-motor-agent/exp_00283/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00283/images/accuracy.png) · [Scores](/home/user/data/research/visual-motor-agent/exp_00283/summary.json)

![Effects of inferring repeated images on the paired boards, motion and stream](images/accuracy.png)

## Why try this?

[vm-00279](../00279-suffix/README.md) found most joint errors on the first frame of a new board. At that instant the last four-frame input clip contains three old images and one new one. [vm-00282](../00282-crossing/README.md) saw no errors from the informed choice at age three, when all four frames show the same board. Can the predictor do as well at age zero if it fills the clip itself?

We used the same two frozen predictors. **Raw** observes 24 frames. **Alignment** looks for two consecutive complete display intervals of equal length, at least four frames, using exact pixel matches. If found, repeat the last image until it has appeared four times. Drop the same number of earliest frames. **Fixed** always adds three copies. No new observations arrive. The choice from the last eight observed frames always uses the unmodified history.

Repeated images count as forecast frames. For example, after three inserted copies, original time +7 becomes the model's +4. With a seven-frame display this is precisely the next transition. The correction makes the input look like age three but still asks for the first frame of the next board. Asking for +7 from a real age-three history gives the model three additional steps past that transition.

## Open tests

| Method | A +7 % | D +7 % | Joint +7 % | Age zero joint | Other ages joint | Food +8 % | Poison +8 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 88.09 | 88.14 | 86.33 | 89 / 1,907 | 11,435 / 11,442 | 55.76 | 61.77 |
| Alignment | 86.14 | 85.94 | 85.83 | 17 / 1,907 | 11,441 / 11,442 | 55.76 | 61.77 |
| Fixed | 82.78 | 67.58 | 65.23 | 17 / 1,907 | 8,690 / 11,442 | 0.68 | 2.88 |

Joint requires both versions of a cell to be correct where the rules disagree. Each rule has 128 boards observed at seven ages. Alignment added three copies at age zero, two at age one and one at age two. No Discs history triggered a hold. Food stayed at 1,142 of 2,048. Unconditional repetition cut that to 14.

| Rule and method | +1 % | +2 % | +3 % | +4 % | +5 % | +6 % | +7 % | +8 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A Raw | 79.69 | 92.12 | 89.21 | 82.54 | 80.73 | 93.21 | 88.09 | 78.78 |
| A Alignment | 79.94 | 92.34 | 89.43 | 82.76 | 86.10 | 86.11 | 86.14 | 85.74 |
| A Fixed | 85.71 | 71.43 | 57.14 | 79.89 | 92.35 | 89.45 | 82.78 | 85.44 |
| D Raw | 80.55 | 92.97 | 88.69 | 82.67 | 80.52 | 93.35 | 88.14 | 82.58 |
| D Alignment | 80.55 | 92.90 | 88.62 | 82.60 | 85.79 | 85.94 | 85.94 | 85.94 |
| D Fixed | 85.71 | 71.43 | 57.14 | 65.29 | 77.80 | 73.47 | 67.58 | 85.09 |

## Real reversals across all ages

We repeated the first rapid short-burst draw from vm-00282 on its four starting boards, once at each of seven observation ages. For each method the smaller +7 pixel error on the last completed prediction chooses the next predictor. The first choice uses observed history. Each age has 32,768 target letters. Informed receives the actual next action.

| Letter misses at +7 | Age 0 | 1 | 2 | 3 | 4 | 5 | 6 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 27,588 | 4,193 | 4,140 | 4,140 | 4,140 | 4,140 | 4,146 | 52,487 |
| Alignment | 32,128 | 4,140 | 4,140 | 4,140 | 4,140 | 4,140 | 4,146 | 56,974 |
| Fixed | 32,128 | 10,603 | 4,140 | 4,140 | 4,140 | 4,936 | 18,158 | 78,245 |
| Raw informed | 27,261 | 1,320 | 23 | 0 | 0 | 0 | 7 | 28,611 |
| Alignment informed | 32,058 | 0 | 0 | 0 | 0 | 0 | 7 | 32,065 |
| Fixed informed | 32,058 | 7,414 | 0 | 0 | 0 | 910 | 16,223 | 56,605 |

**Reject this correction.** Discs scores and joint accuracy at +7 for ages one through six held up. Alignment missed the required 30-point gain at age zero and increased stream errors. The large difference between ages zero and one persists with informed routing. Timing at the target deserves a separate test. These are repeated views of a predictable seven-frame clock and one reversal schedule.

## Verification

The CPU and vm-00279 GPU runs made identical choices in all 2,816 open cases. Raw CPU joint hits differ by one from the GPU reference, and food hits by one in the other direction. All comparisons here use the same CPU path. We checked the assignments against vm-00282 at age three, reconstructed the continuous sequence including the earlier opening needed at age zero, reread all decisions and counts, and repeated inference on 64 histories per input set. The closed exam stayed unopened.

Use the project CPU environment and the vm-00222, vm-00250, vm-00279 and vm-00282 archives. From this directory run

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00283` passed 60 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Use the estimated display interval to choose an output from near the middle of a predicted stable interval. Test the resulting forecast against the original one at the exact same target time, including longer and shorter displays than the model saw in training.
