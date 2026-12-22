# vm-00281 · A third copy helps when D returns

**Complete · 2026-12-22.** Source `exp/vm-00281` · [Plan](../tasks/00296-third-copy.md) · [Training](../dev/assignment_train.py) · [Evaluation](../dev/assignment_eval.py) · [Verification](../dev/assignment_check.py) · [Makefile](Makefile)

**Three copies recovered from 1.44% joint to 86.31% in the first 500 ticks back on D. They failed the retention test at two of four visit ends.** The third copy first trained in episode three of the Discs visit. By the end of that visit neither of the two copies training on motion could still shift letters reliably.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00281/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00281/images/accuracy.png) · [All readings](/home/user/data/research/visual-motor-agent/exp_00281/summary.json)

![Episode assignments, all 41 readings and visit-end results](images/accuracy.png)

## Which copy learns?

Would an extra copy stay available for a new skill? We extended [task 00295](../tasks/00295-assignment.md) on an RTX 4090. Every copy started with the same [vm-00241](../00241-discs/README.md) predictor trained on A (spatial shift) and Discs, including its AdamW state and clock. All shared frozen vision. The schedule introduced D (letter substitution), then revisited Discs, A and D. It supplied 500-tick episode boundaries. The predictors received no world labels or replay.

In **Error** (two copies) and **Three**, each copy predicted observations 17–24 from the first 16. The smallest sum of latent and pixel mean squared errors won all 469 updates of that episode, breaking ties by copy order. **RandomThree** assigned episodes uniformly with seed 296. Each arm made 765,408 updates in 816,000 ticks. At test time all three arms used the error rule afresh on each 24-frame history.

| Visit end | Error episodes by copy | Three episodes by copy | RandomThree episodes by copy |
| --- | ---: | ---: | ---: |
| D, 96k | 192 / 0 | 192 / 0 / 0 | 67 / 70 / 55 |
| Discs, 336k | 0 / 480 | 0 / 280 / 200 | 169 / 162 / 149 |
| A, 576k | 480 / 0 | 480 / 0 / 0 | 153 / 170 / 157 |
| D, 816k | 480 / 0 | 0 / 0 / 480 | 145 / 157 / 178 |

The first 194 episodes matched between Error and Three on training choices, losses and the first two copies' observed errors. On the episode beginning at tick 97,001 the third copy beat the second by just 1.22% on observed error. The two switched 229 times during Discs. In Three each letter visit assigned all its updates to one copy.

## Retention and recovery

Joint accuracy at +7 requires both letters correct on each of 13,349 conflicts across the same 128 open boards at seven ages. Food and poison count centers within two pixels at +8 on four open Discs recordings. Informed uses test answers to pick one copy of Three per world by individual accuracy. It cannot be deployed and need not maximize joint accuracy.

| Visit end | Error joint % | RandomThree joint % | Three joint % | Informed joint % | Three A % | Three D % | Three food % | Three poison % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D, 96k | 86.51 | 0.45 | 86.51 | 86.51 | 88.09 | 89.03 | 55.91 | 61.62 |
| Discs, 336k | 0.94 | 0.41 | 13.46 | 23.78 | 17.05 | 89.03 | 58.54 | 67.04 |
| A, 576k | 0.49 | 0.11 | 1.44 | 0.32 | 89.45 | 5.30 | 58.54 | 67.04 |
| D, 816k | 0.73 | 0.43 | **86.75** | 86.75 | 89.45 | 87.93 | 59.23 | 67.87 |

**The planned decision is negative.** Mean joint accuracy at visit ends was 47.04% for Three, 22.17% for Error and 0.35% for RandomThree. Both gains exceeded ten points, and the extra copy rescued the final visit. The plan also required 60% joint, 80% D and 45% food together at every visit end. Joint failed after Discs and A. D also failed after A.

- All arms passed at 500 ticks. At 24k and 48k both error rules scored 86.40% and 86.49% joint respectively. RandomThree scored 0.51% and 0.40%.
- Three still passed at 216k and first failed at 288k. At 336k forcing the best copy raised A from 17.05% to just 24.89%.
- All A updates went to copy one, which previously held D. Joint fell to its post-acquisition low of 0.97% at tick 336,500. At 576k the best copy scored 6.72% on D. The lowest D and food readings after acquisition were 5.24% at 456k and 53.76% at 108k.
- On returning to D, copy three went from 3.79% to 88.07% on D in one episode. Three passed at all 11 readings on the return. It also reached 86.24% joint on the first D visit after 500 ticks. Fast recovery here does not establish faster relearning. RandomThree briefly passed again at 576,500, then fell to 0.42% joint by 579k. Error overwrote A in copy one. At 816k Three chose copy one for every A history, copy two for every Discs history and copy three for every D history.

## Verification and limits

This is one seed and one visit order. The final split emerged only after relearning. The third copy adds 2,699,200 weights and two moments per weight (32.39 MB in total at 32 bits each), plus one short forecast per choice.

The RTX 3090 run of Error in [vm-00280](../00280-assignment/README.md) supplies a numerical check on the same data. At the first three visit ends both cards got 11,548, 126 and 65 joint hits. At 576k the 4090 got 14 fewer A hits, four fewer D hits and one more food hit. At 816k the 4090 got 98 joint hits against 90 on the 3090. The final A and poison counts matched, D was ten hits higher on the 4090 and food one higher. This is a numerical comparison on the same visits.

The audit checked every episode assignment and clock, recomputed 40 decisions per arm from pixels and repeated each visit’s opening episode with per-parameter AdamW. All 469 losses and the resulting weights matched in each case. The initial check saw small numerical differences in the observed errors. Matching the training gradient flags and reduction dimensions gave exact agreement. We recounted all visit ends from the saved forecasts. All 99 tests passed. The closed exam stayed unopened.

From this directory use the project CPU and GPU environments, an RTX 4090 and the vm-00222, vm-00241, vm-00243 and vm-00250 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00281` passed 99 tests. Starting with the saved checkpoints and traces, it reproduced every open forecast file, score, chart and video byte for byte. It also replayed the first 469 updates of each visit in each arm with a separate optimizer. The rest of the training stream was not run twice.

## Next

Keep prediction choices immediate. For learning, require a challenger to improve substantially on the previous copy before transferring the updates. Check whether that protects A through Discs without blocking a useful switch on the return to D.
