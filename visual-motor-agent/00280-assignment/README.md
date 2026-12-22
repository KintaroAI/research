# vm-00280 · Which predictor should learn from the next episode?

**Complete · 2026-12-22.** Source `exp/vm-00280` · [Plan](../tasks/00295-assignment.md) · [Training](../dev/assignment_train.py) · [Evaluation](../dev/assignment_eval.py) · [Verification](../dev/assignment_check.py) · [Makefile](Makefile)

**Giving each episode to the more accurate copy protected motion but failed to preserve both letter rules.** Two initially identical copies reached 86.24% joint accuracy after one episode. After extended Discs practice they scored 0.94%. One copy retained motion through both later letter visits. The other lost D while learning A, then lost A while relearning D.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00280/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00280/images/accuracy.png) · [All readings](/home/user/data/research/visual-motor-agent/exp_00280/summary.json)

![Episode assignments, all 41 readings and visit-end scores](images/accuracy.png)

## Who gets the updates?

[vm-00279](../00279-suffix/README.md) could choose between two frozen predictors by having each predict frames 17–24 from frames 1–16. Here we used that same comparison to decide which predictor learned a whole 500-tick episode. Could the copies develop separate skills and keep them?

We copied the [vm-00241](../00241-discs/README.md) predictor at 960k, including its AdamW moments and clock. It knew A (letters shift one position) and Discs. D (letters change in place) was new. All arms used frozen vision and AdamW at 0.00003. They received episode boundaries, no world labels and no replay. Every episode supplied 469 consecutive updates, one for each 24-frame input and eight-frame future. Each arm made 765,408 updates in 816,000 ticks.

**Single** trained one predictor throughout. **Random** assigned each episode to one of two copies by a fair coin (seed 295). **Error** trained the copy with the smaller sum of latent and pixel mean squared errors on the eight observed frames. Ties went to the first copy. The idle copy kept its weights, moments and clock. At test time both pairs chose afresh by error for each history.

| Visit end | Single episodes | Random by copy | Error by copy |
| --- | ---: | ---: | ---: |
| D, 96k | 192 | 105 / 87 | 192 / 0 |
| Discs, 336k | 480 | 263 / 217 | 0 / 480 |
| A, 576k | 480 | 239 / 241 | 480 / 0 |
| D, 816k | 480 | 243 / 237 | 480 / 0 |

Error switched learners just twice. On returning to D it kept training the copy that had just learned A. That copy had lower observed error in the first episode (0.2458 versus 0.2657) and won every subsequent episode.

## Retention

At +7 we scored 128 open boards at seven ages. Joint accuracy requires both rules correct on each of the 13,349 cells where the answers differ. Food and poison count positive matches within two pixels of the true centers at +8, with 2,048 targets of each kind across four recordings. Informed uses the answers to choose one Error copy per world by individual accuracy, using food on Discs. This diagnostic can score below automatic routing on joint accuracy.

| Visit end | Single joint % | Random joint % | Error joint % | Informed joint % | Error A % | Error D % | Error food % | Error poison % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D, 96k | 0.47 | 0.47 | 86.51 | 86.51 | 88.09 | 89.02 | 55.91 | 61.62 |
| Discs, 336k | 0.03 | 0.12 | 0.94 | 0.47 | 6.48 | 89.02 | 59.23 | 68.16 |
| A, 576k | 0.27 | 0.13 | 0.49 | 0.31 | 89.55 | 5.97 | 59.23 | 68.16 |
| D, 816k | 0.43 | 0.45 | 0.67 | 0.40 | 6.45 | 88.03 | 59.23 | 68.16 |

**Error passed only the first visit end.** The plan required at least 60% joint, 80% D and 45% food together at all four. Mean joint accuracy at visit ends was 22.15% for Error, 0.30% for Single and 0.29% for Random, clearing the ten-point advantage over both controls. The clearest lasting benefit was food accuracy. Error ended at 59.23%, Single at 2.29% and Random at 5.03%.

- At 500 ticks both pairs passed, with one copy still untouched. Random fell to 0.45% joint by 3k. At 24k and 48k, Error scored 86.40% and 86.49% joint, Random 0.47% and 0.44%, Single 0.37% and 0.49%.
- Error still passed at 144k with 75.60% joint. At 192k joint fell to 18.01%. Informed reached 29.37%. Forcing the second copy showed A falling from 88.09% before Discs to 30.62% at 192k and 2.75% at 336k, repeating the loss in [vm-00243](../00243-reverse-gap/README.md).
- With A practice, Error recovered to 85.97% on A by 339k, but D had fallen to 7.65%. At 576k forcing the first and second copies gave 6.72% and 1.66% on D.
- One episode back on D brought Error to 88.78% on D and 6.38% on A. Joint stayed below 1% throughout the 11 return readings. Random briefly reached 86.56% joint at 576,500 with just 21.39% food, then dropped to 0.40% joint by 579k.
- Error’s lowest scores after the first pass were 0.27% joint at 432k, 5.81% D at 456k and 53.03% food at 99k.

**How much could a better selector rescue?** In a follow-up calculation on the Error pair we used both answers. For each of the 896 paired histories we took the highest number of joint hits among all four pairings of the two complete forecasts. Even this upper bound reached just 3,936 of 13,349 conflicts (29.49%) at 192k, 401 (3.00%) at 336k and 189 (1.42%) at 576k.

## Verification and limits

This is one seed and one visit order on an RTX 3090. Each pair doubled predictor storage and compared two short forecasts before choosing. All 92 unit tests passed. The closed exam stayed unopened.

The shared verifier initially found small differences in the observed errors on a companion run. We matched its gradient flags and reduction axes to training. The audit checked every assignment and all saved clocks, then reproduced 40 observed error comparisons per arm exactly. Repeating each visit’s opening episode with per-parameter AdamW matched all 469 loss pairs and the resulting weights in every case. During the first D visit Single matched [vm-00250 Standard](../00250-third-rule/README.md) on all 90,048 loss pairs, weights and clocks at seven shared checkpoints, and initial and final optimizer moments. We recounted every visit end from saved forecasts.

From this directory use the project CPU and GPU environments and the vm-00222, vm-00241, vm-00243 and vm-00250 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

A clean export of `exp/vm-00280` passed 92 tests. Starting with the saved checkpoints and traces, it reproduced every open forecast file, score, chart and video byte for byte. It also replayed the first 469 updates of each visit in each arm with a separate optimizer. The rest of the training stream was not run twice.

## Next

Test whether a third copy can stay available for A while another learns Discs. Track whether Discs recruits both spare copies and whether one can relearn D without displacing A.
