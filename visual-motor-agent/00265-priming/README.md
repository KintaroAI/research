# vm-00265 · Does order memory need predictive feedback?

**Complete · 2026-12-21.** Source `exp/vm-00265` · [Plan](../tasks/00280-priming.md) · [Circuit hypothesis](../notes/ordered-context.md) · [Makefile](Makefile)

**Direct access to earlier changes solved the order test. Predictive feedback added no measurable advantage there.** The clock-only correction got 2 of 4,096 paired cells right. The ordered correction got all 4,096, including repeated letters and a common 16-frame ending. All four models with that input scored 100%. This is a short, fixed-delay recall result. The timing problem from [vm-00264](../00264-routing/README.md) remains.

[Watch all seven predictions](/home/user/data/research/visual-motor-agent/exp_00265/videos/forecast.mp4) · [Open chart](/home/user/data/research/visual-motor-agent/exp_00265/images/accuracy.png) · [Exact counts and scores](/home/user/data/research/visual-motor-agent/exp_00265/summary.json) · [Routing measurements](/home/user/data/research/visual-motor-agent/exp_00265/routes.json)

![Calibration and the four D-only continuations](images/accuracy.png)

## One shared predictor and four linked tests

We kept the six-layer student from [vm-00263](../00263-fragments/README.md) at 48k D ticks and its frozen vm-00222 vision. The original receives 24 observed frames and predicts eight together. All other rows add four small branches at the Transformer's output. No world or rule label enters the model. This first study uses the same seed and an RTX 3090. The final exam stayed closed.

Each calibration row after Original started from the same zero output correction and saw one identical shuffle of 12,000 fresh A windows, 12,000 fresh D windows and 6,000 order windows. Each update jointly minimized squared error on predicted codes and decoded pixels. The order pair was four frames of U, four of V, eight of M and eight of W, or the same sequence with U and V exchanged. The eight target frames repeat the first image. U and V differed at every position. Symbols could repeat within a grid. The order test used 256 held-out pairs. Only paired cells with both answers correct count. Duplicating an input gave identical outputs, and scoring repeated predictions against the two conflicting answers gave zero.

The usual A shift and D substitution tests share the last page. A and D percentages cover all 14,336 cells each at +7. Joint counts both correct on the 13,349 conflicting cells. Age zero is the first frame after a change. Its +7 and +8 predictions share one target on 1,907 conflicts. Other covers the remaining 11,442 at +7. Order is measured at +7. Food is the Discs center within two pixels at +8 on 2,048 targets. All scores are percentages.

| Method | A | D | Joint | Age 0 +7 | Age 0 +8 | Other | Order | Food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 88.32 | 87.97 | 85.99 | 4.93 | 51.18 | 99.50 | 0.00 | 51.22 |
| Plain | 82.89 | 88.57 | 79.58 | 5.93 | 56.16 | 91.85 | 0.05 | 48.58 |
| Clock | 88.52 | 88.21 | 86.11 | 5.93 | 50.29 | 99.48 | 0.05 | 51.32 |
| Trace | 88.46 | 88.19 | 86.11 | 5.72 | 51.91 | 99.51 | 100.00 | 50.34 |
| Routed | 88.51 | 88.24 | 86.12 | 5.77 | 52.44 | 99.51 | 100.00 | 51.76 |
| Primed | 88.40 | 88.18 | 86.08 | 5.56 | 51.65 | 99.50 | 100.00 | 50.54 |
| Random | 88.45 | 88.13 | 86.10 | 5.45 | 51.60 | 99.54 | 100.00 | 49.02 |

### 1. Timing

Plain receives the original predicted codes and last observed code. Clock also gets two one-hot features from visible pixel changes, the age since the last change and the last interval, with a separate unknown entry. Clock recovered 6.53 joint points relative to Plain, mainly on older grids. Both got exactly 113 age-zero conflicts right at +7. The original got 94. The planned ten-point improvement did not occur. At +8 Clock lost 5.87 points versus Plain. The main limitation may lie elsewhere in temporal coding, the forecast head or vision. This intervention cannot localize it.

### 2. Directed associations and recent changes

Trace adds an association feature and a sequence of signed differences between the six observed clip codes. A spatial source is selected by nearest earlier stable code. Confidence falls with ambiguity and error against the most recent code relative to copying. If either earlier display lacks a full aligned clip, this feature is zero. We also expose the five successive differences, separately scaled from 0.8⁴ for the oldest to 1 for the newest.

Order improved by 99.95 points versus Clock, with no joint change and a 0.98-point food decrease. This passed the planned screen. The important limitation is that the final code and all five differences algebraically recover the six original codes. A linear readout could reconstruct the first code by subtraction. The association and difference features were added together. These data cannot separate their contributions, demonstrate compression, or establish memory beyond the 24-frame input. An explicit first-clip copy would solve this particular order task as well. The age and interval are always seven and eight in Order, which can identify the task, though they cannot identify which answer is correct.

### 3. Does priming change routing?

Plain, Clock and Trace average all four branch outputs. Routed uses learned local scores from the current code and its change. Random freezes the same randomly initialized scoring layer. Primed adds a learned prediction of which branches should be ready, from the first five clips. Ninety percent of the mixture goes to the two highest scores by a softmax within that pair. Ten percent goes through a softmax over all four. All four branches execute. The readiness message uses an exponentially weighted sum of centered branch probabilities from the first five clips and a learned 4 × 4 successor matrix. Its contribution is bounded by twice a hyperbolic tangent and attenuated by exp(−3 × mean squared change from clip five to six). This is a change detector. The separate correspondence feature checks error against copying. The restriction here is on influence, with no claimed speedup.

Primed reached 86.08% joint versus 86.12% for Routed and 86.10% for Random. Order was at ceiling for all three. Primed used fewer effective branches than Routed on the letter tests. The table shows mean contributions as percentages and the mean of the inverse sum of squared weights at each position.

| Input | Branch 0 | Branch 1 | Branch 2 | Branch 3 | Effective branches |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 87.20 | 11.57 | 0.77 | 0.46 | 1.29 |
| D | 86.89 | 11.81 | 0.77 | 0.53 | 1.30 |
| O | 91.13 | 8.11 | 0.54 | 0.22 | 1.19 |
| Discs | 41.21 | 47.06 | 10.24 | 1.50 | 2.12 |

The intervention changes **only the readiness message**. The direct history and signed differences stay intact. Erase removes this bias. Sham exchanges histories within an age and rule across different grids, or within the same order orientation across different pairs. Swap exchanges A with D on the identical page and phase, or the two orders of the same four images. The number after swap counts how many of the five most recent message terms are returned to their original values. This is a fixed-window intervention. Discs has no paired opposite and was excluded from the swap comparison.

| Readiness | Joint | Age 0 +7 | Age 0 +8 | Order | Changed top choices out of 36,864 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primed | 86.08 | 5.56 | 51.65 | 100.00 | 0 |
| erase | 86.47 | 8.34 | 47.04 | 97.05 | 6 |
| sham | 86.08 | 5.56 | 51.86 | 100.00 | 0 |
| swap0 | 86.08 | 5.56 | 51.70 | 100.00 | 0 |
| swap1 | 86.08 | 5.56 | 51.70 | 100.00 | 0 |
| swap2 | 86.09 | 5.61 | 51.81 | 100.00 | 0 |
| swap3 | 86.09 | 5.61 | 51.70 | 100.00 | 0 |
| swap4 | 86.08 | 5.56 | 51.70 | 100.00 | 0 |

Swapping all messages changed no top choice on the three letter tests. Erasure reduced Order to 97.05%, yet it improved joint accuracy slightly. A change in gain can matter even with an unchanged winner. With no initial order loss from the wrong messages there was no recovery delay to measure. The intervention cannot tell us how fast the system would recover from a live world switch. All four methods with direct history show no evidence that this extra feedback was necessary.

### 4. Does selectively updating branches preserve older skills?

We forked the **same Primed weights, moments and clocks** four ways. Each then saw 24,000 independent fresh D windows in the same order, one update each, without rehearsal. The shared final linear projection could adapt. The six attention blocks and vision stayed frozen. Learned kept the gate active and trainable. Equal used a uniform mixture and froze the gate. Masked restricted updates to the two branches with the largest spatially averaged router weights per window, even with equal forward contributions. Idle weights, moments and step counters stayed fixed. Both masked runs selected branches 0 and 1 on every update. This reduces to a fixed pair here.

The last two columns reapply the original Primed gains for each held-out history while keeping each adapted set of weights. They are diagnostic evaluations. The time-zero column measures the policy switch before any D updates.

| Policy | Order at 0 | Order at 24k | Joint | A | D | Food | Restored order | Restored joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal | 2.91 | 2.64 | 86.34 | 89.34 | 88.38 | 51.71 | 73.12 | 86.02 |
| Equal, masked | 2.91 | 2.95 | 86.47 | 89.26 | 88.40 | 50.63 | 0.73 | 81.59 |
| Learned | 100.00 | 100.00 | 86.32 | 89.04 | 88.39 | 50.05 | 99.98 | 86.22 |
| Learned, masked | 100.00 | 100.00 | 86.32 | 89.01 | 88.35 | 49.80 | 99.98 | 86.22 |

**Changing access alone took Order from 100% to 2.91%.** Restoring the original gains immediately gave 100% before training. The low equal-mixture scores at 24k therefore cannot all be attributed to forgetting. With restored gains after 24k the equal all-update run scored 73.12%, compared with only 0.73% with masking. Freezing two least-used branches did not protect the behavior of the dominant branches and shared projection. This does not identify which weights caused the loss.

Both learned policies retained 100% on Order at every measured checkpoint. They tied on joint accuracy after 24k. There was no five-point retention benefit from isolation. These models already knew D. They faced a small adjustment to a familiar task, with most weights frozen. This is a weak test of catastrophic forgetting during acquisition of a new rule.

## Full D-only trajectory

| Policy | Windows | A | D | Joint | Order | Food | Restored order | Restored joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal | 0 | 89.78 | 88.66 | 85.62 | 2.91 | 51.66 | 100.00 | 86.08 |
| Equal | 500 | 88.98 | 88.97 | 86.54 | 2.00 | 51.86 | 100.00 | 85.91 |
| Equal | 3,000 | 88.96 | 88.37 | 86.32 | 2.05 | 52.05 | 100.00 | 85.95 |
| Equal | 6,000 | 88.98 | 88.27 | 86.30 | 2.15 | 52.00 | 100.00 | 86.07 |
| Equal | 12,000 | 89.16 | 88.25 | 86.27 | 2.78 | 51.71 | 99.71 | 86.09 |
| Equal | 24,000 | 89.34 | 88.38 | 86.34 | 2.64 | 51.71 | 73.12 | 86.02 |
| Equal, masked | 0 | 89.78 | 88.66 | 85.62 | 2.91 | 51.66 | 100.00 | 86.08 |
| Equal, masked | 500 | 89.61 | 90.38 | 87.19 | 2.93 | 50.63 | 99.80 | 84.37 |
| Equal, masked | 3,000 | 89.18 | 89.12 | 86.52 | 2.61 | 51.37 | 38.82 | 83.74 |
| Equal, masked | 6,000 | 89.26 | 88.67 | 86.44 | 2.78 | 51.22 | 10.77 | 83.26 |
| Equal, masked | 12,000 | 89.29 | 88.42 | 86.40 | 2.95 | 51.37 | 2.78 | 82.10 |
| Equal, masked | 24,000 | 89.26 | 88.40 | 86.47 | 2.95 | 50.63 | 0.73 | 81.59 |
| Learned | 0 | 88.40 | 88.18 | 86.08 | 100.00 | 50.54 | 100.00 | 86.08 |
| Learned | 500 | 88.51 | 88.27 | 86.15 | 100.00 | 50.00 | 100.00 | 86.15 |
| Learned | 3,000 | 88.59 | 88.29 | 86.19 | 100.00 | 50.15 | 100.00 | 86.19 |
| Learned | 6,000 | 88.65 | 88.26 | 86.21 | 100.00 | 50.44 | 100.00 | 86.19 |
| Learned | 12,000 | 88.86 | 88.30 | 86.28 | 100.00 | 50.15 | 100.00 | 86.21 |
| Learned | 24,000 | 89.04 | 88.39 | 86.32 | 100.00 | 50.05 | 99.98 | 86.22 |
| Learned, masked | 0 | 88.40 | 88.18 | 86.08 | 100.00 | 50.54 | 100.00 | 86.08 |
| Learned, masked | 500 | 88.51 | 88.26 | 86.14 | 100.00 | 50.20 | 100.00 | 86.15 |
| Learned, masked | 3,000 | 88.60 | 88.27 | 86.18 | 100.00 | 50.39 | 100.00 | 86.19 |
| Learned, masked | 6,000 | 88.63 | 88.25 | 86.19 | 100.00 | 50.34 | 100.00 | 86.18 |
| Learned, masked | 12,000 | 88.85 | 88.29 | 86.27 | 100.00 | 49.56 | 100.00 | 86.21 |
| Learned, masked | 24,000 | 89.01 | 88.35 | 86.32 | 100.00 | 49.80 | 99.98 | 86.22 |

## Budget and comparisons

All arms use the same input widths and evaluate all branch projections. Each branch takes 626 features through 64 hidden units to two 64-channel code corrections per spatial position. The four branch networks hold 193,280 weights and biases, with 532 additional parameters for scoring and successor prediction. A further 12,352 trainable differences to the final shared projection are enabled only during D-only adaptation. The ordered difference input itself consumes 5 × 16 × 64 floats per window. Most of the network remains frozen. The number of trainable parameters differs with policy.

Calibration used Adam without decay at 0.001 for 3,000 batches of ten. D-only learning used 0.00003 for the branch and active gate parameters and 0.0000075 for the shared projection. Full updates gave each branch 24,000 additional steps. Masking gave two branches 24,000 each and two zero. Each example has 24+8 frames. These are supervised **windows**, not ticks of the earlier overlapping lives. We cached a fixed set of features to reproduce equal input and reduce cost. No previous episode archive supplied calibration or D-only examples. An overlap check covered the new and open sources modulo shifts and substitutions. It did not inspect every older life.

For context, at 24k D ticks [vm-00261](../00261-fourth/README.md) reached 61.56% joint, 88.78% D and 48.34% food with real replay. [vm-00263](../00263-fragments/README.md) reached 86.16%, 88.67% and 50.88% using synthetic replay. Each used 22,512 live and 5,628 rehearsal updates from vm-00241. This study starts from a much later model and adds supervised calibration. It cannot show that replay is unnecessary during original acquisition.

## Reproduction

[Data](../dev/priming_data.py) · [Frozen features](../dev/priming_cache.py) · [Branches and Adam](../dev/priming_model.py) · [Training](../dev/priming_train.py) · [Evaluation](../dev/priming_eval.py) · [Scoring](../dev/priming_scores.py) · [Tables](../dev/priming_tables.py) · [CPU audit](../dev/priming_audit.py) · [Media](../dev/priming_media.py)

Use the project environments and original 3090 with vm-00222 and vm-00263 in the data directory. Run from this directory with space for 5.4 GiB of temporary features plus the results.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00265` passed 38 tests. The cached inputs, every model and optimizer checkpoint, training traces, 62 forecast archives, scores, routing statistics, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Compare an explicit delay line with a compact recurrent state at several unpredictable delays. Use the same first and last images, change the order of intermediate events, and require a new answer that copying any single earlier image cannot supply. Test timing at the decoder boundary separately. For retention, introduce a genuinely unfamiliar rule with headroom to learn it and preserve the original routing policy at the switch.
