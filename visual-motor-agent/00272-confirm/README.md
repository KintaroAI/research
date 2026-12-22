# vm-00272 · Should a branch have to win twice?

**Complete · 2026-12-21.** Source `exp/vm-00272` · [Plan](../tasks/00287-confirm.md) · [Previous experiment](../00271-hidden/README.md) · [Makefile](Makefile)

**Yes for isolated misleading outcomes in a mostly stable world.** In the noisy part of the live stream, switching after one win caused 325 false switches. Waiting for two consecutive wins prevented all 325. It cost one extra wrong prediction on each of 11 real rule changes. The net effect was **5,024 fewer incorrect letters**, a 93.42% reduction on the conflicting rules.

**The two policies learned identical weights.** They made the same training assignments throughout. Only the choice of which learned path to use changed. Waiting protected predictions but left every misleading assignment in place.

[Watch examples of both kinds of surprise](/home/user/data/research/visual-motor-agent/exp_00272/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00272/images/accuracy.png) · [Live counts](/home/user/data/research/visual-motor-agent/exp_00272/visits.json) · [Held-out scores](/home/user/data/research/visual-motor-agent/exp_00272/summary.json)

![Live errors after misleading and genuine changes and held-out results for both switching policies](images/accuracy.png)

## Same observations, two rules for switching

Both runs used the hidden stream from [vm-00271](../00271-hidden/README.md). Each started from the same seed 1 [vm-00266 Budget](../00266-loop/README.md) calibration and saw 63,000 windows in 42 visits. For each of 16 cells, two cue letters move forward or backward around a, b, c, d. Unrelated pages intervene. Rule R predicts m for forward and n for backward. N reverses the answers. The opening page for both is e. Rule S has its own g opening and o/p outputs. A, D and first-page recall O are familiar. Discs is evaluated separately.

The model predicts before the outcome arrives. Each recruited opening has two candidate paths on a shared frozen Transformer. One path is the original frozen predictor. The other is a learned readout and its own trainable 512-value initial state for the frozen GRU. The first four consecutive unmatched observations with a common, distinctive opening and a sufficiently high mean error can recruit a readout. Subsequent path choices persist for that opening through interruptions.

When the selected path's error exceeds four times the calibration mean (threshold 0.049716), the controller checks the alternative on the same observed outcome. Error is mean squared code error plus mean squared pixel error. A challenger wins only with strictly lower error.

- **One** changes paths for the next encounter after a single win.
- **Two** waits for a second consecutive win on the same opening. A tie, incumbent win, below-threshold outcome or completed switch clears the count. Other openings leave it alone.

The training decision stays immediate. The spare learns when it wins the immediate comparison or both paths fail the threshold. A low-error active spare also learns. Each spare updates after four assigned examples. Its optimizer, unfinished batch and starting state survive interruptions. The harness precomputes independent candidate forecasts up to the next possible optimizer update. The comparison counts therefore describe decisions. Computational savings were not measured.

## What the noise changed

The first 6,000 windows were clean. The prior experiment first passed the open test at that point. Thereafter, we reversed every m and n in the eight target frames of 104 R and 221 N windows, about 1% of the remaining examples of each rule. We used a fixed shuffle, left eight clean windows at each visit edge and required at least eight clean windows between reversals. The underlying rule did not change. The predictor received the altered outcome without a flag. Only the scorer knew the underlying truth.

Both policies forecast all 5,200 letters correctly on the 325 misleading windows themselves. The difference came **one window later**. One accepted the false evidence and got every letter on the next clean page wrong. It then switched back. Two kept its previous choice and got every letter on the next clean page right.

At every real change after 6k the pattern reversed. The first three forecasts scored **0, 16, 16** correct letters for One and **0, 0, 16** for Two. The video follows the first misleading outcome in each rule and the first genuine change in each direction after 6k.

## Live results

The main comparison covers windows 6,001 through 63,000. R and N accounted for 32,508 windows or 520,128 individual letters at +7. A false switch is a change away from the appropriate path following feedback. A wrong prediction path is counted before feedback arrives.

| R and N after 6k | One win | Two wins |
| --- | ---: | ---: |
| False switches after misleading outcomes | 325 | 0 |
| False switches after ordinary outcomes | 0 | 0 |
| Wrong windows before recovery on each of 11 true changes | 1 | 2 |
| Wrong prediction paths in total | 336 | 22 |
| Letters wrong against underlying truth | 5,378 | 354 |
| Accuracy against underlying truth | 98.966% | 99.932% |
| Letters wrong against displayed feedback | 10,578 | 5,554 |
| Training assignments disagreeing with the underlying rule | 325 | 325 |

Two saved 325 × 16 = 5,200 errors following false alarms and paid 11 × 16 = 176 extra errors on genuine changes. Both missed the same two further letters on the correct path. Both passed the first-window routing check on the four occasions where R or N returned without changing across an interruption. During those four visits One made 82 false switches and Two made none. Neither missed a letter on S after 6k.

There were 15 real R/N changes in all. The first brought a new branch into use. Across the other 14, One always recovered the intended path after one wrong choice, Two after two. Before 6k, while the branches were still learning, there were 77 false switches for One and 22 for Two across all tasks. The totals over the full stream were 402 and 22. Even clean outcomes can move the controller away from the intended path during acquisition. Over all 63,000 windows, R/N letter errors totaled 20,878 for One and 15,783 for Two.

## What happened to learning?

All learning assignments and training traces matched across policies. The model, optimizer moments, trainable initial states and unfinished queues were identical at every saved checkpoint. Some genuine changes occurred just before an optimizer update. Both policies took the same update in those cases. The difference in predictions came from the delay in switching.

- The 221 altered N outcomes looked like R. Both policies omitted them from the N learner.
- The 104 altered R outcomes looked like N. Both sent them to slot 0. These are valid N answers for the same input, so counting a disagreement with the source rule does not establish that the gradient damaged the skill.
- As in vm-00271, the initial slot 0 recruitment at window 634 included two familiar R examples and two N examples. Slot 3 recruited after four S examples at window 1,430.

Slot 0 completed 5,971 updates using 23,778 N and 106 R examples. One N example, window 59,702, remained queued in each run. Slot 3 completed 6,000 updates on 24,000 S examples. This switching rule cannot by itself guarantee reliable assignment of examples for learning.

## When the extra wait costs more

Each saved checkpoint was tested twice with weights frozen, starting from the same saved choices and pending wins. In the clean test the controller received correct outcomes. In the stress test we reversed one outcome inside each R and N block, 48 reversals total. Both tests were scored against the original clean answers.

The open set cycles through R, S, N in blocks of 20, 40, 28 and 40 pairs at each of six delays. R and N use byte-identical histories with opposite answers. Joint credit requires all six answers at one cell across both cue orders and all three rules. There are 12,288 such cells. The individual error columns cover 49,152 R/N letters, including every transition and perturbation.

| At 63k | Joint % | Individual errors | Joint % outside first pair | Joint % at 48 frames | Joint % at 64 frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean, One | 96.875 | 768 | 100.000 | 96.875 | 96.875 |
| Clean, Two | 96.875 | 1,536 | 100.000 | 96.875 | 96.875 |
| Misleading, One | 91.016 | 1,536 | 93.952 | 91.406 | 91.406 |
| Misleading, Two | 96.875 | 1,536 | 100.000 | 96.875 | 96.875 |

**On clean feedback One made half as many individual errors.** One and Two lost the same first pair because either wrong window loses the pair. With 48 misleading outcomes and 48 changes of the required R/N path, the policies tied on individual errors. One spread those errors across more pairs. The late live stream had far more misleading outcomes than real changes, so the extra wait paid off there. For this particular pattern, each isolated misleading outcome saved one wrong window and each real change cost one. Their relative frequency matters.

The chart shows all nine checkpoints. Both clean tests and the misleading Two test first passed 95% joint and 90% at each unseen delay at 6k, and stayed above those thresholds. One never passed with misleading feedback. From 24k through 63k all four readings in the table stayed fixed. The 3,328 A/D/O/Discs histories retained every scored pixel throughout the tests.

## Limits and verification

This is a single seed with isolated, full-page reversals, stable openings, related rules, long visits and immediate feedback. We deliberately left clean windows between reversals. Two consecutive misleading outcomes could meet the confirmation criterion. Adjacent cue orders also come from the same pair, so two wins need not provide independent evidence. The test does not establish a generally optimal waiting period.

The original input stream, every displayed target frame and the clean scoring truth were checked. Before the first intervention One matched vm-00271 Hidden through 6,000 windows. Independent checks recounted all live forecasts and all 36 held-out archives. CPU replay verified choices, assignments, streaks and batch timing. Recomputed images for 85 pre-update windows differed from GPU by at most one grayscale level. Only open data was used. The closed exam stayed unopened.

[Interventions](../dev/confirm_data.py) · [Controller](../dev/confirm_model.py) · [Training](../dev/confirm_train.py) · [Evaluation](../dev/confirm_eval.py) · [Live scores](../dev/confirm_live.py) · [Held-out scores](../dev/confirm_scores.py) · [Audit](../dev/confirm_audit.py) · [Checks](../dev/confirm_checks.py) · [Media](../dev/confirm_media.py)

Use the project Python environments, RTX 3090 and archived vm-00222, vm-00263, vm-00266 and vm-00271 outputs. Allow 9 GiB for temporary features and 1.5 GiB for results. Run from this directory.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00272` passed 29 tests. The cached inputs, every model and optimizer checkpoint, training traces, 36 forecast archives, scores, routing statistics, live forecasts, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Keep the same number of misleading outcomes but cluster them into runs of two or three. Measure how often each policy leaves the correct path, how long it stays away and how many individual letters it misses. A burst can look identical to a genuine change until clean feedback returns.
