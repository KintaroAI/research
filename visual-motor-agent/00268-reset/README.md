# vm-00268 · One familiar starting state lets a spare branch learn the reverse rule

**Complete · 2026-12-21.** Source `exp/vm-00268` · [Plan](../tasks/00283-reset.md) · [Previous experiment](../00267-reserve/README.md) · [Makefile](Makefile)

**Both rules passed on all 12,288 paired cells at every checkpoint from 6,000 training windows onward.** The previous branch reached 1.36% at 24k. The change was to give the frozen recurrent memory its familiar starting state after it recognized the new marker. Every scored pixel stayed unchanged on all 4,864 old test histories.

**The selector kept track of which rule applied, while the recurrent memory kept track of cue order.** The protected branch learned to translate that order into the new answer. Training and testing with the same intervention mattered. Adding it only at evaluation gave zero correct pairs. Removing it at evaluation left 14.

[Watch the predictions](/home/user/data/research/visual-motor-agent/exp_00268/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00268/images/accuracy.png) · [Exact counts](/home/user/data/research/visual-motor-agent/exp_00268/summary.json) · [Memory measurements](/home/user/data/research/visual-motor-agent/exp_00268/probe.json) · [Selector counts](/home/user/data/research/visual-motor-agent/exp_00268/selector.json)

![Scores for both rules, four training and evaluation conditions, and six delays](images/accuracy.png)

## The test

The familiar rule R opens with a page of e. Two cue pages follow. Each of 16 positions moves forward or backward one step around a, b, c, d. After unrelated distractors the correct answer is m for a forward step and n for a backward step. New rule N opens with f and reverses the answers. The model predicts eight images together. The score reads the seventh one.

Test histories share the same cues and distractors across markers. Each pair swaps the two cues. A cell earns joint credit only when both orders under **both** markers are correct, four answers in all. There are 128 held-out pairs per delay, 16 cells per pair and six delays. The training gaps are 12, 16, 24 and 32 frames. The extra 48- and 64-frame gaps test transfer. At 24 frames and beyond, both cues have left the Transformer's input.

### One change to the frozen memory

1. Take the first four-frame opening from the familiar R training stream. Run it alone through the frozen visual encoder and GRU from zero state. Save the resulting 16 × 32 values, 2 KiB in float32. No cue or answer enters this calculation.
2. Use the learned visual key from the [vm-00267 procedure](../00267-reserve/README.md). When the first valid clip matches, keep the branch choice and replace the GRU state immediately after that clip with the saved values. All detected histories here matched at the first clip. Leave every other history unchanged.
3. Process the actual cues and distractors with the unchanged GRU. Predict on the selected branch using the resulting state, the original Transformer forecast, the latest visual code and observed timing. Only the state differs from the baseline. The marker remains visible to the Transformer whenever it falls within its normal 24 frames.

The first batch of four new examples supplies the same recruitment opportunity as before. The old predictor's error triggers a search for a recurring visual pattern across those histories. The key was identical to vm-00267. Once recruited it matched all 24,000 training windows and all 1,536 open N histories, and zero old histories. The training procedure uses the new branch for the first group after recruitment. Evaluation at zero uses the original path for everything.

## Acquisition with exact retention

Base re-evaluates each [vm-00267](../00267-reserve/README.md) checkpoint with its original memory. Reset trains the same branch from the same starting weights with the familiar state and uses that state at evaluation. Familiar R scored 100% throughout, so each joint score below is also the N score. Joint hits have a denominator of 12,288 and each unseen gap has 2,048 paired cells.

| N windows | Base joint % | Reset joint hits | Reset joint % | Reset at 48 frames % | Reset at 64 frames % |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 0 | 0.00 | 0.00 | 0.00 |
| 500 | 0.43 | 5,644 | 45.93 | 43.80 | 48.19 |
| 3,000 | 1.62 | 12,286 | 99.98 | 100.00 | 100.00 |
| 6,000 | 1.31 | 12,288 | 100.00 | 100.00 | 100.00 |
| 12,000 | 2.53 | 12,288 | 100.00 | 100.00 | 100.00 |
| 24,000 | 1.36 | 12,288 | 100.00 | 100.00 | 100.00 |

The first saved checkpoint to pass the planned 95% joint and 90% per unseen delay was 3k. Its two misses both occurred at the shortest gap of 12 frames. No errors occurred at 6k, 12k or 24k. We checked the old forecasts at every checkpoint. The original scores remained 88.56% on A, 88.27% on D, 86.10% on joint A/D, 99.56% on the earlier order task and 47.07% on Discs food. These tasks test letter shifts, substitutions, first-page recall and locating food within two pixels at +8.

### Did an already trained branch benefit immediately?

We evaluated the two 24k checkpoints with each state setting. This adds two comparisons without additional training. The selector and the frozen predictor were identical in all four conditions.

| Condition | Familiar state during training | Familiar state during evaluation | Joint hits | Joint % |
| --- | --- | --- | ---: | ---: |
| Base | No | No | 167 | 1.36 |
| Only | No | Yes | 0 | 0.00 |
| Off | Yes | No | 14 | 0.11 |
| Reset | Yes | Yes | 12,288 | 100.00 |

The new state alone could not rescue a branch trained on the old features. The successful branch also relied on receiving the familiar state at prediction time. This isolates an interaction between the features supplied during learning and the ones available later.

## What changed inside memory?

For each setting we fitted separate linear classifiers on N training windows after the second cue and after the last distractor. These diagnostic classifiers predict the binary answer directly from the normalized state at a location. They share weights across locations and delays, with ridge penalty 1 and an unpenalized intercept. They never update the predictor. The distance columns measure mean Euclidean distance between raw 32-value states for two inputs differing only in cue order within N, or only in marker at a fixed order.

| Setting | Measurement | Paired N % | Individual N % | Opposite orders | Different markers |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | After cues | 99.70 | 99.85 | 0.9045 | 4.95204 |
| Base | After distractors | 23.56 | 60.42 | 0.0350 | 5.70759 |
| Reset | After cues | 100.00 | 100.00 | 2.3981 | 0.00025 |
| Reset | After distractors | 100.00 | 100.00 | 2.7383 | 0.00021 |

With the reset, opposite orders remained well separated after the gap. The states for matched R and N histories nearly coincided. That alignment is expected because the intervention gives them the same starting state and the subsequent images match. Their opposite answers are possible because the router retains the marker distinction outside the recurrent state. The probe scores alone would not establish that an image predictor can use this representation. The rendered forecasts provide that check.

## Scope and limitations

We ran one seed and one new continuation from the calibrated [vm-00266 Budget](../00266-loop/README.md) checkpoint. We inherited branch 0 and both Adam moments and clocks. Training used the same 24,000 N-only windows in shuffle 282, 6,000 batches of four at learning rate 0.0002 and the same sum of code and pixel mean squared errors. Only the 25,792 parameters of branch 0 could change. No old episode was used for an optimizer update. The procedure does retain a state from a familiar opening, along with the key for selecting the new branch.

This is a synthetic task with a constant marker, known episode boundaries, one opportunity to recruit at the actual switch and a spare branch. The rules share identical cue dynamics. We chose the familiar state explicitly. The experiment leaves open how to find or learn a useful state, how well the method scales to further rules, and whether it works when the new rule needs different information from memory. We used the established open tests. The closed exam stayed untouched.

## Reproduction

[Inputs](../dev/reserve_cache.py) · [State replacement](../dev/reset_model.py) · [Training](../dev/reset_train.py) · [Evaluation](../dev/reset_eval.py) · [Scoring](../dev/reset_scores.py) · [Probes](../dev/reset_probe.py) · [Audit](../dev/reset_audit.py) · [Independent checks](../dev/reset_checks.py) · [Media](../dev/reset_media.py)

Use the project environments, RTX 3090 and archived vm-00222, vm-00263, vm-00266 and vm-00267 data. Allow about 3.4 GiB for temporary features plus 0.4 GiB for outputs. The video shows the first pair with a 24-frame gap under each marker. Run from this directory.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00268` passed 18 tests. The cached inputs, every model and optimizer checkpoint, training traces, 14 forecast archives, scores, routing statistics, diagnostic probes, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Check whether clearing the state to zero after routing is enough. Compare that with learning a starting state from N prediction errors alone while protecting the old path. Keep the familiar state as a reference. This would tell us whether we need a saved state from a specific old context.
