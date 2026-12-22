# vm-00274 · Can a weak background cue speed up switching?

**Complete · 2026-12-21.** Source `exp/vm-00274` · [Plan](../tasks/00289-band.md) · [Previous experiment](../00273-bursts/README.md) · [Makefile](Makefile)

**The cue helped identify real changes sooner, but the shortcut cost more errors than it saved on the long stream.** Using a second visual signal cut average switching time from 165.1 to 112.7 frames. It saved 224 letter errors on genuine changes and caused 704 through false switches. I would keep the four-win default for this stream.

[Watch three switching decisions](/home/user/data/research/visual-motor-agent/exp_00274/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00274/images/accuracy.png) · [Live counts](/home/user/data/research/visual-motor-agent/exp_00274/visits.json) · [Held-out scores](/home/user/data/research/visual-motor-agent/exp_00274/summary.json)

![Cost of switching with a correlated, shuffled or ignored background cue](images/accuracy.png)

## The live comparison

Rules R and N have identical opening letters and give opposite answers to the same pair of cues. Both prediction paths are available once learned. After the model commits a prediction, the other path can win if the selected path's error is high and the alternative has strictly lower error on the displayed outcome.

- **Four** uses the [vm-00273](../00273-bursts/README.md) rule of four consecutive wins before switching.
- **Aligned** switches after two wins if the background cue supports the challenger on both. Otherwise it waits for four.
- **Shuffled** applies the same shortcut after shuffling the strips between examples. This keeps the same set of pixels and removes the intended timing relationship.

After the first 6,000 clean examples, 32,508 R/N examples contained 11 real changes. There were 65 bursts of two misleading outcomes and 65 of three. Each misleading outcome showed precisely the answer expected under the opposite rule. The controller commits its forecast before seeing the outcome. We score the 16 letters in the seventh predicted frame offline against the original rule.

| Policy | Real changes resolved in two wins | Mean examples to switch | Mean frames | Within 100 frames | False switches | Letter errors / 520,128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 0/11 | 4.00 | 165.1 | 0/11 | 0 | 706 |
| Aligned | 7/11 | 2.73 | 112.7 | 5/11 | 12 | 1,186 |
| Shuffled | 0/11 | 4.00 | 165.1 | 0/11 | 31 | 2,706 |

A switch takes effect on the next forecast. We count the input and all eight outcome frames through the decision. Each complete training example takes 32, 36, 44 or 52 frames. The 100-frame column is a reference only. Aligned saved 31.7% of the elapsed frames at real changes and made 56.2% fewer letter errors than Shuffled. It met the planned test for useful timing information. It failed the separate adoption test because Four made 480 fewer errors.

## Where the errors came from

| Policy | Letters missed at real changes | From doubles | From triples | Other | False switches on doubles / triples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four | 704 | 0 | 0 | 2 | 0 / 0 |
| Aligned | 480 | 288 | 416 | 2 | 6 / 6 |
| Shuffled | 704 | 864 | 1,136 | 2 | 16 / 15 |

Only 14 wrong forecasts were saved on genuine changes. Aligned incorrectly left the right path on 12 bursts and made 44 wrong forecasts before recovering. On six doubles the wrong path lasted two or four examples. On six triples it lasted three or five, including the last misleading example. Of the 704 letters missed because of these bursts, 608 were on subsequent clean examples. Shuffled missed 1,760 letters on those clean examples.

The aligned cue pointed the wrong way on 8,230 of 32,508 R/N examples (25.32%). On 12 bursts it was wrong on both opening outcomes. These account for all 12 false switches. It was wrong four times in the 22 examples opening the 11 real changes. The shuffled cue was wrong on 47.10% of all R/N examples and 17 of those 22. R and N occur at unequal rates, so shuffling need not yield exactly 50%. We used one shuffle. Its performance at just 11 boundaries should be treated cautiously.

## How the two signals meet

The first stream retains the frozen visual encoder, Transformer and decoder. R and N both start with e. The model uses the order of two letter cues before a distraction to predict m or n. N reverses R. S opens with g and predicts o or p. A, D and first-page recall O interrupt the stream. Discs is evaluated separately. We use the same 42 visits, 63,000 training examples, seed 1 vm-00266 Budget start, 325 misleading outcomes and immediate credit rule as vm-00273.

The second stream is a two-row band along the bottom of the 64 × 64 opening image. One half has random intensities from 22 to 29 and the other from 38 to 45. The left half is brighter with probability 75% in R and 25% in N. We draw independently for every example. Other tasks get a fair draw. We split off the band and restore the blank edge for the existing encoder. Discs uses the separate band alongside its full frame. The brightness comparison is hand-coded. The controller learns the association between brightness and path from its own successful predictions.

All policies spend the first 6,000 examples using Four. A separate counter for each recognized opening and selected path counts low-error predictions and how often the right side was brighter. The controller requires at least 32 such examples per path and a difference of at least 20 percentage points. For the shared opening, the right side was brighter on 270/1,068 (25.28%) trusted predictions by the frozen path and 296/411 (72.02%) by the learned path. That difference made a brighter right side support the learned path. The S opening had 751 trusted examples for its learned path and none for the frozen path, so it remained ineligible.

We freeze the counts at 6k. Four ignores them. Shuffled permutes complete strips among the remaining R/N examples and separately among held-out R/N examples. No controller sees the rule name, clean target, burst flag or change boundary. A shortcut is available only at the second consecutive challenger win on the same opening. A tie, incumbent win, completed switch or low error clears pending evidence. Other openings leave it intact. No cue alone can change the selected path.

The threshold is four times the mean of the combined code and pixel errors over the last 1,024 updates of the original Budget calibration. Training assignments still use the immediate comparison, with updates in groups of four. All three runs made identical assignments and had identical predictor weights, optimizer moments, learned recurrent starts and pending training queues at all nine checkpoints. All sent 104 reversed R examples to the N learner and missed 221 N examples. These are disagreements with the true source. The reversed R examples have valid N answers. The experiment establishes a routing effect and provides no evidence that the cue protects learning.

## What happens when the rule changes frequently?

At nine checkpoints we paused learning and tested the same model twice. One test had clean feedback, the other 48 reversals in 12 doubles and eight triples. Each test started from that policy's saved choices and evidence counts. The final tests had 48 changes of the required R/N path, including the initial switch from the saved N choice to the first R block.

Each of 12,288 cells gets joint credit only when both cue orders are correct on R, N and S. Individual errors count all 49,152 R/N letters. The 48- and 64-frame columns give joint accuracy with unseen distraction lengths inside the input. Those scores include switching errors as well as any failures to remember cue order.

| Feedback at 63k | Policy | Joint % | At 48 frames | At 64 frames | Letter errors |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | Four | 93.750 | 93.750 | 93.750 | 3,072 |
| Clean | Aligned | 94.531 | 93.750 | 94.531 | 2,304 |
| Clean | Shuffled | 93.880 | 93.750 | 93.750 | 2,688 |
| Bursts | Four | 93.750 | 93.750 | 93.750 | 3,072 |
| Bursts | Aligned | 93.229 | 90.625 | 92.969 | 2,528 |
| Bursts | Shuffled | 91.927 | 89.062 | 93.750 | 3,040 |

With bursts, Aligned switched early on 24 of 48 genuine changes. It saved 48 wrong choices on those transitions and added 14 wrong choices elsewhere. That saved 544 individual letters against Four. Four still had higher joint accuracy. Its errors were concentrated at the starts of blocks. An early switch can save individual letters without recovering every answer in a joint cell, while a false switch can spoil additional cells elsewhere.

None of the three policies reached the prior 95% joint target. At 63k only Shuffled with bursts missed the 90% target at an unseen delay. All scored pixels on the 3,328 familiar A/D/O/Discs histories were preserved. For perspective, immediate switching in [vm-00273](../00273-bursts/README.md) made only 1,536 individual errors on the same frequently changing burst test. This cue does not settle the choice of switching rule across environments.

## Limits and verification

This is a one-seed test with synthetic, independently varying brightness. The comparison uses a hand-separated second channel and a known clean calibration period. It tests whether a controller can learn to use a cue's timing. It leaves open whether an end-to-end system could find the cue, track changes in its reliability or avoid mistaking persistent interference for a genuine change. The human-readable rule labels, clean scoring truth and burst positions are only available to the generator and scorer. The closed exam was not used.

We checked every generated strip and shuffled position, the control against vm-00273, decisions from saved controller states, training assignments and counts, optimizer checkpoints and rendered results. Independent readers verified live and held-out scores from the raw predictions.

[Stimulus](../dev/band_data.py) · [Controller](../dev/band_model.py) · [Run](../dev/band_run.py) · [Training](../dev/confirm_train.py) · [Evaluation](../dev/confirm_eval.py) · [Live scores](../dev/band_live.py) · [Checks](../dev/band_checks.py) · [Audit](../dev/band_audit.py) · [Media](../dev/band_media.py)

Use the project's Python environments, an RTX 3090 and the archived results for vm-00222, vm-00263, vm-00266, vm-00271 and vm-00273. Allow 9 GiB of temporary space for features and 3 GiB for results. From this directory run the following commands.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00274` passed 77 tests. The cached inputs, every model and optimizer checkpoint, training traces, 54 forecast archives, scores, routing statistics, live forecasts, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Change just the shortcut. Require the first three consecutive challenger wins to have three supporting strips, then switch one outcome early. Otherwise wait for four wins as before. A double cannot trigger this shortcut from a fresh streak. Compare letters saved on real changes with letters lost to false switches and recovery on the same two schedules. Keep Four as the default until a change beats it on the long stream.
