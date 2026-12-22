# vm-00275 · Should a shortcut need three supporting observations?

**Complete · 2026-12-21.** Source `exp/vm-00275` · [Plan](../tasks/00290-three.md) · [Previous experiment](../00274-band/README.md) · [Makefile](Makefile)

**The three-win shortcut improved on the two-win shortcut on the long stream. Its advantage over simply waiting for four was small.** Requiring a third confirming visual cue cut false switches from 12 to 1 and saved 512 letter errors compared with Two. Against Four, Three saved six wrong forecasts at real changes and lost four recovering from one false alarm. That leaves a benefit of two forecasts, or 32 letters out of 520,128.

[Watch the switching decisions](/home/user/data/research/visual-motor-agent/exp_00275/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00275/images/accuracy.png) · [Live comparison](/home/user/data/research/visual-motor-agent/exp_00275/visits.json) · [Held-out scores](/home/user/data/research/visual-motor-agent/exp_00275/summary.json)

![Switching time, cost of false alarms and held-out predictions for the two shortcuts and controls](images/accuracy.png)

## Live results on the conflicting rules

The controller can choose between two paths that give opposite answers. Four requires four consecutive wins by the challenger. Two and Three can switch sooner if a faint background strip independently favors the challenger on every one of the first two or three wins respectively. Shuffled Three breaks the intended timing of that cue while preserving the same set of strips.

After the 6,000 clean examples, the stream contained 32,508 R/N forecasts, 11 genuine rule changes and 130 bursts of misleading feedback. The underlying rule remained stable during each burst. We include the cost of all changes and all recovery periods.

| Policy | Early switches at real changes | Mean examples | Mean frames | False switches on doubles / triples | Wrong prediction paths | Letter errors | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 0/11 | 4.00 | 165.1 | 0 / 0 | 44 | 706 | 99.864% |
| Two | 7/11 | 2.73 | 112.7 | 6 / 6 | 74 | 1,186 | 99.772% |
| Three | 6/11 | 3.45 | 143.6 | 0 / 1 | 42 | 674 | 99.870% |
| Shuffled Three | 0/11 | 4.00 | 165.1 | 0 / 6 | 68 | 1,090 | 99.790% |

For genuine changes we count the full input and eight outcome frames through the switching decision. The new path is available for the next forecast. The wait for Three was 120–208 frames. None of its 11 switches fell within 100 frames, which we treated as a reference only.

### The one false switch

Three rejected all 65 doubles. In one of 65 triples, the first three strips and all three outcomes agreed on the wrong explanation. The burst began at example 18,517 in R. The controller switched after 18,519 and first used the wrong path at 18,520, just as the feedback became reliable again. All four of the resulting wrong forecasts were on clean examples. Recovery took 180 frames and cost 64 letters.

| Policy | Wrong forecasts at real changes | During misleading feedback | During the next eight clean examples | Other letter errors |
| --- | ---: | ---: | ---: | ---: |
| Four | 44 | 0 | 0 | 2 |
| Two | 30 | 6 | 38 | 2 |
| Three | 38 | 0 | 4 | 2 |
| Shuffled Three | 44 | 0 | 24 | 2 |

Each wrong path cost all 16 letters. Relative to Four, Three saved 236 frames of waiting at genuine changes, but spent 180 frames on the wrong path after the false switch. The net difference in time on the wrong path was 56 frames.

Relative to Two, Three gave up eight forecasts at real changes and saved 40 during bursts and recovery. The per-example cue was identical. Of the first 33 cues across the 11 changes, eight pointed the wrong way with the original timing and 24 after shuffling. No change in the shuffled run had three correct initial cues. This was one shuffle of 11 changes.

## What we changed

Each R/N example opens with a 64 × 64 page, followed by two cue pages, distracting pages and eight outcome frames. On the shared opening R and N require opposite answers to the same two cues. Each example requires a 16-letter forecast. One prediction path uses the frozen predictor and the other a learned readout and recurrent starting state. The model makes its choice before seeing the outcome. A challenger wins if the selected path exceeds the error threshold and the alternative predicts the observed outcome more accurately.

During the first 6,000 clean examples, the controller learned which side of a two-row strip tended to be brighter for each path's successful predictions. Thereafter the association was fixed. In R the left side is brighter with probability 75%. In N the right side is brighter with probability 75%. The controller reads the brightness comparison separately. The ordinary image encoder gets the original background. No rule label or change notice goes to the controller.

- **Four** always waits for four consecutive challenger wins on the same opening.
- **Two** is the earlier [vm-00274](../00274-band/README.md) run. It can switch after two consecutive wins if both strips support the challenger.
- **Three** can switch after three consecutive wins if all three strips support the challenger.
- **Shuffled Three** uses the same three-win shortcut on the prior time shuffle of the same strips.

Each shortcut has one opportunity per streak. A mismatch means waiting for the fourth win. A low error, tie, incumbent win or completed switch resets the streak. An unrelated opening leaves the evidence in place. The controller stores one bit per opening to remember whether every win in progress had visual support. Training credit still uses the immediate comparison. In the result files Three is called Aligned and Shuffled Three is called Shuffled.

We repeated the seed 1 vm-00266 Budget start, 42 visits and 63,000 training examples of vm-00274. We regenerated Four and verified agreement with its earlier run. We used the archived Two scores directly. Both runs have the same strip pixels, shuffle, original images, visit order and 325 misleading outcomes. A burst swaps m and n throughout the eight outcome frames so the feedback perfectly imitates the opposing rule. There are at least eight clean examples on either side. Scoring uses the underlying truth at future frame seven.

## Why such a small margin is plausible

Consider an idealized case in which the two paths already know their rules, every reversal gives a confident win to the other path, and visual cues are independently right 75% of the time. This is an accounting estimate for this particular benchmark.

- A real change supplies three correct cues with probability 0.75³, about 42%. Each shortcut saves one wrong forecast. Across 11 changes that gives about 4.64 forecasts saved on average.
- A double ends too soon to fool Three from a fresh streak. A triple supplies three wrong cues with probability 0.25³, or 1/64. Across 65 triples that gives about one false switch on average.
- After that false switch the controller waits three clean examples if the next three cues are all right and four otherwise. The expected cost across all 65 triples is 65 × (1/64) × (4 − 0.75³), about 3.63 wrong forecasts.

The expected difference under these assumptions is only about **one forecast** in favor of Three. One additional false switch could easily overturn a small observed advantage. This calculation uses the stipulated cue reliability and event counts, without any additional seeds. It does not predict costs for persistent errors, a less accurate predictor or overlapping changes and bursts.

## Frequent switches in the held-out test

At nine checkpoints from 0 to 63k, we froze the weights and restarted the controller from the same saved state before each of two tests. One received clean outcomes. The other had 48 misleading outcomes grouped into 12 doubles and eight triples. Both scored the original answers.

Joint credit requires all six answers for one cell across both cue orders of R, N and the distinct rule S. The denominator is 12,288 cells. The individual error count covers 49,152 R/N letters. The 48- and 64-frame columns test longer distractions inside the input. They include the cost of switching along with any mistakes in remembering the cues.

| Feedback at 63k | Policy | Joint % | At 48 frames | At 64 frames | Letter errors |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | Four | 93.750 | 93.750 | 93.750 | 3,072 |
| Clean | Two | 94.531 | 93.750 | 94.531 | 2,304 |
| Clean | Three | 93.750 | 93.750 | 93.750 | 2,800 |
| Clean | Shuffled Three | 93.750 | 93.750 | 93.750 | 3,040 |
| Bursts | Four | 93.750 | 93.750 | 93.750 | 3,072 |
| Bursts | Two | 93.229 | 90.625 | 92.969 | 2,528 |
| Bursts | Three | 93.229 | 90.625 | 93.750 | 2,896 |
| Bursts | Shuffled Three | 93.750 | 93.750 | 93.750 | 3,040 |

The final test had 48 genuine changes, including the switch from the saved N choice to the first R block. Three saved 17 forecasts at real changes. Two misleading triples still fooled Three. Each cost three wrong choices during recovery. That left a net gain of 11 forecasts, or 176 letters, versus Four under bursts. Two beat Three by 368 individual letters in this test. The long stream had many more bursts per genuine change, so avoiding false switches mattered more there.

Why did Three sometimes save letters without improving joint accuracy? A switch after three wrong forecasts saves the fourth. The third and fourth belong to one pair of cue orders. The wrong third forecast already lost joint credit for that pair. A separate false alarm can lose additional pairs elsewhere. Even Shuffled Three had a better joint score than Three under bursts, despite missing more letters. No policy reached 95% joint accuracy. At 63k all reached 90% at each unseen delay.

## Decision

Three met the criteria for this stream. It improved the mean delay compared with Four, made fewer false switches and letter errors than Shuffled Three and Two, and reduced total live errors relative to Four. All 3,328 familiar A/D/O/Discs test histories retained their scored pixels. Three is a candidate for the long stream. The observed advantage over Four is too small to treat as robust from one seed. Two remains faster and had fewer individual errors in the frequent-change test.

The three policies and the archived two-win comparison assigned the same examples to training. The predictor weights, optimizer moments, recurrent starts and unfinished training queues matched at every saved checkpoint. The changes in error came from choosing the active predictor. The controller still assigned 104 reversed R examples to the N learner and omitted 221 reversed N examples. Each reversed R example is a valid N answer, so this alone does not establish that learning was damaged.

## Verification and scope

The frozen vision, shared Transformer, readouts, optimizer and four-example updates follow vm-00274. In the first 6,000 examples the selector only counted low-error predictions, with a minimum of 32 per path and a required 20 percentage point difference for the visual association. The counts were then frozen. This is one seed with a synthetic cue and one timing shuffle. The controller learns the cue association during calibration. It does not discover where to look or track changes in reliability. A separate controller compares the two halves of the strip. The closed exam was not opened.

[Stimulus](../dev/band_data.py) · [Controller](../dev/band_model.py) · [Runner](../dev/band_run.py) · [Training](../dev/confirm_train.py) · [Evaluation](../dev/confirm_eval.py) · [Live scores](../dev/band_live.py) · [Audit](../dev/band_audit.py) · [Checks](../dev/band_checks.py) · [Media](../dev/three_media.py)

Use the project Python environments, an RTX 3090 and the archived results of vm-00222, vm-00263, vm-00266, vm-00271, vm-00273 and vm-00274. Allow 9 GiB for temporary features and 3 GiB for results. From this directory run the following commands.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00275` passed 108 tests. The cached inputs, every model and optimizer checkpoint, training traces, 54 forecast archives, scores, routing statistics, live forecasts, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Keep the learned predictor and stream fixed. Repeat only the cue draws and shuffles across independent seeds to measure how often Three beats Four and how much the answer depends on a single false alarm. Check that training assignments stay identical before reusing any predictions. Report the distribution of errors and frames lost across both switching schedules.
