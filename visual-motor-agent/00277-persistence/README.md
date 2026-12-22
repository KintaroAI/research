# vm-00277 · Can one controller adjust its waiting time?

**Complete · 2026-12-21.** Source `exp/vm-00277` · [Plan](../tasks/00292-persistence.md) · [Previous experiment](../00276-draws/README.md) · [Makefile](Makefile)

**The controller learned when to be cautious, but its response lag cost nearly all the benefit.** Compared with always allowing the two-win shortcut, Adaptive saved 110.1 letters in stable periods and lost 100.9 during rapid changes. It won 60 of 128 draws, tied on 11 and lost on 57. The planned criterion was at least 96 wins.

[Watch two decisions and the full comparison](/home/user/data/research/visual-motor-agent/exp_00277/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00277/images/accuracy.png) · [Summary](/home/user/data/research/visual-motor-agent/exp_00277/summary.json) · [Draws](/home/user/data/research/visual-motor-agent/exp_00277/draws.json)

![A single controller tracks changes in pace and nine policies are compared on 128 matched schedules](images/accuracy.png)

## Making the comparison fair

The earlier two schedules differed in training, content, noise and timing. Here we froze the same two paths from vm-00276 for all 3,072 open R/N examples. They give opposite answers to identical histories. Each draw uses each example once, in pairs with both cue orders. We randomized the order of pairs within each rule. Both paths are correct on all 16 letters when selected for their own rule. This makes the test sensitive to selection errors.

Each stream has four uninterrupted periods of 768 examples. Every period splits evenly between R and N and starts with a change to R after N. In stable periods there are two changes including that first one. Rapid periods have 24 changes with variable visit lengths. Each period contains 12 double and 12 triple bursts of misleading feedback separated from other bursts and changes by at least eight clean observations. We varied the presentation, burst locations and visual cues across 128 draws, half starting with each pace. All policies in a draw saw the same episodes. We kept 100 frames as a timing reference.

A two-row peripheral strip favors the right path with 75% probability. Its direction is learned on the same first 6k live examples as before, with new strip draws. Only the controller sees this extra channel. The state carries through all four periods. No period boundary or rule label is given to the controller. Informed is the single exception, a diagnostic with access to the current pace.

## The controller

The controller chooses a path before the outcome. When its prediction error exceeds the threshold and the challenger predicts the observed outcome better, the challenger wins. A switch affects the next forecast. Two and Three require matching visual support on every win in the initial streak to switch early. Otherwise both wait for four wins. The plain rules ignore the strip.

Adaptive keeps a second, four-win choice internally. Whenever a challenger wins twice against that choice, the controller checks whether it also wins the next two comparisons. Only then is the outcome of the attempt recorded. This continues even if the main choice has already switched. Keeping the four-win reference independent of those choices prevents an early switch from counting its own reversal as a new challenge.

If at least three of the last eight completed attempts persisted, Adaptive allows the Two shortcut. It starts with no positive evidence and holds its decision throughout each streak. Shuffled uses the same policy with the strip timing randomly permuted across R/N. Informed selects Four in stable periods and Two in rapid periods. Informed is one reference for the benefit of responding to the pace.

## Results

Means across 128 draws. Each stream has 49,152 letters at future frame seven. Delay includes the feedback completing each of 52 genuine changes. Frames wrong includes all forecasts on the wrong path, including recovery. False switches move the controller away from the correct path.

| Policy | Letter errors | False switches | Mean delay in frames | Frames wrong |
|---|---:|---:|---:|---:|
| One | 4,672.0 | 96.00 | 52.9 | 15,408 |
| Plain two | 5,504.0 | 96.00 | 105.9 | 18,197 |
| Plain three | 4,800.0 | 48.00 | 158.6 | 15,834 |
| Four | 3,328.0 | 0.00 | 211.3 | 10,988 |
| Two with cues | 2,742.0 | 6.30 | 152.1 | 9,045 |
| Three with cues | 3,025.6 | 0.80 | 189.1 | 9,987 |
| Adaptive | 2,732.8 | 3.21 | 162.3 | 9,010 |
| Shuffled | 3,773.2 | 12.30 | 189.6 | 12,475 |
| Informed | 2,636.1 | 3.09 | 156.5 | 8,692 |

The main result is a near tie. Adaptive saved 9.25 letters with a paired Monte Carlo standard error of 9.68 and 35.4 frames on average relative to Two, the best fixed rule on individual errors. Across the 64 draws starting stable it saved 22 letters. Across the other 64 it lost 3.5. The groups use different random draws. Adaptive captured 8.7% of the mean saving achieved by Informed over Two.

### Where was the time lost?

| Pace | Share of observations allowing the shortcut | Errors with Two | Errors with Adaptive | Excess errors in the first 128 examples of each period | Excess in the remainder |
|---|---:|---:|---:|---:|---:|
| Stable | 11.9% | 361.9 | 251.8 | −3.1 | −107.0 |
| Rapid | 90.6% | 2,380.1 | 2,481.0 | +92.9 | +8.0 |

The two rapid periods together cost 100.9 extra letters against Two. Of those, 92.9 were in the first 128 examples of each period, a sixth of the available time. That includes starting without evidence when rapid came first. Adaptive allowed the shortcut at only 377 of the 1,151 genuine rapid changes in those early examples (32.8%), compared with 4,928 of 4,993 later (98.7%). Adaptive allowed the shortcut on 86.3% of genuine changes in rapid periods and 37.1% in stable periods.

**Decision** — keep Two as the fixed comparison on this mixed schedule. The controller beat the shuffled control and reduced mean errors and frames against all fixed rules, but missed the paired win criterion. The 128 schedules use one learned pair and the same library of images. The visual strip is supplied externally. Feedback always favors exactly one path, and corruption never lasts four examples. This test measures the cost of switching among fully trained paths. It cannot establish an improvement in learning or resistance to forgetting.

## Verification and reproduction

[Stimuli](../dev/persistence_data.py) · [Controller](../dev/persistence_model.py) · [Replay](../dev/persistence_run.py) · [Scores](../dev/persistence_scores.py) · [Audit](../dev/persistence_check.py) · [Media](../dev/persistence_media.py)

We checked identical input pixels and candidate forecasts across R/N and exact reversal of all eight target frames. During bursts the opposing example supplies the feedback losses. At the 48 previously corrupted examples the separately evaluated costs agreed within 0.000001, with identical threshold decisions. Scoring always uses the original candidate glyphs against the underlying rule.

A separate event calculation reproduced all 3,538,944 choices using the isolated change and burst times. Independent checks also verified the evidence windows, paired controls, schedules and scored letters. The closed exam stayed unopened. With the CPU project environment and vm-00276 results, run from this directory.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00277` passed 79 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Keep the four-win reference. Temporarily predict with the challenger after two visually supported wins, and return to the reference on the first contradictory outcome before confirmation. This could reduce recovery costs while keeping early switches available. Include bursts longer than three and test whether this remedy depends on the current separation between errors and changes.
