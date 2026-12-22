# Task 00354 · What if a new rule disagrees with D on only three letters?

A full bank should refuse an unsafe assignment. [vm-00337](../00337-relative/README.md) refused a completely different substitution on the old replayed routing trace. Test a much closer sixth world. We need to know whether a slight change slips through, whether the private predictor can learn the change and whether it loses the old answers exactly where the rules differ.

## Hold everything except the incoming task fixed

Independently continue vm-00337 Cede at 48k. This starts from the same state as [vm-00338](../00338-circuit/README.md). Keep all training and reading mechanisms unchanged. Use the first 31 context frames from the tail of the same Breakout recording, then 48k ticks of rule F. Construct F by swapping the first two entries of the fixed 16-element cycle defining D. Both use the same 16-letter alphabet, 4 by 4 board, font, seven-tick hold and no world label. Check that exactly three of the 16 successors differ. Generate 96 boards of 500 ticks with seed 354 and phases drawn with seeds [354, index, 1]. Do not reuse open pages.

At evaluation use the same final observed boards and phases as the D tests, replacing their histories and futures with ones obeying F. Include all previous open scores. Compute F accuracy, D accuracy and, separately, accuracy for each rule on the 2,688 conflicting cells. The primary new measure is the fraction on those cells where both D and F are answered correctly on their respective histories. Also measure D on unchanged cells. Record the slot used to read and to learn, false admissions, live and permanent changes, and how the D key moved. Keep the closed exam sealed.

## Decisions

Read at 0, 500, 3k and 6k. End at 6k if either the old conflict score on D has lost over 20 points, no pure update has become permanent, or both the new F conflict score and the paired score are under 20%. Otherwise continue to 12k, 24k and every 4k through 48k. Require 60% paired on the conflicting letters at every late reading, with 60% A+D, 80% D and E, 45% food and 70% paddle. Report ball hits independently, using the same detector. Classify a stable old predictor with persistent abstention as protection only. Check generation, routing, transfer state, sample training, forecasts and scores independently. Record an illustrative movie. No revised policy in this experiment.
