# c/00121 · Can the visual selector learn through occasional wrong answers?

**Complete · 2026-12-29** · Source `c/00121` (`a5dd9e73`) · [Plan](../tasks/00112-selector-noise.md) (`7841838b`) · [Runner](../dev/selector_noise.py) · [Makefile](Makefile)

**Yes, given a known error rate and one possible change.** With
5% symmetric feedback noise, a selector tracking 24 possible
symbol assignments settled on the right map within **3–19
answers** on all 1,104 changed histories. It kept every unaffected
symbol correct throughout 671 of 672 eligible histories. It
never switched before the change or on stationary streams.

Restarting exact elimination also found the right map within 24
answers on all 1,104 changes. It later abandoned that map
2,259 times. Only **214** histories stayed correct from answer
24 onward. A check of just the first acquisition or final map
would miss most of the disruption. With clean feedback exact
elimination settled sooner and made fewer mistakes.

[Replay every question and decision](/home/user/data/research/column/exp_00121/001_selector_noise/comparison.html) · [All histories](/home/user/data/research/column/exp_00121/001_selector_noise/summary.json) · [The one temporary loss](/home/user/data/research/column/exp_00121/001_selector_noise/loss.json)

## Question and controls

[C120](../00120-selector-online/README.md) recovered a hidden
permutation from one correct end answer per question. A wrong
answer can permanently rule out the correct map. We tested
whether keeping several explanations alive could tolerate
wrong answers while preserving unaffected skills.

Each 40 × 40 board shows four striped markers. Two pictured
symbols request a pair to compare. The [C113](../00113-patch-logic/README.md)
reader processes overlapping 16 × 16 patches and compares two
groups of messages. The [C115](../00115-all-endpoints/README.md)
cue reader supplies the original addresses. The upper reader
from [C118](../00118-selector-rate/README.md) step 48 receives
only the two signed comparisons and board roles. It answers
**A only** or **B only** when just that board has a difference,
and **Equal** otherwise. All neural weights stay fixed.

For each of four fitted paths, generate a fresh stream of
192 questions by adding 100,000 to the C120 generation seeds.
The paths reuse two trained visual systems. Each question
samples one independent four-bit assignment per board. The
two requested pairs are from different families among
horizontal, vertical and diagonal. Each of the 24 cross-family
questions appears eight times with randomized pair order.

Test all 23 nonidentity permutations of the four addresses
shared between boards. First change the required answers on
question 17, 68 or 124. Also test no change. **Every input
pixel stays identical across these alternatives.** Predictions
are based on the active map's forecast from the frozen readers.
Only then reveal one answer. The selectors receive no change
indicator, symbol labels, marker truth or comparison targets.
The evaluator always scores the true answer.

Give each stream one clean copy and four noise draws. For
each answer independently, report the correct class with
probability 0.95 or either other class with probability 0.025.
Use each draw across all maps, dates and methods. There were
147 altered labels among 3,072 distinct feedback opportunities
(4.79%). The first 24 labels after each possible switch contained
47 corruptions in 1,152 positions. Of the 48 windows, 18 had
none, 17 had one, ten had two, two had three and one had four.
The 276 clean and 1,104 noisy changed histories reuse **four
streams and 16 noise draws**. They are dependent comparisons.

## Three decisions after feedback

| Method | Update for the next question |
|---|---|
| Wait | As in C120, start eliminating maps on the first contradiction and install only a unique survivor. Keep checking after installation. If all maps fail, freeze the current choice through the end and score every answer. |
| Retry | On an empty set, restart with every map compatible with the latest answer. If none fit, clear the evidence and wait for the next contradiction. Keep the current map until one survives. |
| Soft | Start with probability one on the original map. Before each observation transfer 1/192 of its remaining mass uniformly to the 23 other maps. Multiply each probability by 0.95 for a matching forecast or 0.025 otherwise, then normalize. Install a map at posterior probability ≥0.99. Otherwise retain the current choice. |

Soft sums evidence over a single switch at any past or current
question and the possibility of no change. New maps are absorbing
in this model. The active choice can still change again if the
evidence favors another map. Soft assumes the correct noise
rate on noisy data and the same 5% on clean data. Its prior
probability of no switch by the end is (191/192)¹⁹² ≈ 36.7%.
The evaluation uses one stationary case in 70 and three specific
switch dates. The other rules have no explicit noise model.
This compares the complete policies, including Soft's knowledge
of the channel and its choice of prior.

## Recovery and retention

**Stable by 24** requires the correct map at every state from
the 24th changed answer through the last update. Measure delay
through the answer that made recovery permanent. A map already
correct at the boundary and never lost gets delay zero. Delay
summaries condition on correct final maps and give median,
empirical 95th percentile and maximum. First hit means at least
one correct post-update choice in the first 24. Protection
requires every unchanged symbol correct at every state from just
before the first changed answer through the last update.

| Feedback | Method | Changes | First hit by 24 | Stable by 24 | Stable by 48 | Final correct | Delay | Protected |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Clean | Wait | 276 | 276 | 276 | 276 | 276 | 5 / 9 / 15 | 168/168 |
| Clean | Retry | 276 | 276 | 276 | 276 | 276 | 5 / 9 / 15 | 168/168 |
| Clean | Soft | 276 | 276 | 276 | 276 | 276 | 8 / 13 / 15 | 168/168 |
| Noisy | Wait | 1,104 | 151 | 151 | 151 | 151 | 4 / 7 / 10 | 514/672 |
| Noisy | Retry | 1,104 | 1,104 | 214 | 362 | 1,077 | 69 / 162 / 176 | 103/672 |
| Noisy | Soft | 1,104 | 1,104 | 1,104 | 1,104 | 1,104 | 8 / 14 / 19 | 671/672 |

**Wait** ran out of possible maps on every noisy history,
including all stationary ones. It emptied before the switch
in 943 changed histories. On 13 of those a prior false alarm
happened to select the later target. Wait gets credit for those
zero-delay outcomes. It made 145 post-switch map changes,
including seven wrong choices. It ended wrong in 953 histories.

**Retry** restarted 15,624 times in changed histories. Its
first post-switch change took a median four answers across
1,102 histories with a change. Its first correct state took
a median five. It installed 2,753 wrong maps after the switch
and left the correct map in 923 histories. Two were already
permanently correct at the boundary. It ended wrong in 27.
An early switch allows more chances for later disruption
than a late one.

**Soft** changed once in 1,103 noisy changed histories and
twice in one, with a median eight answers to its first change.
It never left the correct new map. After 24 answers the true
map had probability at least 0.99 in 1,103 histories and
0.98648 in one. That last choice had already crossed the
threshold and stayed installed. A high probability carries
no guarantee of correctness.

### A confident mistake

On start 11702, second noise draw, the two southern addresses
swapped at question 124. Feedback at 120 and 121 was wrong.
The first five answers after the change were all correct, yet
the true map and a rival made identical forecasts on all five.
At question 128 Soft put **99.07%** on the rival, which sent
the original NW, NE, SW and SE symbols to SW, NW, NE and SE.
The same rival reached 78.33% on the clean copy at that step.

Both untouched northern symbols were wrong for questions
129–131. All three predictions were wrong. After question 131
the true map reached 99.58% and took over. The [replay](/home/user/data/research/column/exp_00121/001_selector_noise/comparison.html)
opens at the wrong installation. Select the clean copy to
compare the same images. The [trace check](/home/user/data/research/column/exp_00121/001_selector_noise/check-loss.py)
compares both histories.

Across all 288 noisy swaps the two orderings of the untouched
pair gave 71,616 state checks. Wait missed 17,320, Retry
7,760 and Soft six. These are checks of both requested
addresses, even if a wrong route gives the right comparison.
No clean method missed any of the 17,904 such checks.

## True answer errors and false changes

| Feedback | Method | Before switch | First 48 after switch | Through end after switch | Stationary |
|---|---|---:|---:|---:|---:|
| Clean | Wait | 0 | 812 | 812 | 0 |
| Clean | Retry | 0 | 812 | 812 | 0 |
| Clean | Soft | 0 | 1,328 | 1,328 | 0 |
| Noisy | Wait | 10,143 | 27,315 | 65,048 | 507 |
| Noisy | Retry | 4,462 | 6,606 | 12,060 | 208 |
| Noisy | Soft | 0 | 5,708 | 5,708 | 0 |
| Clean | Questions | 18,952 | 13,248 | 34,040 | 768 |
| Noisy | Questions | 75,808 | 52,992 | 136,160 | 3,072 |

On the noisy first 48, Soft made fewer errors than Wait in
953 histories, tied in six and made more in 145. Against
Retry the counts were **529 / 149 / 426**. Aggregating by
stream and noise draw, Soft beat Wait on 16/16 masks and
Retry on 12/16. Retry had fewer errors on the subset with
uncorrupted first 24 labels. On clean data Soft tied the
other methods in 14 histories and made more errors in 262.
Allowing for noise delayed decisions even when all feedback
was right.

Before a switch, Wait changed falsely 299 times in 299 noisy
histories and Retry 3,082 times in 690. On the 16 stationary
noisy histories Wait changed five times on five histories,
ending correct on 11. Retry changed 127 times across all 16
and still ended correct on all 16. Soft made no false changes
in either period. No method made any false changes on clean
data, including the four stationary streams.

## Paired subgroups and decision

The three counts in each results column follow **Wait / Retry /
Soft**. Losses count histories where a symbol that should stay
fixed ever changed. Four moved meanings leave no symbol to
protect. The last column gives Soft's median, 95th percentile
and maximum stable delay. Grouping by start, switch date,
number of changed symbols and observed feedback reuses the
same histories.

### Noisy feedback

| Group | Changes | Stable by 24 | Errors in first 48 | Losses | Soft delay |
|---|---:|---|---|---|---|
| Start 11601 | 276 | 51 / 73 / 276 | 6,536 / 1,678 / 1,500 | 70 / 145 / 0 | 8 / 15 / 19 |
| Start 11602 | 276 | 6 / 71 / 276 | 7,666 / 1,612 / 1,401 | 60 / 124 / 0 | 9 / 14 / 17 |
| Start 11701 | 276 | 48 / 61 / 276 | 6,471 / 1,605 / 1,411 | 28 / 140 / 0 | 8 / 12 / 13 |
| Start 11702 | 276 | 46 / 9 / 276 | 6,642 / 1,711 / 1,396 | 0 / 160 / 1 | 8 / 12 / 15 |
| Switch 17 | 368 | 141 / 9 / 368 | 7,047 / 2,343 / 2,011 | 38 / 214 / 0 | 8 / 14 / 17 |
| Switch 68 | 368 | 5 / 59 / 368 | 10,012 / 2,028 / 1,852 | 60 / 192 / 0 | 8 / 14 / 18 |
| Switch 124 | 368 | 5 / 146 / 368 | 10,256 / 2,235 / 1,845 | 60 / 163 / 1 | 8 / 13 / 19 |
| Moved 2 | 288 | 42 / 51 / 288 | 6,642 / 1,654 / 1,449 | 74 / 260 / 1 | 9 / 14 / 18 |
| Moved 3 | 384 | 48 / 67 / 384 | 10,113 / 2,306 / 1,978 | 84 / 309 / 0 | 8 / 13 / 15 |
| Moved 4 | 432 | 61 / 96 / 432 | 10,560 / 2,646 / 2,281 | — | 9 / 14 / 19 |
| First 24 labels clean | 414 | 98 / 114 / 414 | 9,274 / 1,978 / 2,053 | 59 / 183 / 0 | 8 / 12 / 15 |
| First 24 include wrong label | 690 | 53 / 100 / 690 | 18,041 / 4,628 / 3,655 | 99 / 386 / 1 | 9 / 14 / 19 |

### Clean feedback

| Group | Changes | Stable by 24 | Errors in first 48 | Losses | Soft delay |
|---|---:|---|---|---|---|
| Start 11601 | 69 | 69 / 69 / 69 | 211 / 211 / 342 | 0 / 0 / 0 | 8 / 14 / 15 |
| Start 11602 | 69 | 69 / 69 / 69 | 198 / 198 / 326 | 0 / 0 / 0 | 8 / 14 / 14 |
| Start 11701 | 69 | 69 / 69 / 69 | 206 / 206 / 337 | 0 / 0 / 0 | 7 / 10 / 12 |
| Start 11702 | 69 | 69 / 69 / 69 | 197 / 197 / 323 | 0 / 0 / 0 | 8 / 11 / 12 |
| Switch 17 | 92 | 92 / 92 / 92 | 293 / 293 / 465 | 0 / 0 / 0 | 8 / 14 / 14 |
| Switch 68 | 92 | 92 / 92 / 92 | 230 / 230 / 421 | 0 / 0 / 0 | 8 / 12 / 15 |
| Switch 124 | 92 | 92 / 92 / 92 | 289 / 289 / 442 | 0 / 0 / 0 | 8 / 12 / 14 |
| Moved 2 | 72 | 72 / 72 / 72 | 192 / 192 / 341 | 0 / 0 / 0 | 8 / 14 / 15 |
| Moved 3 | 96 | 96 / 96 / 96 | 283 / 283 / 460 | 0 / 0 / 0 | 7 / 10 / 13 |
| Moved 4 | 108 | 108 / 108 / 108 | 337 / 337 / 527 | — | 8 / 13 / 15 |

**The registered test passed.** Clean Wait replicated recovery
and protection without false changes. On each start and feedback
condition Soft exceeded 95% stable by 24. In both conditions it
exceeded 99% protection and made no pre-switch or stationary
false changes. It beat Wait on noisy first-48 errors on every
start. Retry exposes how much of the difference depends on
whether a mistaken decision can be revised.

## Fresh held scenes and setup checks

At the end of each history, score 24 fresh scene pairs with
odd offset sums, all 256 assignments per pair and all 36
request combinations. Online scenes used even offset sums.
Check 192 individual addresses, 288 ordered requests, 73,728
same-family and 147,456 cross-family answers per final map.
Repeat with board roles exchanged. The held scores never
enter an update. All clean histories and all Soft histories
passed every check. Noisy changed totals below repeat the same
held examples with different selected maps. The role exchange
gave identical counts.

| Method | Correct addresses | Ordered requests | Same-family answers | Cross-family answers |
|---|---:|---:|---:|---:|
| Wait | 68,352 | 55,200 | 43,226,112 | 79,558,656 |
| Retry | 207,936 | 310,608 | 80,289,792 | 160,413,696 |
| Soft | 211,968 | 317,952 | 81,395,712 | 162,791,424 |
| Total | 211,968 | 317,952 | 81,395,712 | 162,791,424 |

All [222 admission checks](/home/user/data/research/column/exp_00121/001_selector_noise/evidence.json)
passed. A faulty reader could resemble feedback noise. The
[setup audit](/home/user/data/research/column/exp_00121/001_selector_noise/setup_verified.json)
required every marker, cue, ordered route and comparison
correct and all 27,648 online and 884,736 held upper answers
correct per role order. Each distinct map pair agreed on 96
or 128 of 256 assignments per cross-family question across
635,904 checks. The 40 possible noise draws gave the prescribed
38/1/1 counts per class. The pooled first 24 included corruptions
for each start and each switch date, and ten of 256 labels in
the first 16 questions were altered.

On a separate scripted exchange, impossible first feedback
immediately emptied Wait. Both Retry and Soft recovered while
keeping the untouched symbols correct. Soft retained its
predicted prior when every candidate disagreed. All three
kept identity on the stationary fixture.

## Costs, review and reproduction

Per question the frozen readers used 32 patch evaluations,
12 pair comparisons, four cue reads and 36 upper evaluations
to obtain 24 alternative forecasts. An extra 36 upper calls
checked swapped roles. The 768 distinct questions supplied
18,432 forecasts shared across replays. There were 920 lower,
474 cue and 467 upper parameters. Beyond a fixed mapping
table and active index, Soft uses 24 probabilities. The other
rules use 24 booleans and control flags.

Across 1,400 replays per method, including trace collection,
Wait took 0.547 CPU seconds, Retry 1.630 and Soft 2.868. The
main run took 8.39 CPU seconds and 20.76 wall seconds using
one compute thread, excluding setup and the separate audit.

A [second implementation](../dev/check_selector_noise.py) by
the same author reconstructed the pixels, reader forecasts,
feedback, exact survivors, hard choices and final scores. It
summed likelihoods in log space over every possible switch
time including the current question. The [main audit](/home/user/data/research/column/exp_00121/001_selector_noise/run_verified.json)
checked 806,400 predictions, 810,600 map states, 6,484,800
posterior entries and 65,470,464 held answers per role order
across 296 distinct start, target and final-map combinations.
Maximum posterior disagreement was 4.78 × 10⁻¹⁴ or less
against a limit of 10⁻¹⁰. All decisions agreed. All 85 tests
passed, including [seven new tests](../dev/test_selector_noise.py).
[Chromium checks](/home/user/data/research/column/exp_00121/001_selector_noise/page.log)
covered the [offline viewer](../dev/selector_noise_view.py)
on all 1,400 histories and widths from 320 to 1,280 pixels.

Run `make test verify view` here for the archive. A separately
authorized repeat uses a fresh absolute `OUT` throughout.
Run `make setup`, admit its evidence with the [pinned specification](../tasks/00112-selector-noise.json)
and use `make run verify view`. The [run record](/home/user/data/research/column/exp_00121/001_selector_noise/run.json)
gives software and runner hashes. The [table calculations](/home/user/data/research/column/exp_00121/001_selector_noise/review-metrics.py)
read the recorded outputs. The closed exam stayed sealed.

The adaptation here is a probability update over a supplied
vocabulary. It depends on reliable frozen readers, a single
shared permutation and a specified independent error process.
The result leaves repeated changes, correlated errors,
unreliable visual predictions and unknown symbol sets open.
