# c/00067 · Should a receiver switch schedules when every pair is demoted?

**Complete · 2026-12-28** · Source `c/00067` (`97381f74`) · [Plan](../tasks/00058-demoted-pairs.md) · [Model](../dev/demoted_pairs.py) · [Reproduce](Makefile)

**No. Close this schedule comparison and keep Count as the reference.**
The local switch reduced errors relative to Count after extended sensor
noise, but Wait did better overall. Across 57,344 live predictions
with visible inputs and Adjusted wiring, Local
made **3,277** errors, Count **3,764** and Wait **3,187**. Local beat
both fixed schedules in aggregate on four fresh seeds, with a reversal
on seed 6703. On the ten original seeds it trailed Wait on all four
primary measures.

**The trigger mostly reflected earlier noise.** After extended noise,
every visible Adjusted receiver used Wait when copies separated. Wait
remained active on 89% of live steps. With shorter noise, every receiver
that had kept the correct inputs used Count throughout. Across 67 losses
of a correct leader in both conditions, **the schedule never changed on
the step immediately following the loss**.

[Inspect the switch and predictions](/home/user/data/research/column/exp_00067/001_demoted_pairs/comparison.html) · [Results](/home/user/data/research/column/exp_00067/001_demoted_pairs/summary.json) · [New histories](/home/user/data/research/column/exp_00067/001_demoted_pairs/evidence.json) · [Original controls](/home/user/data/research/column/exp_00064/003_waiting_pairs/evidence.json)

## A switch that stays on

Try **3202, Long, visible, six flips, Adjusted, receiver 8**. This
receiver lost a correct leader in [C63](../00063-noisy-practice/README.md).
Local first chose a different challenger from Count at 180. It used Wait
for 194 of 256 practice scenes and all 256 live scenes. During recovery
that changed the challenger Count would have picked from the same state
on 183 steps.

Local lost the original AND twice, after scenes 540 and 557. It returned
after the first loss, then failed to recover after the second, despite a
recheck five scenes later. Local made 24 live errors, Count 20 and Wait
zero. Wait had already differed from Local at 129. Two schedules can use
the same rule for the whole recovery period and enter it with different
votes and priorities.

## What each receiver sees

Each of eight receivers predicts AND of adjacent originals on an
eight-source ring. Eight copies and eight strong rhythm decoys bring the
population to 24. The probability of an
active original alternates between ¼ and ¾ every 16 scenes. For a
decoy those rates are 1/32 and 31/32. A hidden control uses an
inaccessible target ring with the same rhythm. Independently flip
each even-indexed original with 25% probability and show its copy
the same flipped bit. Compute ground truth
before observation errors. **Short** ends those errors at scene 128.
**Long** continues through 384. At 385 copies start varying independently
and inputs are reliable in both conditions.

Through 128 preserve [C64](../00064-waiting-pairs/README.md) exactly.
The main method, Adjusted, measures association with reported targets
within high and low activity among the other senders. Keep four senders
and their six pairs at 128. Preserve their votes, error counts and
[reserve](../dev/error_reserve.py). Each receiver checks the leader and
one challenger, predicts, then receives one bit of correctness. Use clean
reports or six flips per receiver over 640 scenes. No source roles, masks, evaluation
labels or switch cues enter the learner. Score every forecast against
clean truth.

- **Count** takes the nonleader with fewest lifetime checks.
- **Wait** takes the one whose last check is oldest. Start its clocks
  together at wiring and update them for both checked pairs. Lower pair
  ID breaks ties for both schedules.
- **Local** uses Wait if every remaining pair is demoted and Count
  otherwise. It maintains both histories. Demote a pair when even its best
  Boolean rule using both inputs has accumulated at least
  `3 + floor(checks / 32)` contradictions. Recompute this after each
  check so a pair can regain priority.
  An undemoted pair always outranks a demoted one. The leader's existing
  flag therefore suffices to choose the challenger before feedback.
  A tied table entry alone cannot turn on Wait.

## Trigger coverage and duration

Each visible Adjusted list contributes 256 practice and 256 live steps.
Each list belongs to one seed, feedback setting and receiver. There
are 160 lists on the original seeds and 64 on fresh seeds.
Changed counts the Wait steps where Count would have chosen a different
pair given Local's history. The evaluator computes that alternative
after training. Any and Always count lists using Wait at least once or
on every step of the indicated interval.

| Noise | Seeds | Interval | Wait steps | Share | Changed | Any | Always |
|---|---|---|---:|---:|---:|---:|---:|
| Long | Original | Practice | 27,793 | 67.9% | 10,728 | 160 | 0 |
| Long | Original | Live | 36,303 | 88.6% | 18,266 | 160 | 99 |
| Long | Fresh | Practice | 11,210 | 68.4% | 5,114 | 64 | 0 |
| Long | Fresh | Live | 14,744 | 90.0% | 8,375 | 64 | 45 |
| Long | All | Practice | 39,003 | 68.0% | 15,842 | 224 | 0 |
| Long | All | Live | 51,047 | 89.0% | 26,641 | 224 | 144 |
| Short | Original | Practice | 2,373 | 5.8% | 1,271 | 12 | 0 |
| Short | Original | Live | 3,072 | 7.5% | 2,008 | 12 | 12 |
| Short | Fresh | Practice | 1,150 | 7.0% | 555 | 6 | 0 |
| Short | Fresh | Live | 1,536 | 9.4% | 979 | 6 | 6 |
| Short | All | Practice | 3,523 | 6.1% | 1,826 | 18 | 0 |
| Short | All | Live | 4,608 | 8.0% | 2,987 | 18 | 18 |

In Long, the 224 lists entered Wait 386 times and left it 241 times.
The median observed run was 299 steps, maximum 479. At 640, 145 runs
were still open. Every list had Wait active on both sides of the break.
Among 51,047 live Wait steps, **35,563** already used the exact original
AND. Only 26,641 Wait steps changed the challenger Count would have
selected. Local's full check history matched Count on one list and
Wait on none.

In Short, the 18 lists missing an original accounted for every activation.
They entered Wait 24 times and left it six times. The median observed
run was 445.5 steps, maximum 467. All 18 were still active at the end.
Local exactly reproduced Count on all 206 intact lists.

A [post-run script](/home/user/data/research/column/exp_00067/exact.py)
[checked the recorded votes](/home/user/data/research/column/exp_00067/exact.log)
to identify which rule was active at a loss of the exact original AND and
on the next scene. All 48 Long losses went from Wait to Wait. All 19
Short losses went from Count to Count. A prolonged demotion flag was a
poor signal for when to change the challenger rule.

## Did predictions improve?

The [plan](../tasks/00058-demoted-pairs.md#decision-and-stop) required
fewer pooled Long Adjusted errors against **each** fixed schedule on
live, common strict, lifetime and final fair predictions in **both**
cohorts. A seed could tie on live errors summed over the two feedback
conditions but could not worsen. Ties on the pooled measures fail.

**All four comparisons missed.** On the ten original seeds Local saved
281 live errors against Count and cost 146 against Wait. On the four
fresh seeds it saved 206 against Count and 56 against Wait, but cost
43 and 17 respectively on 6703. This was a promising average on the
new draws with only nine lifetime errors saved over Wait.

Triples give **Count / Wait / Local**. The original cohort contributes
40,960 answers to each of practice, live and final fair, and 102,400
lifetime answers. Fresh seeds 6701–6704 contribute 16,384 and 40,960.
Feedback conditions, schedules and durations share draws. Practice
covers 129–384, live covers 385–640 and lifetime covers 1–640. Freeze
at 640 for the final fair test with independent, equally likely input
bits, including the copies.

| Noise | Seeds | Practice | Live | Final fair | Lifetime |
|---|---|---:|---:|---:|---:|
| Long | Original | 5,925 / 5,972 / 5,912 | 2,683 / 2,256 / 2,402 | 1,667 / 1,020 / 1,360 | 14,340 / 13,960 / 14,046 |
| Long | Fresh | 2,396 / 2,344 / 2,391 | 1,081 / 931 / 875 | 594 / 499 / 473 | 5,855 / 5,653 / 5,644 |
| Long | All | 8,321 / 8,316 / 8,303 | 3,764 / 3,187 / 3,277 | 2,261 / 1,519 / 1,833 | 20,195 / 19,613 / 19,690 |
| Short | Original | 800 / 775 / 794 | 1,235 / 1,217 / 1,277 | 903 / 1,006 / 1,098 | 7,767 / 7,724 / 7,803 |
| Short | Fresh | 320 / 310 / 318 | 554 / 460 / 526 | 505 / 428 / 480 | 3,252 / 3,148 / 3,222 |
| Short | All | 1,120 / 1,085 / 1,112 | 1,789 / 1,677 / 1,803 | 1,408 / 1,434 / 1,578 | 11,019 / 10,872 / 11,025 |

Strict compares the same live steps where neither leader's vote for
the input it saw was tied or unseen. A demoted leader can still have a
strict vote. Each cell gives fixed schedule / Local errors of common votes.

| Noise | Seeds | Count comparison | Wait comparison |
|---|---|---:|---:|
| Long | Original | 2,680 / 2,394 of 40,928 | 2,251 / 2,395 of 40,925 |
| Long | Fresh | 1,077 / 871 of 16,363 | 928 / 871 of 16,367 |
| Long | All | 3,757 / 3,265 of 57,291 | 3,179 / 3,266 of 57,292 |
| Short | Original | 1,234 / 1,276 of 40,958 | 1,215 / 1,276 of 40,958 |
| Short | Fresh | 552 / 524 of 16,380 | 460 / 526 of 16,383 |
| Short | All | 1,786 / 1,800 of 57,338 | 1,675 / 1,802 of 57,341 |

### Seed reversals

[C64](../00064-waiting-pairs/README.md) found three seeds where Wait
lost to Count on live errors. Local worsened two of those losses,
on 3201 and 3202. It improved 6404 and added a loss against Count
on 6302. Each seed has 4,096 live and final fair answers and 10,240
lifetime answers under Long.

| Seed | Live | Final fair | Lifetime |
|---|---:|---:|---:|
| 3201 | 92 / 171 / 183 | 0 / 0 / 0 | 1,223 / 1,309 / 1,315 |
| 3202 | 210 / 214 / 272 | 145 / 71 / 178 | 1,328 / 1,338 / 1,388 |
| 6101 | 286 / 228 / 198 | 87 / 83 / 99 | 1,511 / 1,456 / 1,421 |
| 6102 | 362 / 135 / 205 | 113 / 59 / 100 | 1,531 / 1,307 / 1,367 |
| 6301 | 371 / 358 / 363 | 241 / 358 / 271 | 1,547 / 1,565 / 1,532 |
| 6302 | 299 / 295 / 320 | 208 / 138 / 196 | 1,552 / 1,537 / 1,571 |
| 6401 | 199 / 149 / 197 | 95 / 0 / 0 | 1,327 / 1,270 / 1,324 |
| 6402 | 303 / 206 / 290 | 327 / 119 / 287 | 1,496 / 1,408 / 1,483 |
| 6403 | 408 / 337 / 268 | 369 / 192 / 229 | 1,601 / 1,541 / 1,468 |
| 6404 | 153 / 163 / 106 | 82 / 0 / 0 | 1,224 / 1,229 / 1,177 |
| 6701 | 152 / 156 / 113 | 63 / 0 / 0 | 1,298 / 1,296 / 1,251 |
| 6702 | 519 / 329 / 314 | 338 / 371 / 345 | 1,745 / 1,553 / 1,533 |
| 6703 | 118 / 144 / 161 | 0 / 0 / 0 | 1,331 / 1,320 / 1,382 |
| 6704 | 292 / 302 / 287 | 193 / 128 / 128 | 1,481 / 1,484 / 1,478 |

Among the 224 visible Long lists, Local made fewer live errors than
Count on 81 and more on 87, with 56 ties. Against Wait it improved 97
and worsened 96, with 31 ties. Most of Local's net live gain over Count
came under the six flipped reports. Both feedback settings below have
28,672 answers per practice, live and fair test.

| Noise | Reports | Practice | Live | Final fair | Lifetime |
|---|---|---:|---:|---:|---:|
| Long | clean | 4,134 / 4,160 / 4,134 | 1,505 / 1,440 / 1,445 | 695 / 674 / 827 | 9,678 / 9,639 / 9,618 |
| Long | flips | 4,187 / 4,156 / 4,169 | 2,259 / 1,747 / 1,832 | 1,566 / 845 / 1,006 | 10,517 / 9,974 / 10,072 |
| Short | clean | 565 / 551 / 564 | 798 / 813 / 846 | 641 / 730 / 811 | 5,402 / 5,403 / 5,449 |
| Short | flips | 555 / 534 / 548 | 991 / 864 / 957 | 767 / 704 / 767 | 5,617 / 5,469 / 5,576 |

## Did Local prevent extra losses?

An exit occurs when an exact original AND leader loses the position
to another pair after a live update. Count its next check in either role
and the next update after which it leads again with the exact table,
including the final state. A rival's priority can fall, allowing a return before another
check. The schedules can produce different exits on the same list.

The separate mechanism test required fewer exits than Wait while
retaining at least as many exact final leaders. **Fresh passed and
original missed.** Local reduced Long exits from 65 to 48 overall.
It ended with 202 correct leaders against Wait's 203. On the original
seeds, two lists correct under Wait ended on a copy under Local and one
changed in the other direction. The fresh cohort ended on the same
correct lists under Wait and Local.

| Noise | Seeds | Rule | Intact | Exits | Checked within 6 | Checked by 640 | Returned | Exact at end | Median recovery |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Long | Original | Count | 148 | 21 | 1 | 14 | 14 | 139 | 53 |
| Long | Original | Wait | 148 | 38 | 38 | 38 | 36 | 146 | 62.0 |
| Long | Original | Local | 148 | 31 | 30 | 30 | 28 | 145 | 59 |
| Long | Fresh | Count | 58 | 11 | 2 | 9 | 8 | 55 | 57 |
| Long | Fresh | Wait | 58 | 27 | 27 | 27 | 26 | 57 | 68 |
| Long | Fresh | Local | 58 | 17 | 17 | 17 | 16 | 57 | 71 |
| Long | All | Count | 206 | 32 | 3 | 23 | 22 | 194 | 54.5 |
| Long | All | Wait | 206 | 65 | 65 | 65 | 62 | 203 | 66 |
| Long | All | Local | 206 | 48 | 47 | 47 | 44 | 202 | 61.0 |
| Short | All | Count | 206 | 19 | 1 | 19 | 19 | 206 | 18.0 |
| Short | All | Wait | 206 | 56 | 56 | 56 | 56 | 206 | 20.0 |
| Short | All | Local | 206 | 19 | 1 | 19 | 19 | 206 | 18.0 |

Median recovery counts updates after separation until the correct
original AND stays through 640, among lists ending correctly. Long
Local rechecked 47 displaced originals in two to five steps. The
remaining loss was at 639, with one step left. Local ended correctly
on two of the three previously studied losses from C63. The histories
already differed before those events, so this comparison cannot isolate
what a late change would do. [C64's matched replays](../00064-waiting-pairs/README.md#returning-to-the-same-three-losses)
address that narrower question.

## Coverage and controls

All schedules share discovery errors, 8,110 for the five standard
methods and 7,199 for Wide on visible targets. Raw pools observations
across activity levels. Fixed samples four senders. Shuffled transfers
Adjusted lists between receivers. Open and Wide retain all 276 pairs.
All visible totals below cover 57,344 answers per practice, live or
fair test and 143,360 lifetime answers.

| Noise | Method | Practice | Live | Final fair | Lifetime |
|---|---|---:|---:|---:|---:|
| Long | Adjusted | 8,321 / 8,316 / 8,303 | 3,764 / 3,187 / 3,277 | 2,261 / 1,519 / 1,833 | 20,195 / 19,613 / 19,690 |
| Long | Raw | 8,522 / 8,621 / 8,709 | 11,661 / 10,923 / 11,711 | 18,069 / 17,251 / 17,931 | 28,293 / 27,654 / 28,530 |
| Long | Fixed | 14,740 / 14,526 / 14,673 | 14,117 / 14,391 / 14,418 | 18,519 / 20,006 / 19,485 | 36,967 / 37,027 / 37,201 |
| Long | Shuffled | 17,689 / 17,582 / 17,599 | 16,509 / 16,495 / 16,557 | 16,928 / 17,037 / 17,829 | 42,308 / 42,187 / 42,266 |
| Long | Open | 16,137 / 16,015 / 16,137 | 14,802 / 14,457 / 14,802 | 16,328 / 16,126 / 16,328 | 39,049 / 38,582 / 39,049 |
| Long | Wide | 12,152 / 12,058 / 12,152 | 11,127 / 11,273 / 11,127 | 11,630 / 12,128 / 11,669 | 30,478 / 30,530 / 30,478 |
| Short | Adjusted | 1,120 / 1,085 / 1,112 | 1,789 / 1,677 / 1,803 | 1,408 / 1,434 / 1,578 | 11,019 / 10,872 / 11,025 |
| Short | Raw | 8,390 / 8,488 / 8,574 | 11,650 / 10,908 / 11,693 | 18,069 / 17,251 / 17,931 | 28,150 / 27,506 / 28,377 |
| Short | Fixed | 12,929 / 12,896 / 12,972 | 13,890 / 13,944 / 14,267 | 19,212 / 19,809 / 19,278 | 34,929 / 34,950 / 35,349 |
| Short | Shuffled | 16,234 / 16,210 / 16,264 | 16,866 / 16,573 / 16,397 | 18,169 / 18,048 / 17,893 | 41,210 / 40,893 / 40,771 |
| Short | Open | 11,964 / 11,169 / 11,964 | 12,230 / 11,702 / 12,230 | 11,882 / 12,616 / 11,882 | 32,304 / 30,981 / 32,304 |
| Short | Wide | 5,418 / 5,254 / 5,418 | 8,373 / 8,014 / 8,374 | 7,447 / 7,529 / 7,447 | 20,990 / 20,467 / 20,991 |

Under each schedule the C63 tests for Adjusted passed against Raw,
Fixed, Shuffled and Open in both cohorts and durations, including
common strict votes and the separate connection test against Raw.
All lifetime comparisons passed. Only Wide prevented a clean sweep
on final fair probes. All three schedules passed against Wide on fresh
seeds. On original seeds, Count missed in Long and all three missed
in Short. Open never activated Wait under Local and
its histories matched Count exactly. There is no effective comparison
between Local and Count for Open.

### Frozen probes

Visible Adjusted errors after **384 → 640** per 57,344 answers.
Aligned restores the copies. Fair removes the shared rhythm. Reuse
the same random draws across interventions without updating the learner.

| Noise | Schedule | Aligned rhythm | Aligned fair | Separate rhythm | Separate fair |
|---|---|---:|---:|---:|---:|
| Long | Count | 869 → 921 | 1,182 → 1,260 | 10,316 → 1,712 | 13,127 → 2,261 |
| Long | Wait | 1,094 → 832 | 1,472 → 1,168 | 9,787 → 1,153 | 12,541 → 1,519 |
| Long | Local | 998 → 835 | 1,334 → 1,219 | 10,651 → 1,374 | 13,589 → 1,833 |
| Short | Count | 892 → 925 | 1,117 → 1,167 | 10,295 → 1,127 | 13,184 → 1,408 |
| Short | Wait | 865 → 847 | 1,154 → 1,173 | 10,092 → 1,091 | 13,028 → 1,434 |
| Short | Local | 917 → 894 | 1,149 → 1,171 | 10,332 → 1,219 | 13,220 → 1,578 |

### Hidden inputs and hypothetical refusal

Long live predictions, 57,344 per visibility. The two percentages show
Local's use of Wait. Flags, saved and lost count visible Local predictions.
Flagging a demotion or tied or unseen vote and substituting the historical
majority would save some errors and introduce others. No actual
prediction was refused or replaced. The hidden errors column uses
Count / Wait / Local.

| Method | Visible Wait | Hidden Wait | Flags | Saved | Lost | Hidden errors |
|---|---:|---:|---:|---:|---:|---:|
| Adjusted | 89.0% | 100.0% | 51,047 | 1,782 | 13,939 | 17,487 / 17,325 / 17,414 |
| Raw | 99.7% | 100.0% | 57,185 | 7,594 | 13,316 | 14,887 / 14,896 / 14,929 |
| Fixed | 99.9% | 100.0% | 57,287 | 7,512 | 10,564 | 16,512 / 16,429 / 16,464 |
| Shuffled | 100.0% | 100.0% | 57,344 | 4,842 | 5,775 | 17,449 / 17,317 / 17,438 |
| Open | 0.0% | 0.0% | 9,547 | 0 | 0 | 17,976 / 17,665 / 17,976 |
| Wide | 3.2% | 53.4% | 3,674 | 260 | 483 | 16,399 / 16,323 / 16,380 |

Local used Wait on every hidden Adjusted live step in both durations.
Raw made fewer hidden errors under each schedule. The rhythm predicts
the probability of a hidden target.

### Cost

Each standard method updates 24,576 sender counts and makes 10,240
pair checks per run. Wide replaces sorting with 28 checks through
128 and makes 36,864 in total. From 129 onward every method spends
exactly two checks per receiver and scene. Local uses the existing
leader flag and keeps Wait's timestamps even during Count steps. That
costs 8,192 timestamp writes and 96 bytes of timestamp payload across
eight restricted receivers, or 4,416 bytes for unrestricted competition,
plus clocks and object overhead. [Training CPU seconds](/home/user/data/research/column/exp_00067/001_demoted_pairs/cpu.json)
over 32 fresh Adjusted runs per schedule were 11.40 / 11.47 / 11.64.
These include selection and logging, exclude probes and file writes, and
vary with system load.

## Verification and stopping point

CPU, Python 3.12.3, standard library. The [plan](../tasks/00058-demoted-pairs.md)
was committed at `f748a94d` before implementation. From this directory
use a new output path.

```sh
make test run verify OUT=/tmp/c67-new
```

The [Makefile](Makefile) points BASE at the checksum-pinned [C64 archive](../00064-waiting-pairs/README.md#reproduction-and-limits).
The evidence file stores 176 new histories, including all three fresh
schedules. The 160 original Count and Wait histories come from that
archive. All 35 tests passed. Self-review with an [independent queue
and Boolean ballot recount](../dev/check_demoted_pairs.py) checked all
336 histories, including 29,589,504 pair calls, 10,321,920 live answers
across training and 33,030,144 frozen answers. Runs with 20 and 14
workers [matched byte for byte](/home/user/data/research/column/exp_00067/recheck.log)
on summary, evidence and viewer. [Chromium](/home/user/data/research/column/exp_00067/browser.log)
checked all 5,376 receiver choices at each of three widths, including
every trigger stripe.

These tests use a supplied wiring time, one AND task and four fresh
seeds. Wait remains the strongest pooled live result under extended
noise. Local did not resolve the regressions that motivated this test.
Stop this schedule line here.
