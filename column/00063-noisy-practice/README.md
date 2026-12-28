# c/00063 · Do protected links help without clean practice?

**Under review · 2026-12-28** · Source `e996d434` · Audit `9dd792a7` · [Plan](../tasks/00054-noisy-practice.md) · [Model](../dev/noisy_practice.py) · [Reproduce](Makefile)

**Yes.** Correcting for background activity still helped when one input
stayed noisy until its copy stopped working. Removing 256 clean practice
scenes doubled Adjusted's live errors after copies separated, from
**802 to 1,620 in 24,576**. Raw pooled the observations and made **5,192**
errors both times. Adjusted also beat Raw on final independent tests and
over the full stream. The advantage held separately on the
four [C61](../00061-noisy-links/README.md) seeds and two fresh seeds.

**Three correct pairs lost the lead and never got another check.**
With extended noise, Adjusted kept both inputs on 88 of 96 visible lists.
On each of those 88 lists the correct original AND led after separation.
Three ended on a copy. In all three, the original lost the lead after
a flipped report and went unchecked for the last 83, 85 or 136 scenes.
Those three switches accounted for 190 final fair errors.

[Compare the two practice histories](/home/user/data/research/column/exp_00063/003_noisy_practice/comparison.html) · [Summary](/home/user/data/research/column/exp_00063/003_noisy_practice/summary.json) · [Raw observations and votes](/home/user/data/research/column/exp_00063/003_noisy_practice/evidence.json) · [Recount](/home/user/data/research/column/exp_00063/verify.log)

## How a correct answer lost its next check

Choose **3202, visible, six flips, Adjusted, receiver 8** in the viewer.
Short gets 256 clean scenes after wiring. Long keeps sensor noise for
those scenes. They have the same connections. Short makes zero live
errors. Long learns to use the originals, makes no mistakes for 96
consecutive scenes, then loses the pair.

Each step checks the leader and one challenger. The challenger has the
fewest lifetime checks among the other pairs. A local competition ranks
pairs by whether they are below a lifetime error threshold, then by
whether their reserve is nonnegative, then by filled entries and finally
by number of checks. A new contradiction costs 16 reserve points. A
consistent report adds one, up to 16. Loss is the fewest contradictions
among ten two-input Boolean rules. Reaching 3 plus the number of checks
divided by 32 and rounded down demotes a pair.

In Long the original pair led for scenes 442–557. Its report was corrupted
at 549 and 557. The second corruption dropped its reserve from 7 to −9.
The original and a copy-based pair were both above their lifetime error
limits, both had negative reserves and both had four filled entries.
The copy won on checks, 267 to 189. Several less-used candidates then
took every challenger slot through 640. The correct pair's loss stayed
at 11 while the copy's rose from 35 to 51.

This [post-run reconstruction](../dev/check_noisy_practice.py) found the
same sequence in all three cases. Counts in the fifth column are the
checks of the original / copy-based pair immediately after the last flip
shown. Each receiver had six flipped reports over training.

| Seed | Receiver | Original AND led | Two flipped reports | Checks | Later original checks | Final fair errors |
|---|---:|---:|---:|---:|---:|---:|
| 3202 | 8 | 442–557 | 549, 557 | 189 / 267 | 0 | 74 |
| 6102 | 2 | 511–555 | 546, 555 | 146 / 257 | 0 | 54 |
| 6302 | 5 | 461–504 | 502, 504 | 124 / 270 | 0 | 62 |

The traces identify why the next leader won and why the previous one
received no feedback. They leave open whether another check would have
restored the original.

## One change, identical wiring

Eight receivers each predict AND of adjacent originals on an eight-source
ring. A shared rhythm alternates every 16 scenes. Eight copies and eight
strong rhythm decoys bring the population to 24. Hidden controls draw
targets from a separate inaccessible ring under the same rhythm.

- **Short** repeats C61's primary test. Through scene 128 flip each
  even-indexed original independently with 25% probability, sharing the
  flip with its copy. Each visible AND has one weak input. The environment
  computes clean targets first. At 129 the observations become reliable.
- **Long** continues the same independent sensor stream through 384,
  adding 1,571 flips in 6,144 source draws across the six seeds. The
  sensor becomes reliable at 385, exactly as the copies start varying
  independently. The learner gets no switch or repair signal.
- In both, receivers predict before receiving their own correctness bit.
  Use clean reports or flip six per receiver over 640 scenes. Only the
  evaluator knows roles, noise and true answers. Both durations share
  identical targets, layouts, report schedules, discovery histories,
  rankings, connections, post-separation scenes and probes.
- Adjusted ranks association with the reported target within high and
  low population activity, excluding the sender. Raw pools the groups.
  Both keep the top four senders and their six pairs permanently at
  scene 128. Fixed samples four. Shuffled transfers Adjusted lists among
  receivers. Open and Wide keep all 276 pairs. Votes and [Reserve](../dev/error_reserve.py)
  updates follow [C34](../dev/four_links.py).
- Score every prediction against clean truth. Freeze at 384 and 640 for
  matched probes, including fresh independent fair inputs with copies
  separate. No probe teaches. Feedback settings and durations share
  draws. The replication units are the six seeds.

## Replication and decision

The [plan](../tasks/00054-noisy-practice.md#decision-and-stop) required
strict improvement on live errors (385–640), live errors where both
leaders had strict votes, and final fair errors, **in every visible seed
and report setting**. Ties fail. We tested each comparator separately by
duration and cohort. The C61 connection and prediction criteria against
Raw had to hold in all four groups.

**The claim against Raw passed all four groups.** Long passed all five
comparisons. Short passed against Raw, Fixed, Shuffled and Open, but missed
against Wide on the fresh seeds. In 6301 Wide made 0 and 123 final fair
errors versus 64 and 170 for Short Adjusted. Lifetime errors favored Adjusted
against every comparator in every visible setting at both durations.

Original seeds are 3201, 3202, 6101 and 6102. Fresh seeds are 6301 and
6302. Error pairs below give **Short / Long**. Each live or fair column
covers 16,384 predictions on original seeds and 8,192 on fresh seeds.

| Cohort | Method | Both inputs | Practice | Live | Final fair | Lifetime |
|---|---|---:|---:|---:|---:|---:|
| Original | Adjusted | 61 | 253 / 2,377 | 348 / 950 | 204 / 345 | 2,867 / 5,593 |
| Original | Raw | 0 | 2,511 / 2,511 | 3,552 / 3,552 | 5,435 / 5,435 | 8,329 / 8,329 |
| Original | Wide | 64 | 1,638 / 3,487 | 2,557 / 3,026 | 2,482 / 3,206 | 6,385 / 8,703 |
| Fresh | Adjusted | 27 | 296 / 1,269 | 454 / 670 | 401 / 449 | 1,910 / 3,099 |
| Fresh | Raw | 0 | 1,208 / 1,208 | 1,640 / 1,640 | 2,636 / 2,636 | 4,008 / 4,008 |
| Fresh | Wide | 32 | 927 / 1,866 | 1,000 / 1,671 | 655 / 1,774 | 3,021 / 4,631 |

In every visible setting Adjusted kept more original pairs than Raw.
Raw lost both the weakened source and its copy in every list. In fact,
none of its retained senders experienced sensor noise after 128. All
its visible traces were identical across durations. That explains why
extra sensor errors cost Raw nothing.

## Connections, practice and recovery

In **87 clear rescues** Raw kept the strong original and its copy plus
two rhythm decoys strictly above the weak input. Adjusted kept both
originals and both copies with a strict gap after fourth. Rescues by
seed were 16, 15, 14, 15, 13 and 14. On those lists Long Adjusted made
**1,131 / 22,272** live errors and **190** final fair errors. Long Raw
made **4,756** and **7,354**. The Long live comparison was 774 versus 3,421 in
the 60 original rescues and 357 versus 1,335 in the 27 fresh ones.
On the other nine lists, Long Adjusted made 489 live and 604 final fair
errors against 436 and 717 under Raw.

At scene 384, all 88 intact Adjusted lists already had an exact AND
on the original inputs or their copies. Long took longer to recover
when the copies stopped working. The counts below give **original AND /
copy-based AND / other** among Adjusted leaders. Remaining includes
one intact list and eight without access to the correct pair.

| Lists | Duration | Count | At 384 | At 640 |
|---|---|---:|---:|---:|
| Intact | Short | 88 | 21 / 67 / 0 | 88 / 0 / 0 |
| Intact | Long | 88 | 22 / 66 / 0 | 85 / 3 / 0 |
| Rescues | Short | 87 | 21 / 66 / 0 | 87 / 0 / 0 |
| Rescues | Long | 87 | 22 / 65 / 0 | 84 / 3 / 0 |
| Remaining | Short | 9 | 0 / 1 / 8 | 1 / 0 / 8 |
| Remaining | Long | 9 | 0 / 1 / 8 | 1 / 0 / 8 |

Stable recovery counts updates from separation until the correct original
AND stays in place through 640. Among the 88 intact lists Short reached
74 by 32 updates and 83 by 128. Long reached 27 and 75. Median time
among eventual successes rose from 18 updates (88 successes, range
0–234) to 58 (85 successes, range 0–256). A recovery at 256 describes
only the last state.

## Costs at equal coverage

Visible totals over all six seeds. Discovery covers 12,288 answers,
practice and live each cover 24,576, and lifetime covers 61,440.
Both inputs counts accessible original pairs among 96 lists. All
error pairs give Short / Long.

| Method | Both inputs | Discovery | Practice | Live | Final fair | Lifetime |
|---|---:|---:|---:|---:|---:|---:|
| Adjusted | 88 | 3,426 | 549 / 3,646 | 802 / 1,620 | 605 / 794 | 4,777 / 8,692 |
| Raw | 0 | 3,426 | 3,719 / 3,719 | 5,192 / 5,192 | 8,071 / 8,071 | 12,337 / 12,337 |
| Fixed | 2 | 3,426 | 5,607 / 6,353 | 5,844 / 6,094 | 8,240 / 7,907 | 14,877 / 15,873 |
| Shuffled | 0 | 3,426 | 6,818 / 7,505 | 7,168 / 6,963 | 8,143 / 7,189 | 17,412 / 17,894 |
| Open | 96 | 3,426 | 5,089 / 6,915 | 5,373 / 5,977 | 5,426 / 6,396 | 13,888 / 16,318 |
| Wide | 96 | 3,284 | 2,565 / 5,353 | 3,557 / 4,697 | 3,137 / 4,980 | 9,406 / 13,334 |

The first three error columns split the live segment into 3,072, 9,216
and 12,288 predictions. The last two restrict the full live comparison
to votes with no tied or unseen entries for either method. Each of the
last two cells gives Adjusted / control errors out of their common count. Demoted
leaders can have strict votes.

| Method | First 32 | Next 96 | Last 128 | Short strict | Long strict |
|---|---:|---:|---:|---:|---:|
| Adjusted | 296 / 531 | 249 / 695 | 257 / 394 | — | — |
| Raw | 701 / 701 | 1,892 / 1,892 | 2,599 / 2,599 | 799 / 5,187 of 24,566 | 1,619 / 5,185 of 24,555 |
| Fixed | 729 / 770 | 2,176 / 2,257 | 2,939 / 3,067 | 799 / 5,837 of 24,565 | 1,612 / 6,089 of 24,554 |
| Shuffled | 882 / 884 | 2,712 / 2,616 | 3,574 / 3,463 | 800 / 7,162 of 24,554 | 1,619 / 6,955 of 24,548 |
| Open | 770 / 842 | 2,107 / 2,362 | 2,496 / 2,773 | 651 / 4,118 of 21,077 | 1,249 / 4,569 of 20,643 |
| Wide | 607 / 768 | 1,526 / 1,897 | 1,424 / 2,032 | 793 / 3,444 of 24,308 | 1,544 / 4,331 of 23,700 |

Each standard method makes 10,240 pair checks per run and updates
24,576 sender counts, computing both rankings. Wide skips sorting and
checks 28 pairs through 128 and two thereafter, totaling 36,864.
[Training CPU seconds](/home/user/data/research/column/exp_00063/003_noisy_practice/cpu.json)
include ranking and logging, exclude probes and writes. Across the
24 Long runs they were 8.81, 8.50, 8.21, 9.17, 12.89 and 30.35 in
table order. Wide spends 3.6 times the pair checks.

### Frozen visible tests

Errors per 24,576 predictions at **384 → 640**. Aligned copies match
the originals. Fair inputs remove the shared rhythm. Raw rows coincide.

| Method | Duration | Aligned rhythm | Aligned fair | Separate rhythm | Separate fair |
|---|---|---:|---:|---:|---:|
| Adjusted | Short | 416 → 435 | 527 → 546 | 4,666 → 493 | 5,987 → 605 |
| Adjusted | Long | 373 → 387 | 542 → 546 | 4,373 → 556 | 5,759 → 794 |
| Raw | Both | 3,192 → 3,173 | 6,190 → 6,202 | 5,352 → 5,384 | 8,014 → 8,071 |
| Fixed | Short | 5,410 → 5,341 | 7,604 → 7,560 | 6,233 → 6,077 | 8,458 → 8,240 |
| Fixed | Long | 5,768 → 5,687 | 7,520 → 7,395 | 6,270 → 6,116 | 8,150 → 7,907 |
| Shuffled | Short | 6,715 → 6,879 | 7,346 → 7,571 | 7,345 → 7,474 | 8,163 → 8,143 |
| Shuffled | Long | 6,728 → 6,729 | 7,035 → 6,991 | 7,217 → 6,996 | 7,583 → 7,189 |
| Open | Short | 3,415 → 4,548 | 3,693 → 5,243 | 5,676 → 4,782 | 6,431 → 5,426 |
| Open | Long | 7,605 → 5,555 | 8,237 → 6,338 | 7,978 → 5,613 | 8,644 → 6,396 |
| Wide | Short | 1,503 → 2,148 | 2,221 → 2,812 | 5,251 → 2,406 | 6,851 → 3,137 |
| Wide | Long | 5,442 → 2,838 | 7,485 → 4,149 | 6,598 → 3,614 | 8,704 → 4,980 |

### Demotion and hidden targets

At 384 every intact Long Adjusted leader was demoted for its lifetime
error count despite implementing an exact AND on originals or copies.
During live recovery **12,911** predictions used a demoted leader that
implemented the exact original AND. A diagnostic refusal on demotion
or a tied or unseen entry would reject many valid forecasts. Substituting
the historical majority on Long's visible flags would raise Adjusted
errors from 1,620 to 6,222. Neither refusal nor substitution contributed
to any score.

Below are Long counts over 24,576 live predictions per visibility.
Saved / lost counts changes under the hypothetical majority substitution.

| Method | Visible flags | Saved / lost | Hidden errors | Hidden flags | Saved / lost |
|---|---:|---:|---:|---:|---:|
| Adjusted | 20,581 | 900 / 5,502 | 7,597 | 24,576 | 1,515 / 1,646 |
| Raw | 24,576 | 3,345 / 5,647 | 6,212 | 24,576 | 4,722 / 6,238 |
| Fixed | 24,576 | 2,884 / 4,284 | 7,093 | 24,576 | 3,147 / 3,782 |
| Shuffled | 24,576 | 1,910 / 2,441 | 7,541 | 24,576 | 1,588 / 1,775 |
| Open | 3,923 | 0 / 0 | 7,669 | 4,554 | 0 / 0 |
| Wide | 2,113 | 176 / 335 | 7,119 | 15,072 | 1,890 / 2,296 |

Raw had fewer live errors with hidden targets in both durations. In
Short they were 6,212 versus 7,535 for Adjusted. The rhythm itself
predicts the probability of an inaccessible target. Removing it on
Long's final hidden probe with copies separate raised Raw errors from
6,207 to 9,554 and Adjusted errors from 7,513 to 7,696.

## Reproduction and next question

CPU, Python 3.12.3, standard library. The [plan](../tasks/00054-noisy-practice.md)
was committed at `abca3700` before implementation. Use a new path from
this directory.

```sh
make test run verify OUT=/tmp/c63-new
```

The [Makefile](Makefile) defaults to four workers. BASE points at the
checksum-pinned [C61 archive](../00061-noisy-links/README.md#reproduction-and-limits).
C61's sensor generator and recount now accept an optional duration.
Their original defaults still passed all 64 archived cases. All 16
original Short cases at 25% matched C61's recorded scores and traces.

Self-review with an [independent ballot reconstruction](../dev/check_noisy_practice.py).
It checked 24 pairs of runs, 4,227,072 pair calls, 1,474,560 live
answers across all stages and 4,718,592 frozen answers. All 24 tests
passed. A viewer wording change left [summary and evidence unchanged](/home/user/data/research/column/exp_00063/unchanged.log).
The six-worker run and [four-worker replay](/home/user/data/research/column/exp_00063/recheck.log)
matched byte for byte on the summary, raw evidence and viewer. [Chromium](/home/user/data/research/column/exp_00063/browser.log)
checked all 1,152 trial, receiver and method choices at three widths.
The closed exam stayed sealed.

This result concerns a supplied wiring time, a fixed AND rule and a
sensor that becomes reliable exactly at separation. Only three late
failures motivated the following proposal. In the six-pair competition,
give the challenger slot to the pair that has waited longest since its
last check. Compare with the current fewest lifetime checks at the same
two checks per step. Test for fewer late losses on fresh draws while
counting any extra early mistakes and the cost of remembering check times.
