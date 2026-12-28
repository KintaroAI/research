# c/00064 · Which pair should get the next check?

**Complete · 2026-12-28** · Source `c/00064` (`2a187e1f`) · [Plan](../tasks/00055-waiting-pairs.md) · [Model](../dev/waiting_pairs.py) · [Reproduce](Makefile)

**Giving the longest-waiting challenger the next check helped on
average but missed the rule for adoption.** With noisy practice through
scene 384, Wait cut live mistakes from **2,683 to 2,256 in 40,960**,
lifetime mistakes from **14,340 to 13,960 in 102,400** and final
independent test errors from **1,667 to 1,020 in 40,960**. Both the
original and fresh cohorts improved in aggregate. Three seeds had more
live errors, including one fresh seed. Keep the existing fewest-checks
schedule as the reference.

On the three late losses from [C63](../00063-noisy-practice/README.md),
**one immediate recheck restored none**. Switching to Wait after the loss
restored two. Running Wait from wiring ended correctly on all three, but
had already changed their histories well before the recorded losses.

[Inspect the schedules and replays](/home/user/data/research/column/exp_00064/003_waiting_pairs/comparison.html) · [Summary](/home/user/data/research/column/exp_00064/003_waiting_pairs/summary.json) · [Inputs, calls and votes](/home/user/data/research/column/exp_00064/003_waiting_pairs/evidence.json) · [Checks](/home/user/data/research/column/exp_00064/verify.log)

## Returning to the same three losses

Each receiver checks a leader and one challenger. The leader predicts,
then both get feedback. **Count** selects the nonleader with the fewest
lifetime checks. A successful pair can accumulate many checks as leader
and then wait for every rival to catch up once displaced. **Wait** picks
the nonleader whose last check is oldest, counting checks in either role.

For a matched diagnostic, replay Count through the exact scene where a
flipped report displaced a correct leader. Use the same remaining scenes,
the same two calls and all existing pair state. **Once** gives the old
leader the next challenger turn, then resumes Count. **Switch** uses
Wait from that point on, including last checks made under Count. These
events were selected using C63 outcomes. They do not enter online policy
decisions or scores.

The losses were at 557 on seed 3202 receiver 8, 555 on 6102 receiver 2
and 504 on 6302 receiver 5. The three timing columns give scene numbers.
Return is the first update restoring the original AND. Stays requires it
to lead through 640. A dash means the event never happened. Live counts
the remaining 83, 85 or 136 answers. Fair counts 256 independent answers
after training.

| Seed | Replay | Next check | Return | Stays from | Live | Fair |
|---|---|---:|---:|---:|---:|---:|
| 3202 | Count | — | — | — | 16 | 74 |
| 3202 | Once | 558 | — | — | 15 | 74 |
| 3202 | Switch | 562 | — | — | 16 | 74 |
| 6102 | Count | — | — | — | 16 | 54 |
| 6102 | Once | 556 | — | — | 16 | 54 |
| 6102 | Switch | 560 | 595 | 595 | 7 | 0 |
| 6302 | Count | — | — | — | 30 | 62 |
| 6302 | Once | 505 | — | — | 29 | 62 |
| 6302 | Switch | 509 | 579 | 628 | 18 | 0 |

The [reserve rule](../dev/error_reserve.py) explains why a single
check had little effect. A contradiction costs 16 points. A consistent
report restores one. All three original pairs were already over the
lifetime error threshold. Their reserves at displacement were −9, −8
and −15. A single consistent update left each below zero.

- **6102** needed eight consistent checks to reach zero at 595. **6302**
  reached zero after 15 checks at 579 and took until 628 to stay ahead.
- **3202** got 16 later checks under Switch. Its reserve improved to −4
  before a corrupted report at 587 sent it back to −16. It ended at −6.
  In the online Wait run this pair never lost the lead at 557.

[Recorded reserve histories](/home/user/data/research/column/exp_00064/final-losses.log)
come from a [post-run recount](/home/user/data/research/column/exp_00064/losses.py)
of the original pair's checks. Online Wait first changed the checked
pairs at 129, 151 and 129 respectively. It still lost the original at
555 and 504 on the latter two seeds. Their stable return updates were
595 and 628. Only the matched replays isolate changing the schedule
after displacement.

## Online comparison

Eight receivers each predict AND of adjacent originals on an eight-source
ring. Eight copies initially match. Eight decoys track the same rhythm
more strongly. A hidden control puts the true inputs on a separate
inaccessible ring. Independently flip each even-indexed original with
25% probability, giving its copy the same error. This weakens one input
to each visible AND. Targets are computed before observation errors.

- **Short** ends observation noise at 128. **Long** continues it through
  384. In both, copies draw independently from 385 and all sensors are
  reliable. Give clean feedback or flip six reports per receiver over
  640 scenes. Learners get observed bits and, after predicting, one
  correctness bit. They get no roles, masks, repair or separation cues.
- At 128 keep four senders and their six pairs under Adjusted, Raw,
  Fixed and Shuffled. Adjusted ranks association with the reported
  target within activity bands defined by the other senders. Raw pools
  both bands. Fixed uses random links. Shuffled transfers Adjusted
  lists among receivers. Open and Wide keep all 276 pairs.
- Use identical discovery, wiring, votes, reserve and leader priority
  within each matched comparison. Change only the challenger schedule
  from 129 through 640. Wait starts all clocks together at
  wiring, then updates both checked pairs. Lower pair ID breaks ties.
  Apply both schedules to all six methods.
- Freeze without updates at 384 and 640. The main final fair test uses
  separate copies and independent inputs without the rhythm. Live
  covers 385–640. Lifetime covers 1–640. Score every answer. Strict
  compares the same live steps where neither vote is tied or unseen.
  Demoted leaders can still give strict votes.

### What replicated?

The [plan](../tasks/00055-waiting-pairs.md#decision-before-results)
required fewer visible Long Adjusted errors in each cohort on live,
common strict, final fair and lifetime measures, with no live reversal
by seed after combining feedback conditions. **All eight pooled gains
passed. The seed requirement failed in both cohorts.** Wait added 79
and four live mistakes on 3201 and 3202 and ten on fresh seed 6404.

Error pairs give **Count / Wait**. Each live, practice and fair column
covers 24,576 answers on the original seeds and 16,384 on fresh seeds.
Lifetime counts 61,440 and 40,960. The two feedback settings share
examples, so the replication units are the ten seeds.

| Practice | Seeds | Practice errors | Live | Fair | Lifetime | Strict errors of common votes |
|---|---|---:|---:|---:|---:|---:|
| Long | Original | 3,646 / 3,685 | 1,620 / 1,401 | 794 / 709 | 8,692 / 8,512 | 1,617 / 1,394 of 24,550 |
| Long | Fresh | 2,279 / 2,287 | 1,063 / 855 | 873 / 311 | 5,648 / 5,448 | 1,061 / 853 of 16,368 |
| Long | All | 5,925 / 5,972 | 2,683 / 2,256 | 1,667 / 1,020 | 14,340 / 13,960 | 2,678 / 2,247 of 40,918 |
| Short | Original | 549 / 531 | 802 / 789 | 605 / 713 | 4,777 / 4,746 | 800 / 786 of 24,572 |
| Short | Fresh | 251 / 244 | 433 / 428 | 298 / 293 | 2,990 / 2,978 | 433 / 428 of 16,384 |
| Short | All | 800 / 775 | 1,235 / 1,217 | 903 / 1,006 | 7,767 / 7,724 | 1,233 / 1,214 of 40,956 |

For each Long Adjusted seed, practice, live and fair each cover 4,096
answers and lifetime covers 10,240. Seeds 6401–6404 are fresh.

| Seed | Practice | Live | Fair | Lifetime |
|---|---:|---:|---:|---:|
| 3201 | 569 / 576 | 92 / 171 | 0 / 0 | 1,223 / 1,309 |
| 3202 | 586 / 592 | 210 / 214 | 145 / 71 | 1,328 / 1,338 |
| 6101 | 641 / 644 | 286 / 228 | 87 / 83 | 1,511 / 1,456 |
| 6102 | 581 / 584 | 362 / 135 | 113 / 59 | 1,531 / 1,307 |
| 6301 | 636 / 667 | 371 / 358 | 241 / 358 | 1,547 / 1,565 |
| 6302 | 633 / 622 | 299 / 295 | 208 / 138 | 1,552 / 1,537 |
| 6401 | 571 / 564 | 199 / 149 | 95 / 0 | 1,327 / 1,270 |
| 6402 | 600 / 609 | 303 / 206 | 327 / 119 | 1,496 / 1,408 |
| 6403 | 577 / 588 | 408 / 337 | 369 / 192 | 1,601 / 1,541 |
| 6404 | 531 / 526 | 153 / 163 | 82 / 0 | 1,224 / 1,229 |

### What happened to displaced leaders?

Both schedules kept the original pair in 148 of 160 visible Adjusted
lists. Count an exit when a leader implementing the exact original AND
loses its position to a different pair on a live update. Recheck counts
its next call in either role. Return counts its next exact lead, including
the final frozen state. A rival can lose priority, so a return can precede
the next check. These are overlapping counts.

Every visible Adjusted exit left at least six scenes. With six pairs, each turn
that skips a pair must check another at least as old, removing it from
the front of the queue. Wait checked every displaced original within
**five** scenes here. The two schedules produced different exits.

| Practice | Seeds | Schedule | Intact lists | Lists with exits | Exits | Checked within 6 | Checked by 640 | Returned | Exact at 640 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Long | Original | Count | 88 | 9 | 9 | 0 | 6 | 6 | 85 |
| Long | Fresh | Count | 60 | 10 | 12 | 1 | 8 | 8 | 54 |
| Long | All | Count | 148 | 19 | 21 | 1 | 14 | 14 | 139 |
| Long | Original | Wait | 88 | 19 | 23 | 23 | 23 | 22 | 87 |
| Long | Fresh | Wait | 60 | 13 | 15 | 15 | 15 | 14 | 59 |
| Long | All | Wait | 148 | 32 | 38 | 38 | 38 | 36 | 146 |
| Short | All | Count | 148 | 14 | 14 | 1 | 14 | 14 | 148 |
| Short | All | Wait | 148 | 34 | 45 | 45 | 45 | 45 | 148 |

For Long, Count rechecked 14 displaced leaders in 2–153 steps, median
14, with seven still unchecked at the end. Wait rechecked all 38 in
2–5 steps, median five. Returns took a median 37.5 versus nine steps
among exits followed by a return. Wait also caused more exits. Among
all intact lists ending correctly, median time from separation to a
stable original AND was **53 updates for Count and 62 for Wait**.
Wait ended correctly on eight lists Count missed and missed one Count
got right. One list ended incorrectly in both.

Across all 160 Long lists, Wait helped 68 on live errors, hurt 63 and
tied on 29. Try **6403, receiver 4, Long Adjusted** in the viewer.
With clean reports, live errors improved from 95 to 27. With six flips,
Count started separation on the original AND and made zero errors.
Wait started on a copy, reached the correct pair but lost it at 489,
checked it again five steps later, and took 70 steps to recover. It
made 54 errors even though both final fair tests were perfect.

### When was Wait useful?

Long's 427 fewer live mistakes included 376 saved under flipped reports.
It added 47 practice errors and saved 380 lifetime errors overall.
With clean reports it added two lifetime errors. Short gave 256 clean
practice scenes. Its small live improvement came with 103 more final
fair errors, all of the net difference on lists missing an original.
Both Short schedules ended on the exact AND on every intact list.

| Practice | Reports | Practice errors | Live | Fair | Lifetime |
|---|---|---:|---:|---:|---:|
| Long | clean | 2,948 / 3,001 | 1,093 / 1,042 | 498 / 452 | 6,899 / 6,901 |
| Long | flips | 2,977 / 2,971 | 1,590 / 1,214 | 1,169 / 568 | 7,441 / 7,059 |
| Short | clean | 404 / 398 | 545 / 587 | 406 / 514 | 3,807 / 3,843 |
| Short | flips | 396 / 377 | 690 / 630 | 497 / 492 | 3,960 / 3,881 |

## Controls and cost

Visible totals per practice condition. Discovery through 128 cost 5,732
errors for each standard method and 5,185 for Wide. Practice, live and
fair each cover 40,960 answers, lifetime 102,400.

| Practice | Method | Practice errors | Live | Fair | Lifetime |
|---|---|---:|---:|---:|---:|
| Long | Adjusted | 5,925 / 5,972 | 2,683 / 2,256 | 1,667 / 1,020 | 14,340 / 13,960 |
| Long | Raw | 6,173 / 6,287 | 8,420 / 7,604 | 12,986 / 12,280 | 20,325 / 19,623 |
| Long | Fixed | 10,527 / 10,397 | 10,218 / 10,438 | 12,961 / 13,900 | 26,477 / 26,567 |
| Long | Shuffled | 12,577 / 12,454 | 11,932 / 11,822 | 12,002 / 12,343 | 30,241 / 30,008 |
| Long | Open | 11,453 / 11,512 | 10,561 / 10,520 | 11,441 / 11,947 | 27,746 / 27,764 |
| Long | Wide | 8,742 / 8,759 | 7,720 / 7,625 | 7,953 / 7,972 | 21,647 / 21,569 |
| Short | Adjusted | 800 / 775 | 1,235 / 1,217 | 903 / 1,006 | 7,767 / 7,724 |
| Short | Raw | 6,104 / 6,215 | 8,421 / 7,604 | 12,986 / 12,280 | 20,257 / 19,551 |
| Short | Fixed | 9,156 / 9,149 | 9,920 / 9,986 | 13,394 / 13,568 | 24,808 / 24,867 |
| Short | Shuffled | 11,599 / 11,577 | 12,017 / 11,862 | 13,325 / 12,857 | 29,348 / 29,171 |
| Short | Open | 8,393 / 7,932 | 9,091 / 8,590 | 8,744 / 9,579 | 23,216 / 22,254 |
| Short | Wide | 3,889 / 3,941 | 5,929 / 5,804 | 5,365 / 5,323 | 15,003 / 14,930 |

[C63's tests](../tasks/00054-noisy-practice.md#decision-and-stop) compare
Adjusted with each other method at the same schedule. Adjusted passed
against Raw, Fixed, Shuffled and Open in both cohorts and durations on
live, common strict and final fair errors in every setting. It beat all
five controls on lifetime errors throughout. All misses against Wide
were final fair tests. In Long, Count lost on 6403 with flips, 236 to
162. In Short both schedules lost on 6301 under both feedback settings.
Short Count also tied Wide at zero on clean 6401.

The C63 connection criterion passed in every group. Raw kept no intact
pairs. On 143 clear rescues, two Raw rhythm decoys strictly outranked
the weak source while Adjusted kept both originals and both copies above
a strict cutoff. Long live errors on those lists were 1,893 / 1,489
under Adjusted and 7,558 / 6,834 under Raw. Fair errors were 686 / 124
and 11,628 / 11,015 respectively.

### Calls, storage and runtime

The five standard methods each make 10,240 pair checks and update
24,576 sender counts in one 640-scene run. Both rankings are computed.
Wide skips sorting and checks 28 pairs through 128, then two, totaling
36,864 checks. All online methods spend two checks per receiver after
wiring, including any recheck.

Wait adds 8,192 timestamp writes and one unsigned 16-bit timestamp per
retained pair plus one clock per receiver. For eight receivers the
timestamp payload is **96 bytes** on six pairs each and **4,416 bytes**
on 276. On this Python build the arrays including headers occupy 736
and 5,056 bytes respectively, before clock and object bookkeeping.
No lifetime counters were removed. [Training CPU seconds](/home/user/data/research/column/exp_00064/003_waiting_pairs/cpu.json)
across 80 runs per method and schedule were 33.85 / 30.27 for Adjusted
and 46.87 / 54.01 for Open. These include selection and logging, exclude
probes and output, and vary between runs. The match is on calls.

### Frozen tests and diagnostic refusal

Visible Adjusted errors per 40,960 answers at **384 → 640**. Aligned
restores exact copies. Fair removes the shared rhythm. Each intervention
uses matched draws across schedules and checkpoints.

| Practice | Schedule | Aligned rhythm | Aligned fair | Separate rhythm | Separate fair |
|---|---|---:|---:|---:|---:|
| Long | Count | 571 → 633 | 788 → 873 | 7,463 → 1,253 | 9,579 → 1,667 |
| Long | Wait | 613 → 564 | 854 → 790 | 7,039 → 785 | 8,979 → 1,020 |
| Short | Count | 608 → 631 | 761 → 804 | 7,842 → 722 | 9,915 → 903 |
| Short | Wait | 581 → 561 | 798 → 804 | 7,680 → 759 | 9,869 → 1,006 |

Long live predictions, 40,960 per visibility and schedule. Flags mark
a demoted leader or a tied or unseen vote. Saved and lost count changes
under hypothetical majority substitution on visible flagged steps. No
forecast was refused or replaced. The shared rhythm still predicted the
probability of an inaccessible target. Raw beat Adjusted on hidden live
errors with both schedules.

| Method | Visible flags | Saved | Lost | Hidden errors | Hidden flags |
|---|---:|---:|---:|---:|---:|
| Adjusted | 33,738 / 36,683 | 1,472 / 1,300 | 8,986 / 10,142 | 12,491 / 12,443 | 40,960 / 40,960 |
| Raw | 40,960 / 40,960 | 5,400 / 4,970 | 9,494 / 9,880 | 10,559 / 10,627 | 40,960 / 40,960 |
| Fixed | 40,960 / 40,950 | 4,778 / 5,323 | 7,074 / 7,393 | 11,888 / 11,828 | 40,960 / 40,960 |
| Shuffled | 40,960 / 40,960 | 3,208 / 3,553 | 3,790 / 4,245 | 12,535 / 12,417 | 40,960 / 40,960 |
| Open | 6,771 / 7,518 | 0 / 0 | 0 / 0 | 12,878 / 12,557 | 7,824 / 9,187 |
| Wide | 2,846 / 2,575 | 220 / 213 | 381 / 349 | 11,790 / 11,738 | 24,374 / 23,742 |

## Reproduction and limits

CPU, Python 3.12.3, standard library. The [plan](../tasks/00055-waiting-pairs.md)
was committed at `a1be364c` before implementation. Use a fresh path.

```sh
make test run verify OUT=/tmp/c64-new
```

The [Makefile](Makefile) points BASE at the checksum-pinned [C63 archive](../00063-noisy-practice/README.md#reproduction-and-next-question).
Regenerate that input per C63 if needed. All 48 original Count runs
matched C63 exactly. All 30 tests passed. Self-review with an
[independent queue and Boolean ballot recount](../dev/check_waiting_pairs.py)
checked 14,090,240 online pair calls, 4,915,200 live answers across
all stages and 15,728,640 frozen answers. The six retrospective replays
cost an additional 61,440 pair calls, 30,720 live and 98,304 frozen
answers, excluded from all online totals.

An initial replay stopped after writing matching scores and raw traces.
After clarifying the viewer's labels, two fresh runs with 12 and 10
workers [matched byte for byte](/home/user/data/research/column/exp_00064/recheck.log)
on summary, evidence and viewer. [Chromium](/home/user/data/research/column/exp_00064/final-browser.log)
checked 3,840 online choices and all replay cells at each of three
widths. The closed exam stayed sealed.

The largest gains came under extended sensor noise plus corrupted
feedback in a supplied AND task. The matched replay covers just three
previously observed losses. A next test could keep Count during normal
competition and use Wait only when every pair is demoted. Check whether
that local trigger preserves late recoveries without the extra exits.
