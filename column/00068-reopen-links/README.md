# c/00068 · Can six pairs recover a missed XOR connection?

**Complete · 2026-12-28** · Source `c/00068` (`cc3fc841`) · [Plan](../tasks/00059-reopen-links.md) · [Model](../dev/reopen_links.py) · [Reproduce](Makefile)

**Yes. Cumulative solved 45 of 48 receivers** by revising four
sender positions three times using all observations so far. It made
**373 final errors** per 12,288 fair answers. Permanent kept the first
list and made 3,540. Open kept all 276 pairs active and made 924.
Cumulative used six pairs after the first decision and the same two
pair checks as both alternatives. It passed both planned criteria.
Prefer Cumulative for this stationary XOR task.

**All three failures had already solved XOR.** The first selection
discarded one correct pair that never returned. The last revision
discarded two others. A short list can forget a skill in one decision.

[Compare predictions](/home/user/data/research/column/exp_00068/001_reopen/comparison.html) · [Summary](/home/user/data/research/column/exp_00068/001_reopen/summary.json) · [Scenes and ballots](/home/user/data/research/column/exp_00068/001_reopen/evidence.json)

## One recovery and one loss

On **6801, receiver 1**, the useful senders S16 and S23 ranked fifth
and eighth at 128. At 256 they ranked second and first. Reopening
added their pair with empty votes. The receiver learned XOR within
14 updates and made no further mistakes after scene 384.

On **6802, receiver 5**, S6 and S12 first entered together at 384.
The pair took 15 updates to settle. Right before the last revision
its frozen test was perfect. At 512, S12 fell to fifth. Test errors
jumped from zero to 125 of 256 in that decision and finished at 121.
Receiver 8 on 6502 lost its exact rule twice and ended with 116
errors. Receiver 3 on 6601 lost its rule at 128 and ended with 136.

## Access and prediction move at different times

Each of eight receivers predicts whether two adjacent originals on an
unseen ring differ. All 24 senders are independent fair bits. No copies
or external rhythm. Use [C66](../00066-single-partner/README.md)'s
6501, 6502, 6601 and 6602 histories plus fresh seeds 6801 and 6802.
On every scene the leading pair predicts before feedback. A tied or
unseen entry predicts zero. The learner recovers the answer from the
correctness bit. Update the leader and a challenger with the fewest
checks, using [Count](../00064-waiting-pairs/README.md).

Each sender earns group size times absolute covariance with the
reported answer, summed across low and high activity among the other
23 senders. The XOR partner can tip that vote. Cumulative ranks on
the entire history through each decision. Keep four senders. Preserve
pair histories only if both senders survive. Evict before admitting
new pairs. Every returning pair starts empty.

Below, an exact leader uses the original pair and the complete 0110
table. Counts are out of 48 receivers. Freeze on the same 12,288
fresh fair predictions immediately before and after each decision and
after the next 128 updates, before another revision.

| After scene | Pair available | Exact before | Exact after | Exact after practice | Test errors before | After | After practice |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | 20 | 8 | 1 | 20 | 5,141 | 5,822 | 3,538 |
| 256 | 31 | 20 | 15 | 31 | 3,538 | 4,213 | 2,161 |
| 384 | 44 | 31 | 31 | 44 | 2,161 | 2,151 | 524 |
| 512 | 45 | 44 | 42 | 45 | 524 | 753 | 373 |

The three revisions added the true pair 16, 13 and 3 times while
evicting 5, 0 and 2 exact leaders. All **32 admissions** led to a
check in 1–5 scenes and a lasting exact leader in 5–24 updates
through the next interval. This includes reentries. Of 28 initial
omissions, 26 ended solved. One of the 20 initially intact lists
ended without its pair.

## What paid for the improvement?

All restricted methods share the first list and every forecast through
256. Window ranks on the last 128 observations only. Raw switches at
256 to pooled association over all observations. Permanent and Open
compute and ignore later rankings. Open also ignores the initial one.
Window added 29 useful pairs but evicted 37 exact leaders. Continuing
to accumulate conditional evidence mattered.

Errors on independent visible inputs. Late live covers scenes 385–640
and final covers the frozen test after 640, each 12,288 answers.
Lifetime covers 30,720. Common strict counts late answers where both
methods had a vote majority. The last column shows Cumulative errors
versus each alternative there.

| Method | Final exact | Late live | Lifetime | Final | Common strict |
|---|---:|---:|---:|---:|---:|
| Cumulative | 45 | 506 | 6,365 | 373 | — |
| Permanent | 20 | 3,588 | 10,118 | 3,540 | 424 / 3,506 of 12,096 |
| Window | 12 | 4,540 | 11,270 | 4,500 | 383 / 4,003 of 11,243 |
| Raw | 1 | 5,949 | 13,692 | 6,033 | 399 / 5,457 of 11,330 |
| Open | 41 | 2,344 | 9,675 | 924 | 392 / 1,620 of 10,796 |

Cumulative won all four comparisons separately on the earlier and
fresh groups. Every seed had seven or eight final exact leaders
and fewer late and final errors than Permanent. On the fresh group
alone Cumulative, Permanent and Open made **121, 752 and 396** final
errors per 4,096 answers. Cumulative lost to Open on 6502, 116 to
zero. Across seeds it corrected 924 of Open's final predictions
and spoiled 373. Versus Permanent it corrected 3,403 and spoiled 236.

With targets on an inaccessible independent ring, Cumulative made
6,193 final errors versus 6,237 Permanent and 6,094 Open. The joint
advantage disappeared in both groups. On visible late trials a
diagnostic refusal for demotion or a tied entry flagged 883 Cumulative
answers. Substituting historical majority would save 169 mistakes and
introduce 163. On hidden trials those counts were 10,582, 2,395 and
2,445. No substitution or refusal entered any score.

## Budget and checks

Every method makes 10,240 pair calls, updates 98,304 sender counts and
sorts 32 lists of 24 scores per seed and condition. Sender work is
four times C66's. Each receiver starts with **276 pair histories**
and 192 sender counters. After 128 the restricted bank has six
histories, 48 pair vote counts plus tables and priorities. Open
keeps 276 histories with 2,208 vote counts. All discard sender
counters after 512. These are learner state counts. The initial
peak is unchanged. Across six visible runs [training CPU time](/home/user/data/research/column/exp_00068/001_reopen/cpu.json)
was 2.08 seconds Cumulative and 3.16 Open, excluding probes,
checkpoint digests and file writes.

CPU, Python 3.12.3, standard library. Plan committed at `777e2d37`.
Run `make run verify OUT=/tmp/c68-new` here with a fresh path.
BASE defaults to the pinned C66 archive. Permanent and Open reproduced
its traces and scores. The closed exam stayed sealed.

Self-review with [independent reconstruction](../dev/check_reopen_links.py).
[Thirty tests](/home/user/data/research/column/exp_00068/tests-after.log) passed.
The [audit](/home/user/data/research/column/exp_00068/verify.log)
checked resident pair histories, 614,400 calls, 307,200 training
forecasts and 1,105,920 frozen forecasts. The [six-worker repeat](/home/user/data/research/column/exp_00068/compare.log)
matched four workers on evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00068/browser.log)
checked 768 selections at three widths.

Only two layouts were fresh. The targets never changed. **Proposed
next test** · At later revisions protect a leader whose four entries
support a consistent two-input rule. Count stale predictions if
the required pair changes without warning.
