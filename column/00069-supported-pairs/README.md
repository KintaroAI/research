# c/00069 · Should a supported leader keep both inputs?

**Complete · 2026-12-28** · Source `c/00069` (`090574d8`) · [Plan](../tasks/00060-supported-pairs.md) · [Model](../dev/supported_pairs.py) · [Reproduce](Makefile)

**Protecting the leader prevented all seven later losses** on the
six [C68](../00068-reopen-links/README.md) streams. Support made
136 final errors versus 373 for Cumulative. Always protected every
leader and also made 136. Neither fresh stream threatened a correct
leader. The stationary criterion passed. The extra value of checking
support remains unresolved.

**After a silent change, only 17 of 64 receivers learned the new
rule.** The other 47 never had both required inputs together after
the change. More old predictions persisted with Support than with
Cumulative, but Support made fewer errors overall. Neither met the
planned recovery requirement. Limit protection to the stationary
setting studied here.

[Compare predictions](/home/user/data/research/column/exp_00069/003_support/comparison.html) · [Summary](/home/user/data/research/column/exp_00069/003_support/summary.json) · [Data and decisions](/home/user/data/research/column/exp_00069/003_support/evidence.json)

## A seven-decision difference

Eight receivers each predict XOR of two inputs among 24 independent
fair bits. The pair changes with the receiver. At 128 all restricted
methods select four senders using C68's cumulative score, the sum of
absolute covariances weighted by group sizes after grouping on the
majority of the other 23 bits. Each scene checks a leader and a
challenger. Only the leader predicts, before clean feedback.

At 256, 384 and 512 **Support** reserves both leading senders if all
four input patterns have appeared and one of ten rules using both
inputs fits every local report. Fill remaining slots by score.
**Always** reserves both unconditionally. **Cumulative** takes the
top four. Surviving pairs keep votes, entrants start empty and
evicted pairs leave no votes behind. No rule forces the next guess.
**Open** keeps all 276 pairs.

On Static, Support qualified 132 times in 192 decisions. All 132
leaders had the original pair and all four correct XOR votes.
Reservations changed the list only five times at 256 and twice at
512. All 37 pairs newly admitted after 128 reached an exact leader
in 5–25 updates and stayed exact through their interval.

| Static errors | 385–512 | 513–640 | Lifetime | Final test | Exact of 64 |
|---|---:|---:|---:|---:|---:|
| Support | 366 | 85 | 8,020 | 136 | 63 |
| Cumulative | 383 | 218 | 8,475 | 373 | 61 |
| Always | 473 | 88 | 8,256 | 136 | 63 |
| Open | 2,102 | 1,035 | 13,314 | 1,047 | 56 |

Each live half has 8,192 predictions. Lifetime covers 40,960. The
frozen test after 640 uses 16,384 fresh answers. On the earlier
six seeds Support corrected 150 late and 237 final mistakes versus
Cumulative without spoiling any. On 12,145 late cases with a strict
vote from both it made 296 errors versus 425. No seed regressed.
On fresh seeds 6901 and 6902 both methods made 95 late and zero
final errors, with identical predictions.

At **6802, receiver 5** the leader had 121 consistent reports when
S12 fell to fifth at 512. Keeping S6 and S12 saved 65 live errors and
121 on the test. The other final rescue was 6502, receiver 8. The
remaining 136 errors came from 6601, receiver 3. Its pair vanished
at the first, unprotected cutoff and never returned.

Always reserved 64 leaders with contradictions. Of those, 53 changed
the list. Support made 356 late errors versus 477 Always on the
earlier six, then 95 versus 84 on the fresh two. It failed the
criterion for preferring a support check over unconditional protection.

## When yesterday's rule survives

After the revision at 384, shift every target from adjacent ring
positions j and j+1 to j+1 and j+2. The learner has no warning.
Only one ranking follows, at 512, with 384 old and 128 new examples.
Evaluate both rules on identical probe inputs. Live errors count
the rule active at prediction time.

| Changed | 385–512 | 513–640 | Lifetime | New test | Old test | New exact | Old exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Support | 3,726 | 3,028 | 14,323 | 6,064 | 4,034 | 17 | 32 |
| Cumulative | 3,741 | 3,212 | 14,827 | 6,454 | 4,496 | 14 | 28 |
| Always | 3,775 | 3,135 | 14,605 | 6,315 | 3,475 | 15 | 37 |
| Open | 4,040 | 3,922 | 18,139 | 7,515 | 8,289 | 5 | 0 |

Support and Cumulative both had six new pairs available at the
switch. All six learned in 8–15 updates. At 512 all six qualified
under Support. Three needed protection. Cumulative evicted those
three. Both methods added 11 new pairs, all learned in 4–21 updates.
Open had all 64 throughout yet solved five, so access alone does
not explain performance across bank sizes.

Support ended with **12/48** new rules on earlier seeds versus nine
for Cumulative. It corrected 478 late predictions and lost 279.
On the final new test it corrected 698 and lost 308. Both methods
ended with **5/16** on fresh seeds, 1,730 late and 1,426 final errors
each. Both groups fell short of half recovered.

There was a cost where the rules disagreed. Support missed 5,521
of 8,160 such live examples versus 5,360 for Cumulative. It used
the exact old rule 8,758 times versus 7,711, making 4,329 versus
3,806 errors on those forecasts. At 6501, receiver 3, Support used
the old rule 229 times and missed 123 disagreements versus 69.
The new pair never entered for either method.

No obsolete leader qualified for Support at 512. Its decisions there
protected **new** rules only. Yet 53 receivers still had access to
their old pair. Of 8,758 stale forecasts, 7,904 came from demoted
leaders. A demoted pair can win when the alternatives also fail.
The old exact count fell from 44 to seven at the revision and rose
to 32 during practice. The comparison leaves stale ranking evidence,
persistent votes and limited time entangled.

## Controls, cost and review

Hidden uses an inaccessible independent target ring. None of the
192 Support decisions qualified. Support and Cumulative both made
8,194 final errors. Always made 8,202 and Open 8,167. Open's
unused support test passed 25 times here. Consistency can occur by
chance when a bank includes many lightly sampled pairs.

As a diagnostic, replacing tied or demoted Support forecasts by the
historical majority would save 161 late errors and introduce 145 on
Static, save 2,826 and introduce 2,940 on Changed, and save 3,203
and introduce 3,283 on Hidden. Reported scores use the original votes.

Per stream and method, 10,240 pair checks, 98,304 sender updates,
32 rankings and 24 support checks. Peak storage per receiver is 276
pair histories plus 192 sender counters. After 128 restricted banks
keep six histories with 48 vote counts, Open keeps 276 with 2,208.
All discard sender counters after 512. Across 24 streams [training
CPU seconds](/home/user/data/research/column/exp_00069/003_support/cpu.json)
were 8.40 Support, 8.44 Cumulative, 8.44 Always and 12.92 Open,
excluding state digests, probes and file writes.

CPU, Python 3.12.3, standard library. Open probes only. Plan
`593c3bd3` preceded source `9a9dfa70`. A narrow-screen viewer fix
in `090574d8` left the [evidence unchanged](/home/user/data/research/column/exp_00069/match.log).
Run `make run verify OUT=/tmp/c69-new` here with a fresh path.
BASE defaults to pinned C68. Cumulative and Open matched its earlier
Static and Hidden histories and scores.

Self-review by [independent reconstruction](../dev/check_supported_pairs.py).
[35 tests](/home/user/data/research/column/exp_00069/final-tests.log) passed.
The [audit](/home/user/data/research/column/exp_00069/003.log)
checked all ballots, 2,304 decisions, 983,040 calls, 491,520 live
and 2,031,616 frozen predictions. A [six-worker repeat](/home/user/data/research/column/exp_00069/final-compare.log)
matched four workers byte for byte on evidence, summary and viewer.
[Offline Chromium](/home/user/data/research/column/exp_00069/browser.log)
checked 1,728 selections at each of three widths.
[Totals](/home/user/data/research/column/exp_00069/metrics.log) · [Old rules and overrides](/home/user/data/research/column/exp_00069/details.log)

**Proposed next test** · After the first contradiction of a well
sampled local rule, separately reset sender statistics, pair votes
or both. Allow several more revisions and compare with more practice
alone. Only two layouts here were fresh. The switch was synchronous
and feedback was clean.
