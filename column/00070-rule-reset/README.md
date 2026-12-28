# c/00070 · Which local history delays a new XOR rule?

**Complete · 2026-12-28** · Source `c/00070` (`39220566`) · [Plan](../tasks/00061-rule-reset.md) · [Model](../dev/rule_reset.py) · [Reproduce](Makefile)

**Most recovery came from longer practice with more chances to change
inputs.** After a silent switch [C69](../00069-supported-pairs/README.md)
Support solved 17 of 64 receivers by 640. Three more revisions raised
this to 55 by 1,024. Clearing sender counts after a trusted rule
failed lifted it to **59**. Clearing votes nearly eliminated use
of the old rule but solved no additional receivers.

Prefer clearing sender counts alone for this clean change. This
passed the planned comparisons in both groups. Early results were
mixed and one layout lost a previously reachable solution.

[Compare predictions](/home/user/data/research/column/exp_00070/001_reset/comparison.html) · [Summary](/home/user/data/research/column/exp_00070/001_reset/summary.json) · [Histories](/home/user/data/research/column/exp_00070/001_reset/evidence.json)

## What changed after the alarm?

Each receiver predicts XOR of two among 24 independent fair bits.
At 385 the target shifts one position around a ring. One input
stays useful. The learner sees no cue. All methods follow C69
Support. After 128 rank senders by evidence conditional on the
majority of the other inputs. Keep four senders and six possible
pairs. Revise every 128 scenes through 896, reserving a fully
consistent leader's inputs. Check only a leader and challenger
each scene, predicting before feedback.

A local alarm fires on the first mistake by a leader with at least
32 observations, all four patterns seen and a two-input rule
agreeing with every prior report. **Support** keeps learning.
**Senders** clears the counts used to rank inputs. **Votes** clears
the active pairs' histories, ages, priorities and reserves. **Both**
clears both. Teach the two checked pairs the current report once
after any reset. The next revision stays on schedule.

All 47 receivers with an exact old leader raised an alarm on the
first disagreement, between 385 and 392. Their leaders had 118–306
checks. None of the other 17 raised an alarm. Among the 47, Support
solved 41 and Senders solved 45. All methods solved 14 of the 17.

## Errors after the switch

Live predictions cover 16,384 answers through 640 and 24,576 more
through 1,024. Each frozen test uses the same 16,384 fresh fair
answers. Test at 640 precedes that revision. Exact requires the
right pair and all four XOR votes at 1,024.

| Method | 385–640 | 641–1,024 | All live after switch | Test at 640 | Final test | Final exact |
|---|---:|---:|---:|---:|---:|---:|
| Support | 6,754 | 3,854 | 10,608 | 6,064 | 1,137 | 55 |
| Senders | 6,685 | 3,032 | 9,717 | 5,698 | 654 | 59 |
| Votes | 6,789 | 3,969 | 10,758 | 5,951 | 1,173 | 55 |
| Both | 6,647 | 3,054 | 9,701 | 5,701 | 654 | 59 |

On the six earlier seeds Senders made 6,886 live and 397 final
errors versus 7,526 and 620 for Support. On 6901 and 6902, C69's
fresh block, Senders made 2,831 and 257 versus 3,082 and 517.
At 640 that block still favored Support, 1,426 test errors versus
1,490. All eight layouts appeared in C69. Scenes after 640 are new.

Senders corrected 3,261 live predictions and spoiled 2,370. It
corrected 679 final answers and spoiled 196. On 39,141 live examples
with a strict vote from both, it made 8,877 errors versus 9,771.
Substituting historical majority on tied or demoted forecasts would
save 3,776 Senders mistakes and add 3,873. No substitution was used.
Both beat Votes in each block and tied Senders on every final answer.
The extra vote reset saved 16 live errors overall versus Senders,
with 26 more on the earlier block and 42 fewer on the other two seeds.

## Access and timing

Counts give receivers with both required inputs **after** each
decision. Each count also equals the number with exact leaders 128
scenes later. Every newly available pair became exact in 4–30
updates. No exact new leader was evicted.

| Method | 384 | 512 | 640 | 768 | 896 |
|---|---:|---:|---:|---:|---:|
| Support and Votes | 6 | 17 | 33 | 45 | 55 |
| Senders and Both | 6 | 19 | 37 | 51 | 59 |

Senders found the right pair earlier for 16 receivers and later for
11, counting never found as last. It saved 1,823 live errors among
the 16, lost 866 among the 11 and lost 66 on the 37 with unchanged
timing. Two layouts regressed on live errors, 6502 and 6801.

- **6501, receiver 4.** At 640 the new sender S6 ranked 14th with
  accumulated counts and fourth after reset. Senders admitted it,
  learned in 11 updates and saved 193 live errors.
- **6801, receiver 5.** Reset put new sender S4 first but pushed
  shared input S7 out. S7 ranked eighth, sixth, fifth and seventh.
  Support kept S7 and found S4 at 768. Senders never held both.
  This cost 138 live and 126 final errors.

Resetting votes alone changed **no sender list** with either ranking
history. It reduced forecasts using the exact old rule from 12,057
to 382 versus Support. On 20,486 disagreements between old and new
answers, Votes made 5,391 errors versus 8,256 for Support. The loss
on agreements outweighed this gain. Most receivers still lacked the
new pair just before the revision at 640.

## Controls, cost and checks

No alarm fired before the switch, on Static or on Hidden. The four
methods produced identical histories on each control. Static's last
missing pair returned at 640 and learned in eight updates. Final
errors were zero on Static and 8,144 on the inaccessible Hidden ring.

Each stream used 16,384 pair checks, 172,032 sender updates and 56
rankings. Each receiver holds 276 pair histories initially and six
after 128, plus 192 sender counters through the last revision.
Across 24 streams each method checked 51,404 mistakes for an alarm.
The resets cleared 9,024 counters for Senders or 282 pair histories
for Votes. Both paid both costs. [Training CPU time](/home/user/data/research/column/exp_00070/001_reset/cpu.json)
was 13.13–13.23 seconds per method, excluding digests, probes and
file writes.

CPU, Python 3.12.3, standard library. Plan `92b2bed8`, open probes
only. Run `make run verify OUT=/tmp/c70-new` here with a fresh path.
BASE defaults to pinned C69. Support matched the original histories,
votes and scores through 640. Sender counting now continues past 512.

Self-review by [independent reconstruction](../dev/check_rule_reset.py).
[39 tests](/home/user/data/research/column/exp_00070/tests-after.log) passed.
The [audit](/home/user/data/research/column/exp_00070/verify.log)
checked all alarms, 4,608 later decisions, 1,572,864 calls, 786,432
live and 3,670,016 frozen predictions. The [six-worker repeat](/home/user/data/research/column/exp_00070/compare.log)
matched four workers on evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00070/browser.log)
checked 2,880 selections at each of three widths.
[Totals](/home/user/data/research/column/exp_00070/metrics.log) · [Timing and ranks](/home/user/data/research/column/exp_00070/details.log)

A wrong report could consume the only alarm before a real change.
No noisy feedback or second change was tested. **Proposed next
test** · Save the trusted rule and check whether its return can be
detected within the same two calls, charging for false recalls.
