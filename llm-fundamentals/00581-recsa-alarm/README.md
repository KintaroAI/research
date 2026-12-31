# F581 · Can an abrupt change justify an earlier call?

**All six rules missed the combined target** · [Plan](../tasks/00569-recsa-alarm.md) · [Checks](../tasks/00569-recsa-alarm.json)

Measure the benefit and cost of allowing a favorable recent
suffix or a distant match to authorize a passage lookup.

[Runner](../dev/recsa_alarm.py) · [Change detectors](../dev/recsa_alarm_data.py)
· [Scoring](../dev/recsa_alarm_score.py) · [Tests](../dev/test_recsa_alarm.py)
· [Audit](../dev/audit581.py) · Source `f3cfb7d6` · Tag `exp/00581`

**Suffix helped, but retained only 52% of the available
source-specific savings.** Relaxing it to half a bit kept
85.3% while consuming 5,940 of the 11,704 original intact
calls, above the 2,926 budget. Our strongest low-cost option
was the two-bit rule at 66.3% retention.

### Allow early calls after a surprising change

On [F579's 1,536 triplets](../00579-recsa-permute/README.md)
keep the same full path, original call permissions and local
four-bit schedule. Add an exception if the short model beats
the long model on a suffix of the last 32 observed IDs.
Compare this with watching the full block, or noticing an
observed ID that cost the long model eight bits or more when
a distant earlier phrase had its continuation right. The first
decision has no matching vote and uses only visible prompts.

| Permission | First 32 | Full 128 after removal subtraction | Contacts | Interrupted calls | Intact calls |
|---|---:|---:|---:|---:|---:|
| Original | .04451 | .02413 | 901 | 14,817 | 11,704 |
| Four | .00212 | .01051 | 604 | 6,230 | 71 |
| FullBlock | .00349 | .01165 | 646 | 6,452 | 220 |
| Suffix at 4 bits | .00450 | .01253 | 665 | 6,634 | 350 |
| Lower at 2 bits | .01417 | .01601 | 753 | 7,695 | 1,458 |
| HalfBit | .02823 | .02057 | 855 | 10,933 | 5,940 |
| Match | .00670 | .01236 | 682 | 6,521 | 163 |
| Either | .00866 | .01404 | 725 | 6,870 | 441 |

First 32 gives savings against the no-passage reader on
interrupted text only. Both price columns are bits per subword.
Contacts count returning windows reached. Call totals cover all
24,576 opportunities in each placement. The primary Suffix rule
improved the source-specific gain over Four by .00202 [.00115,
.00296], missing 80% of Original by .00677 [.00449, .00917].
It cost .000057 extra over Anchor on intact targets.
No methods cleared all limits. This is a reused development
panel with a particular transposition and no latency test.

Use the [Makefile](Makefile) on CPU with fresh OUT, run
`make test preflight`, inspect, then `make run verify`. Anchors,
controls, timing, planted shifts and unused passage checks
passed. A fresh replay matched. Independent CPU checks verified
the schedules, joint likelihoods, decisions and paired intervals
with the original 5,000 block draws. Both development suites
passed.
