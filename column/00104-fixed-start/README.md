# c/00104 · Did the starting inputs or the start time change relearning?

**Complete · 2026-12-28** · Source `c/00104` (`226ba19f`) · [Plan](../tasks/00095-fixed-start.md) · [Runner](../dev/fixed_start.py) · [Reproduce](Makefile)

**Practice timing explained most of [C100’s](../00100-rule-return/README.md)
1,148 extra mistakes after rejecting a wrong memory.** Holding
the starting pair fixed at A left 1,504 extra errors. Holding it
at B left 1,012. Both exceeded half the gap in each group.

**The advantage of waiting reversed on a fresh walk.** Starting
promptly saved 1,048 errors at A and 1,716 at B. Neither timing
nor input choice earned a recommendation across walks.

[Inspect a restart](/home/user/data/research/column/exp_00104/001_fixed_start/comparison.html) · [Scores](/home/user/data/research/column/exp_00104/001_fixed_start/summary.json) · [Histories](/home/user/data/research/column/exp_00104/001_fixed_start/evidence.json)

## Change one thing at a time

Eight lower cells predict XOR or XNOR on two of 24 inputs.
Each has two learned upper XOR readers. Two opposite senders
on one four-cycle saved rule A when they learned B. After
1–128 unchanged scenes in **Mixed**, one needs A again. The
other needs the input common to A and B paired with a new
input, with a fresh XOR/XNOR sign. Only this sender needs
practice.

Repeat C100’s 1,280 scenes. Four distinct raw bits flip each
step. **Fresh** repeats Mixed with new flips and distractors
from the first scene, keeping the base vector, roles, switch
time and 512 reserved fair probes. No walk hit a probe.
All 28 layouts are reused. They share four upper networks.

After each prediction, two successful readers confirm the
sent bit. Two failures with both other readers on the cycle
passing confirm the opposite bit and trigger an alarm.
Two simultaneous sender errors can delay evidence. No lower
labels or change signals reach the learner. After the first
alarm, keep sending B while testing A on four usable scenes.

- **CheckA** and **CheckB** restore A only on four matches.
  A mismatch opens practice at the fourth usable check.
- **Blind** and **BlindB** restore A regardless. Another alarm
  opens practice. All four methods keep one local pair ID
  through this decision. CheckB and BlindB start practice
  with B’s inputs. CheckA and Blind start with A’s.
- **Recall** checks and uses the deployed pair when practice
  opens, B after rejection and A after mistaken restoration.

Add the two lowest other IDs and start six empty pair histories.
Anchor the sign to the trusted bit at opening. Begin predicting
and learning on the next scene with [C95’s](../00095-second-check/README.md) two checks and
128-scene reviews. In Mixed and Fresh, changing IDs preserved
every prediction, alarm and anchor through opening. Changing
timing at fixed IDs preserved all four starting inputs.
Neither start included the full new pair.

## Rejected memories

Count errors on the new sender’s two upper answers from the
change through scene 1,280. The gap is Recall minus Blind.
Each row adds up two ways. Starting with CheckB, go through
CheckA (first two contributions) or BlindB (last two).
Timing means checked minus blind. Inputs mean B minus A.

| Walk | Rejected | Gap | Inputs early | Timing at A | Timing at B | Inputs late |
|---|---:|---:|---:|---:|---:|---:|
| Mixed earlier | 9/12 | +480 | −340 | +820 | +478 | +2 |
| Mixed later | 14/16 | +668 | −16 | +684 | +534 | +134 |
| Fresh earlier | 9/12 | −756 | −264 | −492 | −968 | +212 |
| Fresh later | 13/16 | −668 | −112 | −556 | −748 | +80 |

Timing includes temporary use of A, a new reference scene,
shifted examples and changes in when learning stops. At fixed
B in Mixed, starting a median three scenes sooner helped 12
senders and hurt 11. It saved 74 errors through opening and
70 in the first 128 practice scenes. It cost 576 in the
remaining practice counted equally on both sides and 580
in unmatched practice. Eight senders practiced longer, two
less, for 896 extra scenes overall. On Fresh the same
comparison saved 896 practice scenes. [Breakdown](/home/user/data/research/column/exp_00104/stages.log)

On 9504, L1 started with inputs 9 and 15 and needed 9 and
22. Opening at 30 versus 39 meant 512 versus 384 practice
scenes and 544 versus 238 errors. On Fresh, openings at 32
and 41 both took 512 scenes but yielded 378 versus 572 errors.
A [post hoc check](/home/user/data/research/column/exp_00104/matched.log)
restricted both walks to the same 19 rejections. The gap
still reversed from +962 to −994.

**Proposed test.** Keep contact revisions every 128 scenes
and check readiness more often. Does a small start shift
still cost a full block of practice?

## All new rules

First 32 / total errors over 1,792 / 67,758 answers per
Mixed or Fresh row. **Novel** replaces both rules, doubling
the denominators. Four chance matches on a wrong rule
made Recall and Blind identical for five Mixed senders
and six Fresh senders. Every usable check gave the right bit.

| New rules | Recall | CheckA | CheckB | Blind | BlindB |
|---|---:|---:|---:|---:|---:|
| Mixed | 882 / 8,974 | 888 / 9,330 | 890 / 8,968 | 878 / 7,826 | 890 / 7,956 |
| Fresh | 832 / 7,254 | 842 / 7,630 | 832 / 7,334 | 816 / 8,678 | 860 / 9,050 |
| Novel | 1,792 / 15,498 | 1,780 / 16,050 | 1,788 / 15,472 | 1,814 / 15,636 | 1,798 / 15,436 |
| Novel one at a time | 1,792 / 15,498 | 1,770 / 15,892 | 1,788 / 15,472 | 1,814 / 15,636 | 1,812 / 15,926 |

The last row changes only one saved-rule holder per run and
scores its readers. Others keep Recall for CheckA and CheckB,
Blind for BlindB. **Retaining B after blind restoration cost
290 errors in isolation but saved 200 when deployed together.**
The other sender’s choices shifted six practice openings.
A seventh sender had the same opening but different errors
while waiting. CheckA shifted five openings and one restoration
decision. [Interaction checks](/home/user/data/research/column/exp_00104/interactions.log)

Every returning sender restored correctly without practice.
On **Return** both came back, costing 466 errors per method.
**Stay** never woke. Each method left all 896 unchanged cells
untouched. Every final rule was correct in the inherited
orientation. Each case had 51,200 literal lower probe errors
from common sign reversals, zero after alignment. No upper
errors occurred before the switch, outside affected readers,
in the last 256 scenes or on frozen probes.

## Costs and verification

Totals across five cases per policy. The last row charges
all 168 extra full networks for the isolated comparisons.

| Method | Checking scenes | Practice scenes | Pair updates | All live pair evaluations | Neighbor queries | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Recall | 1,142 | 41,856 | 47,640 | 2,910,198 | 4,642 | 5.15 |
| CheckA | 1,147 | 42,368 | 48,188 | 2,910,715 | 4,791 | 4.98 |
| CheckB | 1,143 | 41,984 | 47,792 | 2,910,327 | 4,630 | 4.97 |
| Blind | 1,164 | 41,856 | 47,608 | 2,910,220 | 4,724 | 4.96 |
| BlindB | 1,159 | 42,240 | 48,030 | 2,910,599 | 4,736 | 5.36 |
| Isolated | 1,939 | 123,008 | 140,480 | 3,565,587 | 20,564 | 8.37 |

Each full policy used 1,433,600 upper reports and twice as
many deliveries. Add eight edge transmissions per query,
two change bits and 24 input scores per practice scene.
Checking or practice costs two lower evaluations, idle one.
An extra pair ID needs nine bits including empty. Up to
12 pair histories trained at once. Sampled state stayed
below 18 kB. CPU includes logging. The shared [C100 start](../00100-rule-return/README.md#costs-and-verification)
already cost 594,816 pair evaluations after earlier training.
[Counts](/home/user/data/research/column/exp_00104/counts.json) · [Resources](/home/user/data/research/column/exp_00104/001_fixed_start/resources.json)

Plan `815b9bad` preceded code and runs. CPU and open probes.
Run `make run verify OUT=/tmp/c104-new` with the pinned C100
archive. [117 tests](/home/user/data/research/column/exp_00104/tests-after.log)
passed. Self-review by [separate reconstruction](../dev/check_fixed_start.py)
[verified](/home/user/data/research/column/exp_00104/verify.log)
C100 histories and costs, every forecast, opening, update and
decision across 868 runs. An [audited repeat](/home/user/data/research/column/exp_00104/repeat-verify.log)
[matched](/home/user/data/research/column/exp_00104/compare.log)
scores, histories and viewer byte for byte. [Offline Chromium](/home/user/data/research/column/exp_00104/browser.log)
checked 672 views per width.
[Source hashes](/home/user/data/research/column/exp_00104/source.sha256) · [Results](/home/user/data/research/column/exp_00104/results.sha256)

The shared [smoke command](/home/user/data/research/column/exp_00104/smoke-command.log)
flattened its Python onto one line, commenting out every
assertion. [Running the blocks directly](/home/user/data/research/column/exp_00104/direct-all.log)
passed 27 of 29 with seed zero. Test 7 expects a second path
without creating the first. Test 24 found only one streaming
mode. C104 uses explicit paths and Boolean tables. Its 117
unit tests ran separately.
