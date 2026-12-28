# c/00078 · Can one distinguishing observation select an already learned pair?

**Complete · 2026-12-28** · Source `c/00078` (`625ab0f6`) · [Plan](../tasks/00069-first-disagreement.md) · [Runner](../dev/first_disagreement.py) · [Reproduce](Makefile)

**One clean disagreement repaired all 16 wrong routes.** Reading
two frozen pairs and switching to the one supported by feedback
cost 16 live mistakes against 64 for ordinary two-check learning.
Neither vote table needed an update. Ordinary learning caught up
after the fourth distinguishing scene and tied at the end.

Updating the two strongest pairs also caught up, then **lost all
16 repairs** during familiar practice. The first misleading
disagreement exposed another risk. Switching immediately displaced
every correct route. Waiting for two confirmations avoided those
losses at a cost of 16 extra mistakes on the clean stream.

[Replay changes of route](/home/user/data/research/column/exp_00078/003_routes/comparison.html) · [Scores](/home/user/data/research/column/exp_00078/003_routes/summary.json) · [Initial votes, scenes, choices and feedback](/home/user/data/research/column/exp_00078/003_routes/evidence.json)

## Follow a repair and its loss

Choose **7401, Clean, receiver 4**. At scene 75, slots 2 and 23
predict 1 and slots 13 and 14 predict 0. The active reader predicts
1. Feedback says it was wrong. Switch puts slots 13 and 14 in
charge of the next prediction.

Choose **Rank** and jump to its two route changes. At scene 334
it finally takes the same route. At 354 both pairs predict 1,
the right answer on this familiar scene. The older pair wins
back the lead. It misses all 448 reserved cases at the final test.

## What was available before the first scene?

Recover the exact final upper histories from [C76 Ambiguous](../00076-held-messages/README.md),
using its four layouts and frozen lower forecasts. Each of eight
lower cells had learned XOR of adjacent raw bits. Upper receiver
*j* needs XOR of messages *j* and *j+2* modulo eight. On its
practice half, messages *j+4* and *j+6* always gave the same XOR.
Both pairs remain valid for every familiar scene. On the other
half their answers always disagree. Each new raw input feeds the
same eight frozen lower predictors. Their forecasts occupy the
same hidden positions among 16 fresh distractors as in C76.

C76 gave each layer separate supervision. Here the lower layer
and each upper cell's four sender positions stay fixed. Each
cell has the six pair histories among those positions. Choose
the two highest existing priority records once before the
continuation. Use lower pair ID to break ties. The priority
already records demotion, whether the error reserve is nonnegative,
number of untied votes and lifetime checks.

Only **after** selection did the evaluator compare the readers
with the two solutions. The [reconstructed histories](/home/user/data/research/column/exp_00078/final-metrics.log)
gave the following support. Every one of the 64 selected tables
had all four votes, read 0110 and had zero contradictions.
No other pair among the six had complete, consistent votes with
at least 32 checks. No search using new predictions was necessary.

| Initial rank | Lifetime checks | Fewest checks on any one input pattern | Error reserve |
|---|---:|---:|---:|
| First | 629–1,024 | 148 | 16 |
| Second | 85–179 | 15 | 16 |

## Two calls and one correctness report

Both readers make a forecast before the report. Only the first
forecast is submitted. Score it immediately. The cell gets one bit
saying whether its answer was correct. It gets no event time, route
label, opponent score, stream identity or warning about false reports.

| Policy | Readers | Response |
|---|---|---|
| Hold | Initial top two | Always retain the original leader |
| Switch | Initial top two | When predictions differ and the leader is reported wrong, switch |
| Confirm | Initial top two | Require two such losses in successive disagreements |
| Count | Current leader and least checked other pair | Update both and rerank as in [C72](../00072-six-from-start/README.md) |
| Rank | Current top two | Update both and rerank just as Count does |

Hold, Switch and Confirm keep every component frozen. Agreement
leaves the route and any waiting confirmation unchanged. A
disagreement favoring the incumbent clears the waiting confirmation.
Rank tested the same readers as Switch on every Clean scene with
the ordinary update rule.

## Clean feedback

Each layout has 512 new scenes. Eight **events** use eight different
vectors on which the two solutions disagree. The first event is
randomly timed. Then come 128 familiar scenes, the second event,
128 more familiar scenes, a burst of six events and a familiar
tail. Receiver IDs start at zero. Each ID outside the initial list
below needed repair. The reversal column gives when Rank lost those
repairs.

| Layout | Initially correct IDs | E1 | E2 | E3 | E4 | E8 | Reversal | Tail length |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7401 | 0, 2, 5, 7 | 75 | 204 | 333 | 334 | 338 | 354 | 174 |
| 7402 | 1, 4, 6, 7 | 73 | 202 | 331 | 332 | 336 | 352 | 176 |
| 7601 | 2, 3, 4, 5 | 95 | 224 | 353 | 354 | 358 | 374 | 154 |
| 7602 | 0, 3, 5, 6 | 69 | 198 | 327 | 328 | 332 | 348 | 180 |

**Switch** repaired all four wrong routes on every layout
immediately after E1. It kept all four correct routes. **Confirm**
repaired the others at E2. **Count** repaired them at E4, the
second consecutive distinguishing scene of the burst. All three
kept their repairs. **Rank** repaired the same receivers at E4
and lost them 16 familiar scenes after E8. **Hold** never repaired
one. These timings account for every Clean receiver.

### Live mistakes

FalseFirst repeats Clean with the first distinguishing report
inverted for each receiver. All later reports are true. Counts
below pool four layouts. Each row has 16,384 live predictions,
256 on distinguishing scenes. Lost counts changes away from the
intended route. It includes a later reversal of a successful repair.

| Stream | Policy | E1 | E2 | E3 | E4 | E5–8 | All mistakes | Switches | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | Hold | 16 | 16 | 16 | 16 | 64 | 128 | 0 | 0 |
| Clean | Switch | 16 | 0 | 0 | 0 | 0 | 16 | 16 | 0 |
| Clean | Confirm | 16 | 16 | 0 | 0 | 0 | 32 | 16 | 0 |
| Clean | Count | 16 | 16 | 16 | 16 | 0 | 64 | 16 | 0 |
| Clean | Rank | 16 | 16 | 16 | 16 | 0 | 64 | 32 | 16 |
| FalseFirst | Hold | 16 | 16 | 16 | 16 | 64 | 128 | 0 | 0 |
| FalseFirst | Switch | 16 | 32 | 0 | 0 | 0 | 48 | 48 | 16 |
| FalseFirst | Confirm | 16 | 16 | 16 | 0 | 0 | 48 | 16 | 0 |
| FalseFirst | Count | 16 | 16 | 16 | 16 | 0 | 64 | 16 | 0 |
| FalseFirst | Rank | 16 | 16 | 16 | 16 | 0 | 64 | 32 | 16 |

### Did the gain last?

Reserve the other 56 distinguishing vectors from the entire
continuation. At each checkpoint test eight fresh scenes per
vector, balanced across the two raw ring orientations. This
makes **14,336 reserved predictions** across all layouts.
The initial error count was 7,168 for every row. Scores after E1
and E2 matched those at the end of each gap, and E4 scores held through
E8. All 13 checkpoints are in the viewer. Probes never teach.

| Stream | Policy | Errors after E1 | After E2 | After E3 | After E4 | End |
|---|---|---:|---:|---:|---:|---:|
| Clean | Hold | 7,168 | 7,168 | 7,168 | 7,168 | 7,168 |
| Clean | Switch | 0 | 0 | 0 | 0 | 0 |
| Clean | Confirm | 7,168 | 0 | 0 | 0 | 0 |
| Clean | Count | 7,168 | 7,168 | 7,168 | 0 | 0 |
| Clean | Rank | 7,168 | 7,168 | 7,168 | 0 | 7,168 |
| FalseFirst | Hold | 7,168 | 7,168 | 7,168 | 7,168 | 7,168 |
| FalseFirst | Switch | 14,336 | 0 | 0 | 0 | 0 |
| FalseFirst | Confirm | 7,168 | 7,168 | 0 | 0 | 0 |
| FalseFirst | Count | 7,168 | 7,168 | 7,168 | 0 | 0 |
| FalseFirst | Rank | 7,168 | 7,168 | 7,168 | 0 | 7,168 |

Switch beat both learning controls by 50 points immediately and
after the first gap, exceeding the planned 25. Its cumulative
advantage on Clean was 48 live mistakes against either. At the
end only the advantage against Rank remained.

## Why Rank relapsed

[Trace the reserves](/home/user/data/research/column/exp_00078/final-mechanism.log).
An update that raises the minimum number of contradictions costs
16 reserve points. A consistent update earns one. Reserve ranges
from −16 to 16. The priority tests only whether it is nonnegative.

1. On Clean the first correct report of a mistake took the leader’s
   reserve from 16 to zero. It still won on lifetime checks.
   Familiar practice restored the reserve before E2 and again
   before E3.
2. E3 and E4 were consecutive. The same pair fell from 16 to
   zero to −16. Its rival took over. Count had actually checked
   the correct rival at E1 in just 2 of 16 cases needing repair
   and at E4 in 5 of 16. It could promote the stored rival based
   on the old leader's loss.
3. Count gave the displaced pair **zero further checks** through
   scene 512. Rank gave it 2,800 across the 16 receivers. The
   burst kept the old pair at −16. Sixteen subsequent familiar
   updates raised it to zero and its longer history won again.

For 7401 receiver 4, the displaced pair had 988 checks at the
return against 439 for the correct pair. Neither table had
changed its four answers. Count's retention here depended on
which reader continued to get practice. Longer retention remains
untested.

## Misleading reports and familiar forecasts

A false report on a familiar row gives no reason to prefer one
of two agreeing forecasts. In **Quiet** all 512 scenes were
familiar. **FalseFamiliar** inverted the report at E1's time on
the same scenes. Every method made zero mistakes and zero switches
in both conditions. All retained their original 7,168 reserved
errors. Across all four streams and every method there were
**zero familiar mistakes** both live and on the separate frozen
probes of 512 familiar scenes per layout.

A false report on a disagreement favors exactly the wrong reader.

- **Switch** lost all 16 initially correct routes at E1 and left
  the 16 others wrong. All 32 missed E2 before recovering together.
- **Confirm** preserved all 16 correct routes. The others missed
  E1, E2 and E3, then recovered. It matched Switch's 48 live
  errors here. After E2, Switch had already fixed every route
  while Confirm still had 16 to fix.

Use Switch for reliable reports under these conditions. Confirm
met the protection criterion on the misleading stream, with a
clean delay of 129 scenes. One false report at a fixed position
does not establish how often noise makes that delay worthwhile.

## Cost, checks and scope

Each policy gets 8,192 live upper reads per layout and stream.
The frozen rules rank six cached priorities once per receiver
and can retain just two pair IDs and two four-entry tables.
Switch adds one route bit. Confirm adds one more pending bit.
The full histories and evaluator's target IDs are stored for
audit. No frozen decision reads the discarded candidates.

Count and Rank keep all six histories. Both update 8,192 pairs
and inspect six priorities and five challenger records per
receiver at initialization and after each update. All methods
share eight frozen bottom forecasts per scene, equivalent to
4,096 lower reads per continuation. The runner cached these for
512 familiar and eight substitute scenes per layout. The 960
probe scenes per layout cost 7,680 more shared lower reads.
We reused these probes across checkpoints and policies.
Each policy also pays two upper reads on the probes, 199,680
reads per layout and stream across 13 checkpoints. Reconstructing
C76’s final state once per layout used 8,192 frozen lower reads and
16,384 upper pair checks on the archived practice stream. C76’s
original two supervised training stages are shared prior work.

All four layouts already had both solutions in the top two.
This study measures selection given that history. It leaves
discovery with missing skills, changes of task and repeated noise
open. **Proposed next test** · Vary the spacing and reliability
of disagreements at matched counts. Keep both readers frozen
and compare immediate selection with confirmation when a delay
can expose more mistakes.

## Reproduction

CPU only. Plan `a5ed6247` preceded runner `b0fb1002`. Commit
`625ab0f6` added viewer links to the route changes and updated
the output path. From this directory with C76's pinned evidence
and two fresh destinations run

```sh
make run verify OUT=/tmp/c78-first
make run verify OUT=/tmp/c78-repeat
make compare OUT=/tmp/c78-first REPEAT=/tmp/c78-repeat
```

[61 tests](/home/user/data/research/column/exp_00078/tests-final.log)
passed. Self-review via [separate signed vote replay](../dev/check_first_disagreement.py)
verified the prior digests, all 655,360 live reads and 15,974,400
frozen reads, including both readers, on [the run](/home/user/data/research/column/exp_00078/final.log)
and [repeat](/home/user/data/research/column/exp_00078/final-repeat.log).
[Scores, evidence and viewer matched byte for byte](/home/user/data/research/column/exp_00078/final-compare.log).
The viewer change preserved the first run's scores and evidence.
[Offline browser checks](/home/user/data/research/column/exp_00078/final-browser.log)
covered 640 scene panels at each of three widths. The closed exam
stayed sealed.
