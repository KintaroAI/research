# c/00117 · Can the visual selector resume learning after 48 updates?

**Complete · 2026-12-29** · Source `c/00117` (`ed3a6d65`) · [Plan](../tasks/00108-release-selector.md) (`4249c052`) · [Runner](../dev/release_selector.py) · [Makefile](Makefile)

**The delay prevented lasting collapse, but every delayed start
temporarily lost addresses.** The requirement was uninterrupted
routing after release. Both known starts and both fresh starts
failed that test. Delaying the selector gave 7, 12, 9 and 8 updates
below the routing threshold. All four recovered. Keeping the
selector frozen preserved every address throughout.

With immediate updates one known start and one fresh start ended
with a single route and 50% accuracy. Delayed finished with every
route and answer correct in all four cases. The pictures and upper
weights changed between the two comparisons. The same two fitted
selectors were used again. The symbol meanings stayed fixed throughout.

[Inspect the routes at every update](/home/user/data/research/column/exp_00117/001_release_selector/comparison.html) · [All counts and costs](/home/user/data/research/column/exp_00117/001_release_selector/summary.json) · [Independent reconstruction](/home/user/data/research/column/exp_00117/001_release_selector/run_verified.json)

## Hold the selector still while the new reader learns

Each of two boards shows four striped markers. A pair of pictured
symbols asks about two corners. A shared [C115](../00115-all-endpoints/README.md)
selector scores the symbols separately and chooses among 12 ordered
pairs. The [C113](../00113-patch-logic/README.md) Contrast sender and
comparison cell remain frozen. Together they publish one signed
number per board, positive if the requested markers differ.

A fresh upper attention cell sees these two numbers and their board
roles. It learns which board alone has a disagreement or whether
the comparisons agree. [C116](../00116-recursive-reuse/README.md)
solved this task with the selector frozen by 48 updates. Training
the fitted selector immediately lost a start. Test a fixed delay of
48, keeping the same streams, initial models and upper optimizer
across schedules.

| Schedule | Upper updates | Selector updates | Adam state at 240 |
|---|---:|---:|---:|
| Frozen | 1–240 | None | 953 scalars |
| Immediate | 1–240 | 1–240 | 1,920 scalars |
| Delayed | 1–240 | 49–240 | 1,920 scalars |

The two boards share 920 lower parameters and a 474-parameter
selector. The upper cell has 467. Adam uses 0.005. The selector
starts with [C115 All](../00115-all-endpoints/README.md) step 512
weights and a new optimizer clock on its first eligible update.
The upper clock continues through release. We verified identical
parameters, clocks and pre-update results through step 48 between
Frozen and Delayed.

## Compare the same visual systems twice

- **Known 11601 and 11602.** Exactly reproduce both C116 Contrast
  trajectories for Reuse (Frozen) and Continue (Immediate). All
  241 weight snapshots, 240 pre-update records and five common held
  summaries per fit matched before the fresh comparison began.
- **Fresh 11701 and 11702.** Replace upper initial weights, practice
  order, marker and symbol placements and backgrounds. Keep the
  corresponding C113 and C115 models and symbol keys from the
  first two starts. The same fitted selector that failed on 11601
  worked at the end on 11701. The one that succeeded on 11602 failed
  on 11702.

Use [C116's supervision and scoring](../tasks/00107-recursive-reuse.md).
Each update presents one paired scene with 16 × 16 marker assignments.
The only supervision comes from the final answers. Each training
question combines two different families from horizontal, vertical
and diagonal. Minimize the negative log likelihood after averaging
over 36 candidate combinations with the two route probabilities.
Read one hard choice per board for scoring.

Training uses even sums of marker and cue offsets. The 24 held
paired scenes per start use odd sums with every offset represented
twice per corner and symbol. There are 288 withheld same-family
tables and 576 practiced cross-family tables of 256 answers each.
This gives 73,728 and 147,456 answers respectively. They share
scenes and routes. Large counts here measure coverage.

## Check the failure and the optimizer first

All [205 checks](/home/user/data/research/column/exp_00117/001_release_selector/evidence.json)
passed before admission. The 186 upstream gates repeated the C116
pilot on 26 even and 24 odd scenes with the exact fitted networks.
Every marker, address and comparison survived. The smallest absolute
message was 0.8274 against 0.6 required. The analytic upper cell got
1,843,200 answers and every swapped target right. Always answering
equal or substituting a complementary request on either board
scored 50% against the original answers. Every required change and
invariance was recovered.

The first 24 Immediate updates matched C116 on both starts. On
11601 we recovered the original 48/192 address score and 48/288
ordered choices. All 288 requests used the bottom pair. All 221,184
answers were equal. On 11602 all 192 addresses and 288 ordered
choices were correct. A separate synthetic fixture with the same
optimizer path showed 49 upper updates in each arm, and zero, 49
and one actual selector updates through step 49 in the order above.
The [setup audit](/home/user/data/research/column/exp_00117/001_release_selector/setup_verified.json)
checked the boundary and both original outcomes independently.

## Every update matters

Evaluate the frozen snapshots offline. A routing loss means fewer
than 99% of 96 individual addresses or 144 ordered requests correct
**on either board**. Thus one wrong single address or two wrong
ordered choices on one board suffice. Collapse means only one
unordered pair is selected across all 288 requests.

Require no routing loss at any step from 49 through 240, actual
selector movement after release and a passing final upper task.
For each comparison require Frozen to pass on both starts and a
final Immediate routing loss on the designated known start or a
fresh start respectively. Both of those conditions held. The
delayed selectors all moved and passed at the end. Every one had
intervening losses, so neither comparison passed the registered
retention test.

| Start | Schedule | Updates below threshold | Worst addresses A / B | Worst ordered A / B | First collapse |
|---|---|---|---:|---:|---:|
| 11601 | Immediate | 1–240 | 24 / 24 | 24 / 24 | 15 |
| | Delayed | 55–57, 63–66 | 89 / 89 | 130 / 130 | None |
| 11602 | Immediate | 7, 13–16 | 85 / 85 | 119 / 120 | None |
| | Delayed | 49, 52, 57–62, 70–73 | 72 / 72 | 85 / 91 | None |
| 11701 | Immediate | 2, 25, 30 | 74 / 71 | 92 / 86 | None |
| | Delayed | 53–56, 64–68 | 75 / 77 | 96 / 94 | None |
| 11702 | Immediate | 2–240 | 24 / 24 | 24 / 24 | 202 |
| | Delayed | 49, 52, 56, 62–66 | 92 / 93 | 136 / 138 | None |

Minima are per board and can occur at different times. Frozen
retained 96/96 addresses and 144/144 ordered routes on each
board at every step in each start. Delayed last fell below threshold
at 73. The C116 checkpoints alone would miss **all four** temporary
drops after release, as steps 48, 120 and 240 were perfect.

## What did the losses cost?

The table gives the percentage correct across **all withheld**
answers. We scored full answers at these nine checkpoints and
measured routing alone between them. A perfect row after 48 can
coexist with a short routing failure between tests.

| Start | Schedule | 0 | 24 | 48 | 49 | 52 | 72 | 120 | 192 | 240 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11601 | Frozen | 25.00 | 74.91 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11601 | Immediate | 25.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 |
| 11601 | Delayed | 25.00 | 74.91 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11602 | Frozen | 50.00 | 75.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11602 | Immediate | 50.00 | 75.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11602 | Delayed | 50.00 | 75.00 | 100.00 | 99.31 | 92.88 | 90.80 | 100.00 | 100.00 | 100.00 |
| 11701 | Frozen | 50.00 | 75.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11701 | Immediate | 50.00 | 75.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11701 | Delayed | 50.00 | 75.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11702 | Frozen | 25.00 | 75.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 11702 | Immediate | 25.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 47.70 | 45.62 | 50.00 |
| 11702 | Delayed | 25.00 | 75.00 | 100.00 | 99.31 | 96.53 | 100.00 | 100.00 | 100.00 | 100.00 |

### Cases with both requested operands

A table is representable if both selected pairs have the right
corners in either order. For every wrong unordered route at each
upper checkpoint the independent audit verified that flipping a
missing marker reversed the requested comparison and left the
selected message unchanged.

Both known and fresh Delayed runs were perfect on all cases at
step 48 and at every checkpoint from 120 onward. The following
five checkpoints were the only Delayed scores below 100% after
release. The two all-case columns count correct answers out of
73,728 and 147,456. The other columns show correct over eligible.

| Start | Step | All withheld | Eligible withheld | All practiced | Eligible practiced |
|---|---:|---:|---:|---:|---:|
| 11602 | 49 | 73,216 | 72,704 / 72,704 | 146,432 | 145,408 / 145,408 |
| | 52 | 68,480 | 63,488 / 63,488 | 136,576 | 125,952 / 125,952 |
| | 72 | 66,944 | 60,416 / 60,416 | 133,504 | 119,808 / 119,808 |
| 11702 | 49 | 73,216 | 72,704 / 72,704 | 146,432 | 145,408 / 145,408 |
| | 52 | 71,168 | 68,608 / 68,608 | 142,336 | 137,216 / 137,216 |

At these snapshots every error came from a case with a missing
operand. At 49 both affected starts still scored 99.31% overall.
One wrong address on a board was enough to miss the routing gate.

At 240 the two failed Immediate runs each scored 36,864/73,728
withheld and 73,728/147,456 practiced. Both used just one pair on
both boards. It was the bottom pair on 11601 and the right pair
on 11702. They always answered equal. They got 3,072/6,144 eligible
withheld answers correct and had no eligible practiced cases.
Complementing either request changed no selected pair or answer.

The other ten fits finished with all cases eligible and correct.
They cleared all [C116 gates](../tasks/00107-recursive-reuse.md)
in both splits. All addresses and ordered routes, all 288 and 576
whole tables and all 1,536 answers in each lower-outcome subgroup
were correct. Exchanging the two messages reversed the required
answers perfectly. Complementing either single request changed
all 144 selected pairs on the affected board. On the original
labels accuracy fell to 50%. All required changes and invariances
were recovered.

## Work and optimizer movement

Each entry below gives hard mistakes before updates out of 61,440
practice answers. The two right columns give final Euclidean
displacement from the starting selector weights. Frozen never
moved. Both learning schedules changed the weights at **every**
eligible update. The final distance was also the maximum except
for Immediate on 11702, which peaked at 1.457 at update 213.

| Start | Frozen | Immediate | Delayed | Immediate distance | Delayed distance |
|---|---:|---:|---:|---:|---:|
| 11601 | 3,328 | 31,120 | 3,456 | 0.797 | 0.549 |
| 11602 | 3,072 | 3,136 | 3,488 | 0.735 | 0.468 |
| 11701 | 3,248 | 3,344 | 3,504 | 0.868 | 0.611 |
| 11702 | 4,160 | 31,608 | 4,160 | 1.456 | 0.713 |

At equal **selector** update count, compare Immediate at 192 with
Delayed at 240. Immediate had 50.00%, 100%, 100% and 45.62% on
withheld pairings in start order. Delayed had 100% on all four.
This check leaves different upper training lengths and data segments.
The main comparison at equal upper updates leaves 48 fewer selector
steps for Delayed.

Every fit uses the same 122,880 patch and 46,080 comparison calls
cached once per start across arms. Each arm additionally makes 960
selector tile evaluations and 2,211,840 upper evaluations in
practice. Fitting the four starts took 19.60 CPU seconds for Frozen,
20.17 for Immediate and 20.42 for Delayed. The comparison took
126.02 CPU seconds and 217.41 wall seconds on one compute thread
including lower caching, writing histories and evaluating snapshots.
Timing here accounts for work on this machine under shared load.

## Limits and next test

This is a stationary task with two fitted visual systems. A release
can look successful in a late test while causing an interruption
that matters during use. The delay also increased practice mistakes
on both starts that already worked with immediate updates. The
experiment does not establish a safe release time or the ability to
learn a new symbol mapping.

The first selector update moved the weights by 0.095–0.102 with
Immediate and 0.101–0.104 with Delayed. A follow-up could test a
lower selector learning rate at both start times while leaving
the upper rate fixed. Require continuous address retention on
unchanged cues and separately test learning a changed mapping
before recommending that schedule.

## Reproduction

From this directory run `make test verify view` for the local archive.
All 62 tests passed, including [five new checks](../dev/test_release_selector.py).
The [NumPy verifier](../dev/check_release_selector.py) regenerated
the streams, images and schedules. It matched all 2,880 pre-update
records across 737,280 answers, 555,264 individual addresses,
832,896 ordered choices, 23,887,872 held upper decisions and
their exchanged-message decisions. It verified 3,873 missing-marker
cases and checked weight sequences, counter histories and scores.
It does not independently reconstruct Adam gradients.

For a separately authorized run, use a fresh absolute `OUT` for all
targets. The [admission file](../tasks/00108-release-selector.json)
pins the C113 and C115 models and C116 references. Run `make setup`,
admit `evidence.json` in the lab, then run `make run verify view`.
The [recorded configuration](/home/user/data/research/column/exp_00117/001_release_selector/run.json)
uses CPU float64 for model computations. The [offline viewer](../dev/release_selector_view.py)
contains the complete selector trajectories and all held tile images.
A local Chromium check covered 1,160 displayed states and viewport
widths from 320 to 1,280 pixels.
The closed exam stayed sealed.
