# c/00118 · Will a tenfold smaller selector step preserve the addresses?

**Complete · 2026-12-29** · Source `c/00118` (`8b55656b`) · [Plan](../tasks/00109-selector-rate.md) (`75d886cf`) · [Runner](../dev/selector_rate.py) · [Makefile](Makefile)

**Yes on all four C117 starts.** Keeping the selector frozen for
48 updates and then training it at 0.0005 preserved every address
and ordered choice at every update. The weights changed on all
192 active steps of every run. The original 0.005 rate reproduced
all 36 steps with routing loss across the four trajectories.

Both schedules finished with perfect answers. Their difference
was visible during training. The selector rate changed on the
same, previously examined starts with the same symbol meanings.
The result leaves open whether these smaller updates can teach
a changed mapping.

[Inspect each rate and the first mistaken symbol](/home/user/data/research/column/exp_00118/001_selector_rate/comparison.html) · [Counts and margins](/home/user/data/research/column/exp_00118/001_selector_rate/summary.json) · [Independent verification](/home/user/data/research/column/exp_00118/001_selector_rate/run_verified.json)

## Change one learning rate

Repeat [C117 Delayed](../00117-release-selector/README.md). A
pictured symbol names a corner of a 40 × 40 board. Each board
gets two symbols and four striped markers. A shared, fitted
[C115](../00115-all-endpoints/README.md) selector scores the
two symbols separately and chooses among 12 ordered pairs. The
[C113](../00113-patch-logic/README.md) Contrast sender and receiver
remain frozen. Each board publishes one signed number, positive if
its two selected markers differ.

A new upper cell sees just the two messages and their roles. Its
three classes describe which board alone has a disagreement or
whether the two comparisons agree. Each update supplies 256 final
labels from crossing all marker assignments on one pair of scenes.
Training marginalizes the 36 candidate comparisons. Before each
update and in held tests, commit to one ordered choice per board.
No intermediate labels enter the updates.

Both schedules train the upper cell with Adam at 0.005 for 240
steps. Keep the selector fixed through step 48. Start its Adam
clock at 49 and retain the upper state. **Standard** uses 0.005
for the selector. **Small** uses 0.0005 for it. Match C117's
four starts with their two fitted visual systems, initial upper
weights, practice order, image streams and exact test scenes.
No new random sample was drawn for confirmation.

## Check the visual path and reproduce the interruptions

All [232 setup checks](/home/user/data/research/column/exp_00118/001_selector_rate/evidence.json)
passed. The 186 upstream checks repeated the [C116](../00116-recursive-reuse/README.md)
pilot. Every marker, address and comparison survived on 26 even
and 24 odd scenes. The smallest absolute message was 0.8274,
above 0.6. The known upper reader recovered all 1,843,200 answers
and their role-appropriate reversals. Always answering equal and
complementing a single request each scored 50% on original targets.

We restored the actual C117 weights on all four starts, first at
48 and again at each first loss. Every initial and damaged address
and ordered choice count matched on both boards. Each fitted
selector moved after release. A separate optimizer fixture checked
the two clocks and all 474 first-step increments. The measured
ratio was 0.1 to within 10⁻¹⁰ with upper states identical through
49. The [independent audit](/home/user/data/research/column/exp_00118/001_selector_rate/setup_verified.json)
confirmed all gates before admission.

In the main comparison all four Standard runs matched the C117
archives exactly before Small ran. That includes 241 parameter
and optimizer counter snapshots, 240 pre-update records, every
held route and all nine upper test summaries per run. Both arms
also agreed through the frozen phase. In the main fits the first
selector increments scaled by 0.1 and upper states still matched
at step 49.

## The interruptions disappeared

Read all held cues after every update. Each board has 24 held
scenes with 96 single tiles and 144 ordered requests. Each
placement occurs twice per symbol and marker. Held offsets have
odd sums and training offsets have even sums. A loss is a step
below 99% for either address or ordered choices on either board
after release. Count all errors, including those below the loss
threshold, across steps 49–240.

| Start | Rate | Steps lost | Address errors | Ordered errors | Lowest gap | Step of lowest gap |
|---|---:|---:|---:|---:|---:|---:|
| 11601 | 0.005 | 7 | 53 | 106 | −2.938 | 57 |
| | 0.0005 | 0 | 0 | 0 | 6.838 | 59 |
| 11602 | 0.005 | 12 | 226 | 473 | −6.029 | 60 |
| | 0.0005 | 0 | 0 | 0 | 7.325 | 57 |
| 11701 | 0.005 | 9 | 86 | 193 | −3.508 | 54 |
| | 0.0005 | 0 | 0 | 0 | 6.855 | 49 |
| 11702 | 0.005 | 8 | 26 | 52 | −3.206 | 64 |
| | 0.0005 | 0 | 0 | 0 | 7.735 | 50 |

The signed gap is the intended corner score minus its strongest
rival, minimized over all held tiles and post-release updates. It
is a diagnostic. The registered gate uses actual choices.
Standard lost routing at 55–57 and 63–66 on 11601, at 49, 52,
57–62 and 70–73 on 11602, at 53–56 and 64–68 on 11701, and at 49,
52, 56 and 62–66 on 11702. Neither schedule collapsed to one pair.

Small got **147,456/147,456** individual addresses and
**221,184/221,184** ordered requests right after release. Standard
made 391 address and 824 ordered errors. These counts revisit the
same tiles at 192 successive states. They measure continuity on
these scenes.

## What the upper reader could answer

Score full answers offline at 0, 24, 48, 49, 52, 72, 120, 192
and 240. Practice combined horizontal, vertical and diagonal
requests across different families. Hold out the 12 same-family
pairings. The held scenes give 73,728 withheld and 147,456
practiced answers per start.

Small got every answer right from 48 onward at all seven scored
checkpoints. Standard also did, except at the five checkpoints
below. An eligible case has both correct unordered pairs. Each
missing operand was checked by flipping a required but unread
marker. Its target comparison reversed and the selected message
stayed unchanged.

| Standard | Step | All withheld correct | Eligible withheld | All practiced correct | Eligible practiced |
|---|---:|---:|---:|---:|---:|
| 11602 | 49 | 73,216 | 72,704 / 72,704 | 146,432 | 145,408 / 145,408 |
| | 52 | 68,480 | 63,488 / 63,488 | 136,576 | 125,952 / 125,952 |
| | 72 | 66,944 | 60,416 / 60,416 | 133,504 | 119,808 / 119,808 |
| 11702 | 49 | 73,216 | 72,704 / 72,704 | 146,432 | 145,408 / 145,408 |
| | 52 | 71,168 | 68,608 / 68,608 | 142,336 | 137,216 / 137,216 |

At 240 all eight fits cleared every [final gate](../tasks/00107-recursive-reuse.md).
Each passed all 288 withheld and 576 practiced tables and every
1,536-example request × lower outcome group. All cases were
eligible. Swapped messages gave the correct reversed answer in
every case. Complementing either single request changed every
affected route. The upper class changed on all required cases
and stayed fixed on the rest, leaving 50% correct against the
original labels. Between checkpoints only routing was measured.

## Movement and cost

Distances below are Euclidean changes from the fitted selector.
Each final distance was also that run's maximum. Errors count
hard choices before each update out of 61,440 practice answers.

| Start | First move Standard / Small | Final move Standard / Small | Errors Standard / Small |
|---|---:|---:|---:|
| 11601 | 0.10237 / 0.01024 | 0.549 / 0.375 | 3,456 / 3,328 |
| 11602 | 0.10066 / 0.01007 | 0.468 / 0.372 | 3,488 / 3,072 |
| 11701 | 0.10414 / 0.01041 | 0.611 / 0.367 | 3,504 / 3,248 |
| 11702 | 0.10095 / 0.01009 | 0.713 / 0.383 | 4,160 / 4,160 |

Each start shared a cache of 122,880 patch and 46,080 comparison
evaluations between schedules. Each arm used 960 tile reads and
2,211,840 upper calls in practice. The two boards share 920 frozen
lower parameters and a 474-parameter selector. The upper cell has
467 parameters. Final Adam state was 1,920 scalars. The four fits
took 18.60 CPU seconds per schedule. Including lower reads,
evaluation and archiving, the comparison took 74.92 CPU seconds
and 149.90 wall seconds on one compute thread.

## Interpretation and reproduction

On this fixed mapping a smaller selector step sufficed to preserve
routing while the weights moved. C117’s frozen arms
already kept all addresses and made the same number of practice
mistakes as Small on each start.
A next test could change a subset of symbol meanings after the
upper reader is trained. Compare learning the new addresses against
frozen and standard-rate controls while measuring whether unaffected
addresses stay correct.

From this directory `make test verify view` checks the saved results
and builds the [interactive replay](../dev/selector_rate_view.py).
All 66 tests passed, including [four rate checks](../dev/test_selector_rate.py).
The [NumPy audit](../dev/check_selector_rate.py) reproduced the
images and schedules, 1,920 pre-update records, 370,176 individual
addresses, 555,264 ordered choices, all 15,925,248 held answers
and their exchanged-role decisions. It verified 64 missing
marker cases. It checks the saved states and first-step relationship
without reconstructing all optimizer gradients. A local Chromium
check covered 496 displayed states and widths from 320 to 1,280
pixels.

For a separately authorized repeat use a fresh absolute `OUT`
throughout. The [admission file](../tasks/00109-selector-rate.json)
pins the C113, C115 and C117 archives. Run `make setup`, admit
the checked `evidence.json` in the lab and run `make run verify view`.
See the [recorded setup](/home/user/data/research/column/exp_00118/001_selector_rate/run.json)
for versions and source checksums. The CPU model calculations
use float64. The closed exam stayed sealed.
