# F467 · Where to spend a fixed search budget

[F460](../00460-subword-pageclose/README.md) kept the
forecast of eager retrieval at full size with bounded
rebuilding. Its Cap index lost 741 of 1,920 true records
before scoring individual keys and 487 more at the final
ranking. Is it better to spend comparisons keeping broad
alternatives early or on finer choices nearer the leaves?

## Two reused open comparisons

Use [F460](../00460-subword-pageclose/README.md) Cap on the
ending questions first. Repeat on [F455](../00455-subword-runfair/README.md)
Catch, which exactly reproduces Cap at these stops. The
canonical documents in these panels are disjoint. Both
are previously examined open studies. A positive repeat
would be directional support on other known questions.
Neither is new held-out evidence. No closed exam, training
or calibration.

Reuse both verified banks per panel at 56 and 64 chunks of
384 records each. Each stored record holds the earlier 128
subwords. After an unobserved gap of 96, use 96 observations
to find a record and predict the next 32. Keep the original
F370 summed keys and tree placements, the two final choices,
the F258 pricing rule and the deployed soft mixture with
Recent. Each history has a paired bank without its record.
Restore the same eligible histories at each stop and keep
the fully built Static lookup as a separate reference at 64.

## One search change

Start with the root at depth zero. Keep every valid summary
through depth six. At depths seven through twelve retain the
numbers of branches below. At depth thirteen keep 64 triples.
Score their 192 individual records by their original scores.
The two finalists pass to the reader. No observation, time
label or future token can change the budgets.

| Schedule | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Even | 64 | 64 | 64 | 64 | 64 | 64 |
| Early | 80 | 80 | 80 | 48 | 48 | 48 |
| Late | 48 | 48 | 48 | 80 | 80 | 80 |

At 56 chunks depth seven has 112 children, at 64 it has
128. Even the smallest later expansion from 48 parents
offers 96 children. All schedules retain 384 intermediate
survivors. Total dot products per query must be 1,184
at 56 and 1,214 at 64. Early and Late have the same
multiset of sort widths. Even can differ in sort work.
Record those widths and compare CPU search times on three
rotated method orders per bank after warmup. The online
tree, append costs and reader cost of 1,302 logical
positions per query remain as in F460. No GPU timing claim.

Ask all questions in both banks, paying for every padded
row. Retain paired outcomes only when the correct record
has arrived. Reverse the order for replay and check that
padding copies do not change any estimate. Keep all
placement, search and price choices independent of source
labels and answers. Lock them before measuring forecasts.

## Decisions and diagnostics

Compare Early against Even as the primary test. Late
against Even is a separate secondary test. Measure the
change in deployed savings over Recent in bits per next
subword at 64 chunks. Require positive mean change on
both panels and a positive lower bound on F460. Keep
finalist coverage within two percentage points of Even
and five at the lower bound in both panels. Missing-source
savings over Recent and over Even must each exceed −.001
including their lower bounds in each panel. Exact search
and reader costs are prerequisites for interpretation.

For each schedule separately also report retention at
64 against the unchanged Static at the same search cost
using the previous thresholds. Require Static's mean
savings of .010 with a positive lower bound. Then demand
95% retention of the mean and 90% at the paired lower
bound, plus the same coverage and missing-source limits
against Static and Recent. These are retrieval tests.
The unchanged Cap build work in F460 applies to both
endpoint layouts. No new maintenance comparison.

Use whole-story paired percentile intervals from 5,000
draws, keeping the two support conditions and all methods
together. Use seed 4670 plus the completed chunk count
on F460 and 4770 plus that count on F455. Use the 2.5th
and 97.5th percentiles. A failed point is negative.
An interval miss alone is inconclusive. A success applies
only to its registered comparison. Keep the two panels
separate. The 56-chunk check is descriptive.

Record where each true path first disappears, finalist
and pricing outcomes, gains and displacements against Even,
and the newest four chunks. After locking deployed choices,
compute the exact rank of each present source among all
arrived records by the same folded key score and address
tie break. Count the additional linear scans separately.
Report exact top-two sources lost to routing, alongside
other sources promoted because stronger distractors were
pruned. No exhaustive lookup is used in deployment.

## Qualification and verification

Pin both earlier archives, model weights, rules, layout
and support. Restore every Even visit, finalist, price,
forecast and pairing at the original two stops before the
new comparison. Require 1,692 and 1,920 eligible pairs on
F460 and 1,211 and 1,396 on F455. Confirm at least 60
latest stories per stop, both banks and original missing
controls. Check the supplied-record advantage over Recent
and rotated controls on the F460 pilot and show that
damage to later answers cannot affect the first prediction.

Use constructed layouts to check partial boundaries,
stable ties, masks, exact rankings and first lost depth.
Exercise synthetic bank predictions through pairing,
intervals, verdicts and independent aggregation checks
before admission. Stop on qualification, matched work,
replay or audit failure. Have a second CPU implementation
check the candidate traces, diagnostic ranks, prices,
mixture savings, paired histories, intervals and decisions.
