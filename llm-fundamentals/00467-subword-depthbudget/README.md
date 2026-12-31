# F467 · Where to spend a fixed search budget

[Plan](../tasks/00455-subword-depthbudget.md)
· [Gates](../tasks/00455-subword-depthbudget.json)
· [Search](../dev/depthbudget_index.py)
· [Scoring](../dev/depthbudget_probe.py)
· [Study](../dev/subword_depthbudget.py)
· [Tests](../dev/test_subword_depthbudget.py)
· [Independent CPU check](../dev/audit467.py)
· Source `c1c124da` · `exp/00467`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00467/001_depthbudget/verified.json)

**Keep the flat beam.** Spending more early lost 14
correct choices on F460 and five on F455. Spending more
late gained nine on F460 but lost 15 on F455. Both
failed the registered test. Every paired interval for
the change in prediction included zero.

The next opportunity is final ranking. On F460 the flat
beam missed 134 sources that an exhaustive search would
put in the top two. It also **reached 487 correct records
and dropped them during final ranking**. On F455 those
counts were 94 and 359.

Even keeps 64 branches per depth once the tree is wide
enough. Early keeps 80 for three depths and 48 for the
next three. Late reverses that order. All score the same
number of summaries, score 192 individual passages and
send two to the frozen reader. Static is the original
reference using a hierarchy built across the entire bank.

## Does prediction improve?

F460 uses story endings. F455 uses earlier passages
from different stories. **Both panels are reused open evidence**. A
positive change means more bits saved per next subword
than the flat beam. Coverage is the change in percentage
points of queries with the right record among the two
finalists. At 64 chunks, F460 has 1,920 paired histories
and F455 has 1,396. At 56 the counts are 1,692 and 1,211.

| Panel | Chunks | Beam | Change in savings | Change in coverage |
|---|---:|---|---:|---:|
| F460 | 64 | Early | −0.000937 [−0.002305, +0.000462] | −0.57 [−1.35, +0.21] |
| F460 | 64 | Late | +0.000477 [−0.000819, +0.001889] | +0.36 [−0.31, +1.04] |
| F460 | 56 | Early | −0.000115 [−0.001565, +0.001487] | −0.89 [−1.71, −0.12] |
| F460 | 56 | Late | +0.000986 [−0.000913, +0.002966] | +0.53 [−0.24, +1.36] |
| F455 | 64 | Early | −0.000063 [−0.001461, +0.001404] | −0.50 [−1.29, +0.29] |
| F455 | 64 | Late | −0.000461 [−0.002349, +0.001359] | −1.22 [−2.15, −0.29] |
| F455 | 56 | Early | −0.000760 [−0.003008, +0.001375] | +0.08 [−0.83, +0.99] |
| F455 | 56 | Late | −0.000811 [−0.002357, +0.000352] | +0.00 [−0.74, +0.74] |

**Early negative.** The primary comparison required
a positive estimate at 64 chunks on both panels and
a positive lower bound on F460. Both estimates were
negative. **Late negative.** It missed the positive
F460 lower bound and reversed direction on F455. The
56-chunk results are descriptive. Intervals do not
establish that either schedule is consistently harmful.

At full size both cleared the coverage margins of
−2 points for the mean and −5 for the lower bound on
both panels. Each question also has a paired trial in
a bank without the correct record. Missing savings and
their lower bounds cleared −.001 in every comparison
against Recent and Even.

| Panel and beam | Missing vs Recent | Missing vs Even |
|---|---:|---:|
| F460 Early | +0.001777 [+0.000791, +0.002820] | +0.000018 [−0.000259, +0.000293] |
| F460 Late | +0.001754 [+0.000791, +0.002779] | −0.000005 [−0.000364, +0.000324] |
| F455 Early | +0.002281 [+0.000814, +0.003943] | −0.000016 [−0.000733, +0.000711] |
| F455 Late | +0.002432 [+0.001058, +0.003927] | +0.000135 [−0.000315, +0.000552] |

Intervals use 5,000 paired whole-story resamples. Keep
both support conditions and every method together.
Report the 2.5th and 97.5th percentiles with seeds 4670
plus chunk count for F460 and 4770 plus count for F455.
Analyze each panel and each stop separately.

## Where did the correct branch go?

At full size in F460, Early kept 74 more correct paths
than Even through depth nine. Its sudden cut from 80
survivors to 48 lost 207 at depth ten, 110 more than
Even. Late lost 90 extra paths by depth nine and only
23 at depth ten. Extra slots later cannot recover a
path already discarded. These counts give the first
depth where each true branch was dropped. Reached means
its record was scored individually.

| Panel | Chunks | Beam | 7 | 8 | 9 | 10 | 11 | 12 | 13 | Reached |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F460 | 64 | Even | 158 | 132 | 120 | 97 | 81 | 98 | 55 | 1179 |
| F460 | 64 | Early | 97 | 130 | 109 | 207 | 108 | 88 | 30 | 1151 |
| F460 | 64 | Late | 215 | 160 | 125 | 23 | 70 | 87 | 67 | 1173 |
| F460 | 56 | Even | 102 | 146 | 106 | 97 | 86 | 79 | 47 | 1029 |
| F460 | 56 | Early | 54 | 130 | 115 | 192 | 95 | 80 | 21 | 1005 |
| F460 | 56 | Late | 174 | 142 | 126 | 20 | 63 | 80 | 61 | 1026 |
| F455 | 64 | Even | 107 | 94 | 73 | 69 | 63 | 66 | 33 | 891 |
| F455 | 64 | Early | 65 | 89 | 78 | 138 | 73 | 61 | 14 | 878 |
| F455 | 64 | Late | 162 | 100 | 90 | 15 | 42 | 65 | 45 | 877 |
| F455 | 56 | Even | 76 | 94 | 75 | 69 | 63 | 41 | 30 | 763 |
| F455 | 56 | Early | 34 | 95 | 76 | 147 | 57 | 36 | 16 | 750 |
| F455 | 56 | Late | 132 | 104 | 74 | 21 | 43 | 40 | 38 | 759 |

### What would a full scan have changed?

Only for diagnosis, rank each true source against
every arrived record with the same final key score and
tie rule. Exact counts how often it belongs in the top
two. Missed counts how often such a record fell out of
the beam. Promoted counts true records outside the exact
top two that became finalists when a stronger distractor
fell out. Finalists equal Exact minus Missed plus Promoted.

| Panel | Chunks | Beam | Exact | Missed | Promoted | Finalists |
|---|---:|---|---:|---:|---:|---:|
| F460 | 64 | Even | 784 | 134 | 42 | 692 |
| F460 | 64 | Early | 784 | 151 | 48 | 681 |
| F460 | 64 | Late | 784 | 131 | 46 | 699 |
| F460 | 56 | Even | 699 | 130 | 43 | 612 |
| F460 | 56 | Early | 699 | 146 | 44 | 597 |
| F460 | 56 | Late | 699 | 127 | 49 | 621 |
| F455 | 64 | Even | 597 | 94 | 29 | 532 |
| F455 | 64 | Early | 597 | 104 | 32 | 525 |
| F455 | 64 | Late | 597 | 110 | 28 | 515 |
| F455 | 56 | Even | 527 | 95 | 23 | 455 |
| F455 | 56 | Early | 527 | 96 | 25 | 456 |
| F455 | 56 | Late | 527 | 96 | 24 | 455 |

Late's seven extra F460 finalists came from missing
three fewer exact matches and promoting four additional
records. It missed 16 more exact matches on F455 and
promoted one fewer.

In a descriptive check prompted by these counts, filter
the saved full-bank pairs to true sources that Even
reached but dropped in the final ranking. Then restrict
to exact ranks 3–16. This leaves 274 of 487 on F460 and
199 of 359 on F455. These sources must also be within
the beam's best 16 records when present. Supplying those
records directly would save .126657 and .092824 bits
over Recent on these subsets. The actual reader saved
.000952 and .002648. The supplied-record diagnostic
uses the correct address, which is unknown in deployment.

## Retrieval and prediction by method

Reached, finalist and chosen count the true record
among 192 individual comparisons, then two finalists,
then the priced winner. The + / − columns count gained
and displaced hits against Even on the same questions.
Present and missing give savings over Recent in bits
per predicted subword.

| Panel | Chunks | Beam | Reached / finalist / chosen | Finalists + / − | Chosen + / − | Present | Missing |
|---|---:|---|---:|---:|---:|---:|---:|
| F460 | 64 | Even | 1179 / 692 / 653 | +0 / −0 | +0 / −0 | 0.031808 | 0.001759 |
| F460 | 64 | Early | 1151 / 681 / 639 | +21 / −32 | +19 / −33 | 0.030871 | 0.001777 |
| F460 | 64 | Late | 1173 / 699 / 662 | +25 / −18 | +27 / −18 | 0.032285 | 0.001754 |
| F460 | 64 | Static | 1250 / 732 / 689 | +120 / −80 | +118 / −82 | 0.034138 | 0.002341 |
| F460 | 56 | Even | 1029 / 612 / 573 | +0 / −0 | +0 / −0 | 0.033046 | 0.001733 |
| F460 | 56 | Early | 1005 / 597 / 561 | +16 / −31 | +17 / −29 | 0.032931 | 0.001767 |
| F460 | 56 | Late | 1026 / 621 / 587 | +29 / −20 | +31 / −17 | 0.034032 | 0.001661 |
| F455 | 64 | Even | 891 / 532 / 500 | +0 / −0 | +0 / −0 | 0.026142 | 0.002297 |
| F455 | 64 | Early | 878 / 525 / 495 | +12 / −19 | +12 / −17 | 0.026079 | 0.002281 |
| F455 | 64 | Late | 877 / 515 / 485 | +15 / −32 | +15 / −30 | 0.025682 | 0.002432 |
| F455 | 64 | Static | 922 / 548 / 513 | +83 / −67 | +82 / −69 | 0.028380 | 0.002419 |
| F455 | 56 | Even | 763 / 455 / 428 | +0 / −0 | +0 / −0 | 0.028197 | 0.002306 |
| F455 | 56 | Early | 750 / 456 / 429 | +17 / −16 | +17 / −16 | 0.027437 | 0.002269 |
| F455 | 56 | Late | 759 / 455 / 429 | +11 / −11 | +11 / −10 | 0.027386 | 0.002007 |

### Newest four chunks

Neither schedule consistently improved savings on
fresh records. At full size Late recovered two extra
wins here on F455 but lost one here on F460, the
opposite direction from the complete panels.

| Panel | Chunks | Beam | Stories | Reached / finalist / chosen | Chosen + / − | Present |
|---|---:|---|---:|---:|---:|---:|
| F460 | 64 | Even | 112 | 79 / 43 / 39 | +0 / −0 | 0.029851 |
| F460 | 64 | Early | 112 | 74 / 42 / 38 | +1 / −2 | 0.025492 |
| F460 | 64 | Late | 112 | 73 / 42 / 38 | +1 / −2 | 0.029482 |
| F460 | 64 | Static | 112 | 76 / 46 / 42 | +7 / −4 | 0.033936 |
| F460 | 56 | Even | 105 | 59 / 30 / 29 | +0 / −0 | 0.034242 |
| F460 | 56 | Early | 105 | 57 / 29 / 28 | +0 / −1 | 0.032680 |
| F460 | 56 | Late | 105 | 61 / 31 / 30 | +3 / −2 | 0.031780 |
| F455 | 64 | Even | 87 | 60 / 39 / 35 | +0 / −0 | 0.028724 |
| F455 | 64 | Early | 87 | 57 / 38 / 33 | +0 / −2 | 0.028121 |
| F455 | 64 | Late | 87 | 60 / 40 / 37 | +3 / −1 | 0.030144 |
| F455 | 64 | Static | 87 | 67 / 42 / 38 | +8 / −5 | 0.024608 |
| F455 | 56 | Even | 82 | 42 / 26 / 23 | +0 / −0 | 0.024176 |
| F455 | 56 | Early | 82 | 38 / 25 / 22 | +1 / −2 | 0.017930 |
| F455 | 56 | Late | 82 | 41 / 24 / 21 | +0 / −2 | 0.023158 |

## Full-bank comparison against Static

Static rebuilds a single tree with the entire bank.
It saved .034138 [.030036, .038524] on F460 and .028380
[.024108, .032714] on F455. Both clear the .010 point
and positive lower prerequisites. Compare each schedule
against this unchanged reference at the same query cost.

| Panel and beam | Retained | Savings less 90% Static | Coverage change, points | Missing vs Static | Decision |
|---|---:|---:|---:|---:|---|
| F460 Even | 93.17% | +0.001083 [−0.001352, +0.003389] | −2.08 [−3.54, −0.62] | −0.000582 [−0.001321, +0.000159] | negative |
| F460 Early | 90.43% | +0.000147 [−0.002442, +0.002664] | −2.66 [−4.22, −1.15] | −0.000564 [−0.001316, +0.000165] | negative |
| F460 Late | 94.57% | +0.001560 [−0.000838, +0.003873] | −1.72 [−3.18, −0.26] | −0.000586 [−0.001299, +0.000139] | negative |
| F455 Even | 92.12% | +0.000600 [−0.002120, +0.003219] | −1.15 [−2.79, +0.57] | −0.000122 [−0.000985, +0.000798] | negative |
| F455 Early | 91.89% | +0.000537 [−0.002405, +0.003429] | −1.65 [−3.44, +0.07] | −0.000138 [−0.001059, +0.000818] | negative |
| F455 Late | 90.49% | +0.000140 [−0.002792, +0.003004] | −2.36 [−4.23, −0.64] | +0.000013 [−0.000805, +0.000893] | negative |

All six missed the 95% retention point and zero lower
bound against 90% of Static. Even the closest case,
F460 Late, reached 94.57%. Apply the same coverage
and missing limits as above. In F455 Even the relative
missing lower bound was −.000985, just above −.001.
F455 originally reported −.001005 with a different
resampling seed. The underlying forecasts are identical.
Both miss the main target.

## Why change search depth?

[F376](../00376-subword-width/README.md) found that
making the beam wider improved prediction while raising
cost. In [F460](../00460-subword-pageclose/README.md)
the capped index lost 741 of 1,920 true records before
even scoring them individually. Of the 1,179 it reached,
only 692 were among the two records priced by the reader.
We can isolate the effect of early decisions by moving
slots between levels at the same total cost.

Both panels are **reused open questions**. F460 contains
previously tested story endings. [F455](../00455-subword-runfair/README.md)
contains different stories with earlier windows that have
also been examined. Their canonical document hashes are
disjoint. A consistent direction across them is useful
evidence for a new test. It does not establish performance
on unseen questions. No training or closed exam access.

Each bank holds up to 24,576 earlier passages in 64
chunks of 384. Search the saved index after 56 or 64
chunks. F455's Catch layout equals F460's Cap build rule
at both stops. Retain the same source offsets, text and
128-dimensional F370 keys. The total number of scores
stays fixed at each stop. Only survivor counts change.

| Method | Depth 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Even | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| Early | 80 | 80 | 80 | 48 | 48 | 48 | 64 |
| Late | 48 | 48 | 48 | 80 | 80 | 80 | 64 |

Keep every valid branch from the root through depth
six. At each subsequent depth score both children of
each surviving parent by the dot product of the unit
query and the normalized summary. Use stable ordering.
The winners at depth 13 each contain three records.
Score those 192 records by the same query against the
sum of their two unit keys. Break ties by append order.

After the stored 128 subwords comes a gap of 96. The
query is the next 96 observed subwords. Use the frozen
F258 reader and prior rule to price the two finalists
on those observations. Keep all routes and selections
fixed before revealing the answers. Forecast the next
32 subwords with the deployed mixture. Give the selected
passage a starting weight of 75% if accepted or 6.25%
otherwise and update the mixture after each actual token.
Give the rest to Recent, which uses the query alone.

## Work and verification

Each schedule keeps 384 intermediate survivors in total.
Those survivors require 768 child scores. At 56 chunks
the opening costs 224 scores including a missing child.
At 64 it costs 254. With 192 individual scores, the totals
are 1,184 and 1,214 respectively. The bounded growth and
fixed-width query cost remain within F460's O(N log N)
total for N appends and N lookups.

Include all queries to both banks, even those whose
correct record has yet to arrive. Count 256 extra rows
on F460 and 280 on F455 for full batches. Price 1,302
logical reader positions per query. Each schedule pays
the following at each stop.

| Panel | Queries | Dots at 56 | Dots at 64 | Reader positions per stop |
|---|---:|---:|---:|---:|
| F460 | 4,096 | 4,849,664 | 4,972,544 | 5,332,992 |
| F455 | 3,072 | 3,637,248 | 3,729,408 | 3,999,744 |

Sort workloads can differ. Early and Late both sort
three sets of 160 and three of 96 after depth seven.
Even sorts six of 128. Across the full search, the sum
of m log₂ m over all sort widths m rises about 0.42%
from Even to either variable width on the complete bank.
This is an estimate of work, separate from actual timing.

Time one search batch of 256 on one AMD EPYC 7702P
thread. Each bank supplied three rotations of method
order after warmup. The six measurements per row include
routing and ranking. Exclude key extraction, pricing,
decoding, diagnostics and archival. These timings are
descriptive on a shared machine.

| Panel | Chunks | Beam | Min ms | Median ms | Max ms |
|---|---:|---|---:|---:|---:|
| F460 | 64 | Even | 88.3 | 89.6 | 90.0 |
| F460 | 64 | Early | 88.3 | 89.5 | 90.4 |
| F460 | 64 | Late | 89.3 | 89.9 | 90.3 |
| F460 | 56 | Even | 87.2 | 87.3 | 88.2 |
| F460 | 56 | Early | 86.1 | 87.8 | 90.4 |
| F460 | 56 | Late | 87.8 | 88.8 | 89.1 |
| F455 | 64 | Even | 91.1 | 92.7 | 93.2 |
| F455 | 64 | Early | 91.4 | 92.3 | 94.4 |
| F455 | 64 | Late | 91.8 | 92.5 | 94.1 |
| F455 | 56 | Even | 86.7 | 88.4 | 89.4 |
| F455 | 56 | Early | 87.5 | 88.8 | 92.0 |
| F455 | 56 | Late | 88.7 | 90.2 | 91.9 |

The offline rank check adds one linear scan per present
source. All three schedules share this diagnostic. Only
after the deployed selections were fixed did we use
the true addresses. We counted a separate reference
score and direct recalculations for contenders within
1e−10 of that score to preserve ties. Including those
checks costs 36,388,152 and 47,189,760 dots on F460
and 26,043,766 and 34,310,888 on F455 at 56 and 64
respectively. The experiment also repeats the checks
for replay and independent verification. The deployed
tree never runs a full scan.

## Checks and reproduction

At preflight we restored all eight combinations of
panel, bank and endpoint for Even. Every search trace,
visit, finalist, price and per-subword forecast matched
its prior archive, including the missing bank. On a
separate F460 pilot of 96 stories, supplying the true
record cost 2.417220 bits per subword against Recent's
2.529621 and 2.654560 with the wrong record. Damaging
later answers left the first prediction unchanged.

Six tests covered partial trees, stable ties, random keys,
exhaustive rank checks and changed padding. Simulated
predictions passed through pairing, all four sets of
scores and the independent interval and verdict checks.
Corrupting a reported count triggered failure.

Fresh replay reverses the query order and changes which
real histories supply padding. It must reproduce the raw
outputs and scores. A separate CPU audit reconstructs
branch selections, losses by depth, ranks, observed prices,
mixtures, intervals and decisions. Timing summaries use
the original measurement log. No GPU timing claim.

Use [the Makefile](Makefile), a fresh `OUT`, an RTX 4090
and the F460 and F455 archives under `DATA`, including
their source dependencies. Run `make test preflight`,
inspect the gates and run `make run verify`.

## Next test

Keep Even. Compare ways of selecting the two finalists
from the same best 16 addresses. Keep the first by its
folded score. For the second, combine the existing rank
with literal evidence from rare subwords in the visible
query and stored passage. Include a pure literal second
choice and a control assigning the same literal scores
to different candidates. Charge the extra comparisons
and retain the two reader checks and missing-bank test.

This proposal borrows the shortlist idea from
[F410](../00410-subword-rerank/README.md) and literal
matches from [F386](../00386-subword-confirm/README.md).
F410 used an exact quote and smaller learned messages.
Here the model must recover context across a gap. F386
compared separate indexes. Neither result establishes
that this combination would improve prediction.
