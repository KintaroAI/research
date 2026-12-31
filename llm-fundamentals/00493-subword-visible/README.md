# F493 · Explaining the visible words helped after an interruption

**Joint tests negative.** [Plan](../tasks/00481-subword-visible.md)
· [Checks](../tasks/00481-subword-visible.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00493/001_visible/verified.json)
· [Records](../dev/visible_sources.py) · [Reader](../dev/visible_prices.py)
· [Gate](../dev/visible_policy.py) · [Runner](../dev/subword_visible.py)
· [Tests](../dev/test_subword_visible.py) · [CPU audit](../dev/audit493.py)
· Source `be97264d` · `exp/00493`

After 96 omitted subwords, checking whether a declined passage
helped explain the visible text more than doubled Selective's
savings on both open panels. Of 588 new permissions, **546
went to the right passage**. The model still recovered only
35–38% of Soft's gain. The goal was 90%.

At 524,288 records this signal chose only **18 correct passages
out of 90** additional permissions. Granting the same number to
the largest original leads chose 24. With the source absent,
the new gate affected far more cases than on the calibration
bank. It raised the number of harmed forecasts from 7 to 75
of 1,536. The count losing more than a tenth of a bit stayed
at seven.

## What can change

The search, eight candidates, winning passage, F258 weights
and 32 future prices are exactly those of
[F490](../00490-subword-lateaccess/README.md). Freeze the
high permission from [F483](../00483-subword-silence/README.md).
A lead over the next candidate strictly above 37.2937 bits
earns a .75 start. Recent gets the remainder. Update both
probabilities only after issuing the current prediction.

**Visible** changes the remaining cases. Each passage had 64
stored subwords and 32 later ones visible. Predict visible
IDs 9–32 with their earlier visible words, then repeat with
the selected passage prepended. The number of bits saved
by the second view is the gate's evidence. It earns a .0625
starting weight or zero, fixed before the 32 future outcomes.
Neither future prices nor source identity enter this decision.

Within each origin bank and availability condition, **Order**
gives the same number of small starts to the largest leads
among the refusals. **Rotate** shifts the small starts by half
the refusals. Both are batched controls with the same work
charged as Visible. **Selective** never gives a small start.
**Recalibrated** always does on a refusal. **Soft** uses a
lower high cutoff at 24.3860 bits and otherwise gives .0625.
Both displayed cutoffs are rounded. Use archived full precision.

Calibrate on [F476](../00476-subword-tagtest/README.md)'s
3,072 missing-source examples. Of 3,041 initial refusals,
grant a small weight to the 46 with savings strictly above
15.373665 bits, the rounded 47th-highest saving. That allows
1.50% of all missing examples. Freeze this cutoff. All
comparisons below use separate observations.

## Where the signal helped

A and B are [F486](../00486-subword-delayread/README.md)'s two
panels of 3,072 stories. The observations start 96 IDs after
the stored text. Each bank contains 1,024 decoded records.
The [F488](../00488-subword-pairread/README.md) Pair rows
use the same 1,536 questions at increasing bank sizes with
an adjacent observation and literal records. Read each row
separately. Gains are bits saved per future ID with the source
available, relative to Recent.

| Panel | Selective | Rotate | Order | Visible | Recalibrated | Soft | Visible / Soft |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | .009008 | .014439 | .017589 | .020888 | .055177 | .059064 | 35.36% |
| B | .009044 | .012534 | .019145 | .021822 | .053038 | .057398 | 38.02% |
| Pair 65,536 | .054606 | .054673 | .059026 | .058843 | .062815 | .063765 | 92.28% |
| Pair 524,288 | .026914 | .027564 | .031484 | .030274 | .035307 | .035405 | 85.51% |

The separate utility test required improvement over all three
controls. The lower endpoint against Order missed zero by
.000073 on B. Both Pair estimates were below Order with
intervals spanning zero. This supports an advantage over
rotation and permanent silence in every row. It leaves the
comparison with the original lead uncertain outside A.

| Visible minus | Selective | Rotate | Order |
|---|---:|---:|---:|
| A | +.011879 [.009568, .014267] | +.006449 [.003751, .009176] | +.003299 [.000934, .005732] |
| B | +.012779 [.010180, .015554] | +.009288 [.006426, .012232] | +.002677 [−.000073, .005579] |
| Pair 65,536 | +.004237 [.002122, .006752] | +.004170 [.002047, .006646] | −.000183 [−.002302, .002192] |
| Pair 524,288 | +.003360 [.001622, .005488] | +.002710 [.000735, .004920] | −.001211 [−.002789, .000112] |

All three assignment methods had the same number of small
permissions in each bank. Gains attributed to correct and
wrong Visible additions use all questions in the denominator.

| Panel | New permissions | Correct Visible | Correct Order | Correct Rotate | Added on true | Added on wrong |
|---|---:|---:|---:|---:|---:|---:|
| A | 308 | 288 | 223 | 113 | .011875 | .000004 |
| B | 280 | 258 | 208 | 86 | .012592 | .000187 |
| Pair 65,536 | 61 | 27 | 33 | 2 | .004175 | .000063 |
| Pair 524,288 | 90 | 18 | 24 | 2 | .003018 | .000342 |

The gap panels show why high precision can coexist with
poor recovery. Selective declined 1,028 true winners in A
and 1,002 in B. Visible recovered only 288 and 258. At
524,288 it recovered 18 of 32, with many extra false
permissions. A wrong record can still predict a useful word.

## Missing sources and the transfer test

Hurt counts any cost above Recent by more than 1e−10 bits
across all 32 future subwords. The next two columns use
.1 and one bit per sequence. Gross counts only excess cost
and divides by all scored subwords. Net credits helpful guesses.

| Visible | High | Small | Hurt | >.1 | >1 | Gross | Net gain | Hurt % with interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 30 | 35 | 54 | 27 | 25 | .000507 | −.000371 | 1.76 [1.30, 2.21] |
| B | 28 | 41 | 50 | 21 | 19 | .000391 | +.000129 | 1.63 [1.20, 2.08] |
| Pair 65,536 | 16 | 65 | 59 | 11 | 10 | .000427 | +.000510 | 3.84 [2.86, 4.82] |
| Pair 524,288 | 10 | 97 | 75 | 7 | 6 | .000350 | +.000781 | 4.88 [3.84, 5.99] |

The missing small-grant rate was 1.14% and 1.33% in A
and B. It rose to 4.23% and 6.32% on Pair. The calibration
budget transferred poorly to the larger archive. The latter
two comparisons use the same queries and nested distractors.

High permissions stayed under 3%. Mean absent savings stayed
above −.002 and within .001 of Selective on the lower
endpoints. The worst sequence cost remained within two bits.
A new .0625 grant can cost at most −log₂(.9375), or .09311
bits. Consequently the number hurt by over .1 or one bit
was identical to Selective. That guarantee is for a sequence
mixture with the same observed outcomes in both components.

The full transfer decision failed on all rows. A and B retained
too little. At 524,288, the difference from 90% of Soft was
−.001591 [−.003779, .000363] and the missing harm rate was
too high. At 65,536 the retention margin was positive at
+.001455 [−.000871, .003547], but harm exceeded 3% on its
point estimate.

## Cost

Charge 760 ranking positions, 63 for Recent and 127 for a
passage forecast with nonzero weight. Every initial refusal
adds 31 positions without the passage and 95 with it for
the new comparison. Order and Rotate were charged that
same work. Order could omit the comparison if the number
of grants were known. The calibration step costs 2,717,886
positions including ranking.

| Panel | Visible present | Visible missing | Present over Selective | Missing over Selective |
|---|---:|---:|---:|---:|
| A | 2,954,617 | 2,919,803 | 15.86% | 15.31% |
| B | 2,951,050 | 2,920,563 | 15.78% | 15.35% |
| Pair 65,536 | 1,465,776 | 1,465,935 | 11.85% | 15.78% |
| Pair 524,288 | 1,469,300 | 1,469,993 | 13.87% | 16.17% |

This accounting makes Visible slightly more expensive than
always allowing a low weight. Reusing the ranking computation
would require checking numerical consistency. Logical costs
describe standalone policies. Offline we scored both views
on all cases including the already authorized ones, shared
the unprefixed score across conditions, and repeated the
calculation for verification.

Each offline evidence pass used 2,423,808 new CPU positions,
including calibration, and each implementation check used
177,984. One full evidence pass and the checks ran again for
verification. The study scored saved continuation prices.

## Checks and scope

Run `make test preflight` in a fresh OUT with frozen archives
and inspect setup before `make run verify`. The [local files](/home/user/data/research/llm-fundamentals/exp_00493/001_visible/)
include visible prices, grants, predictions, costs, intervals
and control results. F258 ran on CPU with six threads and
float32 weights and logits. The original reduced-precision
ranking and future losses stayed frozen.

An implementation check found up to .0000303 bits of deviation
between two float32 probability reductions. Both numerical
controls now reduce the same float32 logits in float64 and
agree to 1e−12 bits. Changing later visible IDs left all earlier
forecasts unchanged. In each of 28 groups we used the first 32
queries to compare CPU and original GPU prices. The worst
group's mean absolute deviation was .02148 bits per ID,
below .10. The largest median absolute total discrepancy over
24 IDs was .16176 bits, below one. Supplying the true immediate
source beat rotated records by 1.51–1.73 bits per visible ID
in all four calibration banks. These controls verify pricing
and alignment. They give no guarantee of delayed retrieval.

We pinned the checkpoint, records and scores, recovered all
reference permissions and losses, and checked calibration,
ties, empty grants, matching and harm bounds on synthetic data.
A fresh reversed CPU replay matched every array. A separate
audit repeated the cutoff, permissions, costs, cumulative
probabilities and paired decisions. Both development suites
passed. No model training or closed data.

Intervals use 5,000 paired story resamples within origin bank,
seed 4931, with endpoints at 2.5% and 97.5%. All data are open
and reused. Calibration observations were disjoint from all
transfer observations. The original high threshold used
the same missing-source questions as Pair, under a different
readout. These results concern the fixed teacher-forced
histories, without evidence for free generation or other domains.

The same words helped select the winner and decide whether
to use it. A passage chosen among more distractors may look
convincing by chance. A further test could reserve the last
eight visible IDs from both retrieval and winner selection
and use them only for the permission check. That would also
reduce the selection evidence, so compare coverage and
continuation prices together at matched bank sizes.
