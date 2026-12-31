# F490 · A second chance helped, but most of the lost benefit stayed lost

**Transfer failed. Evidence for using the second chance was mixed.**
[Plan](../tasks/00478-subword-lateaccess.md) · [Checks](../tasks/00478-subword-lateaccess.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00490/001_lateaccess/verified.json)
· [Inputs](../dev/lateaccess_data.py) · [Rules](../dev/lateaccess_rule.py)
· [Runner](../dev/subword_lateaccess.py) · [Tests](../dev/test_subword_lateaccess.py)
· [Audit](../dev/audit490.py) · Source `99ab0595` · `exp/00490`

At 524,288 records, letting a declined passage earn a second
chance after eight predictions raised the fraction of Soft's
benefit from **76.02% to 79.21%**. The target was 90%.
Selective admitted 10 of 1,536 missing-source passages. The new
rule admitted 62, or 4.04%, exceeding the 3% limit.

**The small starting weight helped much more.** Using the same
strict cutoff and giving the remaining passages a 6.25% stake
from the outset kept 99.72% of Soft's gain here. This harmed
1,192 missing-source questions. Only seven cost more than a
tenth of a bit over a 32-subword continuation. How often the
model loses and how much it loses lead to different decisions.

## What changed after eight predictions

Start from [F483](../00483-subword-silence/README.md). Rank
eight 64-ID records by their ability to predict a visible
32-ID observation. Use the winner's lead in bits over second
place. Recent alone predicts from the observation. Once a
mixture starts, adjust its weights with the actual subword
after each prediction. Score the next 32 subwords.

| Rule | Required lead | Starting passage weight if approved | Otherwise |
|---|---:|---:|---|
| Soft | >24.3860 | .75 | .0625 |
| Silent | >24.3860 | .75 | 0 |
| Recalibrated | >37.2937 | .75 | .0625 |
| Selective | >37.2937 | .75 | 0 |
| Late | >37.2937 | .75 | 0 for eight, then .75 if earned |
| Rotate | >37.2937 | .75 | Same late approvals rotated among refusals |
| LateSoft | >37.2937 | .75 | 0 for eight, then .0625 |

For Late, keep all eight Recent predictions on initial refusals.
Compute the passage forecasts in parallel. After seeing those
eight outcomes, open at .75 **only** if the passage saved more
than log₂(15) bits, enough to overcome the odds against a .0625
prior. Use that new weight starting at prediction nine. Leave
earlier prices untouched. Rotate shifts late grants by half the
declines inside each bank, with identical total work and grants.
It is a batched control. Each mixture includes Recent with at
least .25 starting weight, limiting total excess to two bits.

## Primary comparisons

[F476](../00476-subword-tagtest/README.md) uses Rare8 and
decoded records on 3,072 questions. [F488](../00488-subword-pairread/README.md)'s
Pair uses exact text on 1,536 questions at three bank sizes.
Each question has a missing-source twin. Gains here and below
are bits saved per future subword against Recent.

| Present | Soft | Silent | Recalibrated | LateSoft | Selective | Rotate | Late | Late / Soft |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F476 | .170651 | .167560 | .166895 | .160965 | .152547 | .153017 | .156291 | 91.59% |
| Pair 65,536 | .063765 | .059987 | .062815 | .059969 | .054606 | .054178 | .057076 | 89.51% |
| Pair 524,288 | .035405 | .031577 | .035307 | .032455 | .026914 | .025976 | .028045 | 79.21% |
| Pair 1,024 reference | .100314 | .099176 | .100035 | .097902 | .095500 | .095076 | .096702 | 96.40% |

Both primary Pair rows passed the separate test of beating
Selective and Rotate while keeping missing-source savings
within .001 of Selective. F476's missing lower endpoint fell
slightly below that guard, so this test was inconclusive
jointly. No primary comparison met the full transfer criteria.

| Late minus | F476 | Pair 65,536 | Pair 524,288 |
|---|---:|---:|---:|
| 90% of Soft | +.002705 [.000121, .005177] | −.000313 [−.002591, .001919] | −.003820 [−.006427, −.001446] |
| Selective | +.003744 [.002417, .005219] | +.002470 [.000758, .004613] | +.001131 [.000101, .002331] |
| Rotate | +.003275 [.001897, .004700] | +.002898 [.001062, .005133] | +.002068 [.000858, .003380] |
| Selective if missing | −.000742 [−.001041, −.000459] | +.000129 [−.000406, .000695] | +.000288 [−.000517, .001189] |

Of 54 new grants at 524,288, only 12 were correct. These
contributed .001528 and the 42 wrong grants cost .000397
across all questions. Here are the contributions to Late
per subword over all 32 outcomes. The first eight always
match Selective. Counts in parentheses are wrong grants.

| Present | Early | Late | First eight | Last 24 | Added on true | Added on wrong |
|---|---:|---:|---:|---:|---:|---:|
| F476 | 1,777 (9) | 85 (21) | .049566 | .106725 | .003873 | −.000129 |
| Pair 65,536 | 365 (4) | 36 (20) | .017650 | .039426 | .003041 | −.000572 |
| Pair 524,288 | 206 (16) | 54 (42) | .008645 | .019400 | .001528 | −.000397 |

LateSoft captures one cost of waiting. At 524,288 it gave up
.002852 [.001368, .004535] relative to Recalibrated. Most
of that difference came from the first eight predictions
(.008645 versus .011566). Keeping the same low weight from
the start helped at 65,536 by .002846 and on F476 by .005930.

## When the source was missing

Hurt counts any excess above 1e−10 bits on the 32-subword
sequence. The next two columns use stricter thresholds in
bits per sequence. Gross counts all excess without credit
for helpful guesses and divides by all subwords. The worst
excess rounded to two bits in every row.

| Panel and policy | High grants | Hurt | >.1 | >1 | Gross | Net gain |
|---|---:|---:|---:|---:|---:|---:|
| F476 Selective | 31 | 25 | 25 | 24 | .000450 | −.000311 |
| F476 Late | 31 + 70 | 80 | 79 | 71 | .001385 | −.001053 |
| F476 Recalibrated | 31 | 2,654 | 25 | 24 | .002748 | .001401 |
| 65,536 Selective | 16 | 12 | 11 | 10 | .000352 | −.000047 |
| 65,536 Late | 16 + 46 | 37 | 36 | 30 | .001110 | .000082 |
| 65,536 Recalibrated | 16 | 1,264 | 11 | 10 | .002504 | .003785 |
| 524,288 Soft | 79 | 1,192 | 56 | 50 | .003905 | .004825 |
| 524,288 Silent | 79 | 57 | 56 | 50 | .001963 | −.000628 |
| 524,288 Recalibrated | 10 | 1,192 | 7 | 6 | .002268 | .005814 |
| 524,288 LateSoft | 10 | 1,164 | 7 | 6 | .002106 | .003670 |
| 524,288 Selective | 10 | 7 | 7 | 6 | .000243 | .000221 |
| 524,288 Rotate | 10 + 52 | 49 | 47 | 41 | .001516 | −.000660 |
| 524,288 Late | 10 + 52 | 39 | 39 | 28 | .001193 | .000509 |

Late granted 3.29% [2.67%, 3.94%] on F476 and 4.04% on
both primary Pair banks, with lower endpoints 3.13% and
3.06%. Harmed percentages stayed below 3% on their means
but exceeded it at their upper endpoints. All missing mean
savings cleared −.002 including lower bounds. Pair 1,024
met the point targets with 46 grants and 33 hurt, but
its upper grant endpoint was 3.91%.

## Transfer with an omitted interval

Use [F486](../00486-subword-delayread/README.md)'s two
panels of 3,072 other stories, again with recovered records.
Gap counts hidden subwords between the stored record and
the visible observation. No candidate injection.

| Panel | Gap | Soft | Recalibrated | LateSoft | Selective | Rotate | Late | Late / Soft | Missing high | Missing hurt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | .11708 | .11416 | .11035 | .10443 | .10409 | .10677 | 91.19% | 101 | 77 |
| 1 | 0 | .11523 | .11215 | .10776 | .10125 | .10111 | .10328 | 89.63% | 120 | 87 |
| 0 | 32 | .06524 | .05960 | .04143 | .01289 | .01623 | .02527 | 38.73% | 103 | 76 |
| 1 | 32 | .05852 | .05462 | .03761 | .01116 | .01391 | .02152 | 36.78% | 109 | 84 |
| 0 | 96 | .05906 | .05518 | .03940 | .00901 | .01111 | .01977 | 33.47% | 118 | 93 |
| 1 | 96 | .05740 | .05304 | .03678 | .00904 | .01122 | .01974 | 34.39% | 121 | 94 |

At a 96-ID gap Late more than doubled Selective's savings on
both panels. It recovered only about a third of Soft. It
cleared the separate useful-evidence test everywhere except
panel 1 at gap 96, with a missing-source difference lower
bound of −.001128. It failed transfer in all six rows.
Recalibrated kept 91–94% of Soft's gain on the gapped rows
but still harmed over 2,600 missing questions per row.

## Work, checks and scope

Charge 760 reader positions to rank candidates, 63 for
Recent, and 127 for an active passage. Late's initial
refusals pay 103 to produce eight shadow forecasts even
if never used. A grant adds 24 with the prefix cached.
The ranges are 926–950 for Late and 823–950 for Selective.
At 524,288, Late and Rotate each required 1,428,576 positions
present and 1,423,824 missing, 10.72% and 12.52% above Selective.
At 65,536 those premiums were 9.27% and 12.45%. On F476
they were 4.92% and 12.44%. Retrieval costs stay fixed.
These are logical counts. This CPU replay used saved prices.

Intervals are paired percentiles from 5,000 story resamples
within origin bank, seed 4901. The comparisons share the
draws across conditions, placements and methods for the
same stories. Panels are reused development data. F483's
calibration included the missing F471 questions underlying
Pair. No new tuning, fitting, closed data or free generation.

With F483, F486 and F488 archived, run `make test preflight`
in a fresh OUT. Inspect the evidence and run `make run verify`
after admission. All margins, baseline prices and permissions
matched in the 20 comparisons. Synthetic tests covered altered
later outcomes, a strict threshold, empty grants, misleading
passages, rotation work, reporting and decision boundaries.
Every array matched with reversed replay. A separate CPU
calculation confirmed the sequence likelihoods, support,
costs and paired decisions. Both full development suites
passed. [Local archive](/home/user/data/research/llm-fundamentals/exp_00490/001_lateaccess/).

Next compare the low starting weight with a gate that uses
only the visible observation to decide where to apply it.
Keep reporting any harm and the greater-than-.1-bit tail
separately. A .0625 prior limits its own worst excess to
−log₂(.9375), about .09311 bits over all 32 positions.
