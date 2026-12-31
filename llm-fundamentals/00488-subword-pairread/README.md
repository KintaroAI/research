# F488 · Keeping the shortlist kept the predictive gain

**Both retrieval tests passed. Transferring the permission rule failed.**
[Plan](../tasks/00476-subword-pairread.md) · [Checks](../tasks/00476-subword-pairread.json)
· [Scores](/home/user/data/research/llm-fundamentals/exp_00488/001_pairread/verified.json)
· [Banks](../dev/pairread_data.py) · [Runner](../dev/subword_pairread.py)
· [Scoring](../dev/pairread_score.py) · [Tests](../dev/test_subword_pairread.py)
· [Independent audit](../dev/audit488.py) · Source `7a21e126` · `exp/00488`

**At half a million records the limited pair index saved
.02691 bits per future subword. Full saved .02687 and the
single-tag search saved .01834.** That advantage over single
tags held in both banks. The larger problem is finding the
passage at all. Supplying the correct address directly saved
.28329 bits. Pair with Selective captured only 9.50% of that.

**The stricter permission rule protected most missing-source
questions but kept only 76.02% of the less selective reader's
benefit.** The target was 90%. With the source absent it
reduced harmed forecasts from 1,192 to 7 out of 1,536. The
mean savings in that condition also fell.

## Keep retrieval and reading separate

Use [F481](../00481-subword-pairpost/README.md)'s eight
candidates per query and the original stored 64 subwords.
The frozen F258 reader prices each candidate on the 32
immediately following visible subwords. The winner is the
one with the smallest loss. Its lead over second place
determines its starting weight when predicting the next
32. Recent sees only the visible 32 and gets the remaining
weight. After every prediction the realized target updates
the weights for the next one.

[F483](../00483-subword-silence/README.md)'s **Soft** starts
the winner at .75 above a 24.3860-bit lead, .0625 otherwise.
**Selective** uses .75 above 37.2937 bits and zero otherwise.
No cutoffs changed. Selective is primary. Both use exact
text with no learned writer. Each row below uses 1,536
source-present stories and their paired missing-source
controls. A gain is the mean number of bits saved per
future subword against Recent.

| Records | Retrieval | Source in 8 and chosen | Selective gain | Soft gain | Missing Selective | Missing Soft |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | Full | 1,030 | .154827 | .174645 | −.000224 | .000509 |
| 1,024 | Rescore32 | 1,030 | .154827 | .174645 | −.000224 | .000509 |
| 1,024 | Pair | 614 | .095500 | .100314 | .000129 | −.000723 |
| 65,536 | Full | 408 | .054720 | .063854 | .000009 | .002246 |
| 65,536 | Rescore32 | 402 | .054901 | .064586 | .000218 | .002810 |
| 65,536 | Pair | 406 | .054606 | .063765 | −.000047 | .002259 |
| 524,288 | Full | 221 | .026874 | .035444 | .000221 | .004934 |
| 524,288 | Rescore32 | 136 | .018335 | .023497 | −.000049 | .003063 |
| 524,288 | Pair | 222 | .026914 | .035405 | .000221 | .004825 |

Whenever the true address reached the eight, F258 chose it
at every size. This also includes the three accidental
low-address hits for Pair at 1,024. Smaller banks still
benefit from single-tag matches. At 1,024 the pair route
kept only 61.68% of Full Selective's gain, losing 417
Full hits and adding one. At 65,536 it lost three and
added one. At 524,288 it retained all 221 and added one.

Recent cost 2.45972 bits per subword. With the supplied
address and weight one the saving was .28329 [.27066,
.29576]. This comparison measures available context. The
supplied reader is never used for routing.

## Registered comparisons

Use 5,000 whole-query bootstrap resamples, paired across
sizes and conditions and stratified by originating bank.
Brackets give the 2.5th and 97.5th percentiles, seed 4881.

| Records | Permission | Pair / Full gain | Pair minus 90% of Full | Missing Pair minus Full |
|---:|---|---:|---:|---:|
| 65,536 | Selective | 99.79% | .005358 [.004438, .006239] | −.000056 [−.000168, .000000] |
| 524,288 | Selective | 100.15% | .002727 [.002200, .003303] | .000000 [.000000, .000000] |
| 65,536 | Soft | 99.86% | .006297 [.005351, .007212] | .000013 [−.000158, .000186] |
| 524,288 | Soft | 99.89% | .003505 [.002701, .004320] | −.000109 [−.000289, .000016] |

Pair cleared 95% on the point estimate, the lower margin
against 90% and the missing-source guard of −.001 at both
primary sizes. At 524,288 Full and Pair Selective issued
identical missing-source savings for all 1,536 questions.
On present queries the gain over Full was .000040
[−.000110, .000230]. This supports preserving benefit
without establishing improvement over Full.

Against Rescore32 at 524,288, Pair Selective gained
.008579 [.004235, .012828] bits with the source. The two
banks gained .006213 and .010944. Missing-source gain
changed by .000270 [−.000341, .000992], within the limit.
At 65,536 the corresponding present change was −.000295
[−.002410, .001774]. There is no clear gain there.

## What abstaining cost

The table counts permissions to start high on **Pair**.
A refused true winner still contributes with Soft. It gets
zero weight with Selective. Harm means a higher total
continuation cost than Recent by more than 1e−10 bits.

| Records | Rule | Present high | High but wrong | True refused | Present harmed | Missing high | Missing harmed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | Soft | 676 | 63 | 1 | 886 | 101 | 1,345 |
| 1,024 | Selective | 595 | 8 | 27 | 79 | 17 | 10 |
| 65,536 | Soft | 441 | 45 | 10 | 997 | 85 | 1,264 |
| 65,536 | Selective | 365 | 4 | 45 | 51 | 16 | 12 |
| 524,288 | Soft | 297 | 83 | 8 | 1,067 | 79 | 1,192 |
| 524,288 | Selective | 206 | 16 | 32 | 40 | 10 | 7 |

Selective retained 85.64% of Soft's present gain at 65,536,
a difference of −.002782 [−.006224, .000184] from the
90% target. That missed on the point estimate. At 524,288
it kept 76.02%, missing by .004951 [.002186, .007989].

Missing high permissions with Selective were 1.04%
[.59%, 1.56%] and .65% [.26%, 1.04%], below 3%. Its
missing-source gains were −.000047 [−.000439, .000456]
and .000221 [−.000280, .000896]. Both cleared −.002.
Harmed fractions were under 1%, below the 3% threshold.
Worst excess over all 32 positions stayed within two bits.

On the largest missing bank, Soft improved 344 questions
and harmed 1,192. The positive contributions averaged
+.008730 across all 1,536 and the negative contributions
−.003905. With Selective, 1,526 stayed unchanged, three
improved and seven got worse. A missing labeled source
does not imply that no other passage can help. The higher
Soft mean hides many small losses. Separating cutoff
changes from the loss of the low-weight forecast would
require a matched comparison.

## Cost and scope

The index work is [F481](../00481-subword-pairpost/README.md)'s.
For 524,288 records and a present source, Full averaged
17,848 posting visits. Rescore32 read 608 plus 4,806
saved tag IDs. Pair averaged 512 visits and 3,785 saved
tag IDs. With row, column and offset reads it used 5,190
address probes. With the source missing that total was
5,183. Storing pairs cost up to 3.76× the single-tag
address bytes. All three use the same separate payload
of 64 two-byte IDs per record, 64 MiB at the largest size.

The eight price checks cost 760 reader positions per
question. Recent adds 63. Using the retrieval for the
next 32 adds 127. At 524,288 Pair Selective needed
1,290,290 positions on 1,536 present queries and 1,265,398
on their missing twins. Soft needed 1,459,200 each. These
are logical costs if each policy runs on its own. Actual
evaluation shared forecast prices between policies.

The extra distractors are nested F257 training windows
from [F479](../00479-subword-budgetpost/README.md), some
crossing story boundaries. Its filter excludes full copies
of source and query. After fixing forecasts a scan found
zero exact 32-ID answer copies inside these distractors.
The reader could still know parts of the training text.

F483 calibrated the stricter threshold on these same
F471 questions with missing sources, other shortlists
or decoded records. Both threshold and banks are fixed.
This tests interference on reused development questions.
It does not establish general calibration. The 32 visible
IDs follow the source immediately. Results concern
teacher-forced futures with exact payloads, no writer
drift, no omitted interval and no free generation.

## Verification

Use the [Makefile](Makefile) and [local files](/home/user/data/research/llm-fundamentals/exp_00488/001_pairread/).
From this directory, run `make test preflight` with pinned
archives and a fresh OUT, inspect the evidence and then
run `make run verify`. Frozen F258 inference used the
RTX 4090 in PCI order. The two pilot groups of 128 each
saved .27134 and .27691 bits over Recent and .70199
and .68868 over rotated sources, clearing .02. The pilot
is an input check on the same open questions.

Preflight matched all F457 literal-control prices, winners
and future prices, the F471 Recent outputs, original tags
and the F479 and F481 bank arrangements. Tests covered
future corruption, ties, strict cutoff behavior, zero
weights, work, the sequence bound and decision thresholds.
All rankings and permissions were fixed before scoring
the two support conditions. Replay with reversed queries
matched every array. A separate CPU audit reconstructed
slots, permissions, gains from cumulative likelihoods,
answer overlap, positions and paired intervals. No model
training or closed exam.

Next test cutoff and minimum weight separately at scale.
Report harm by size as well as frequency. A tiny excess
in bits and a confident wrong choice have different costs.
