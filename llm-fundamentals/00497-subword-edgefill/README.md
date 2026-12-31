# F497 · Repeating one message biases predictions toward that passage

**Negative for overall transfer. Earlier repeats improved.**
· [Plan](../tasks/00485-subword-edgefill.md)
· [Gates](../tasks/00485-subword-edgefill.json)
· [Study](../dev/subword_edgefill.py)
· [Cases](../dev/edgefill_panel.py)
· [Messages](../dev/edgefill_io.py)
· [Scoring](../dev/edgefill_score.py)
· [Tests](../dev/test_subword_edgefill.py)
· [CPU audit](../dev/audit497.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00497/001_edgefill/verified.json)

The tree learned to process two or four passages in
[F491](../00491-subword-edgemix/README.md). Given three
passages B, C and D, we filled the missing slot with an
existing message. Repeating the oldest kept the latest
pair C,D together and gave both sides the same depth.

The oldest passage became more influential. When a target
occurred only in B, this saved **.192 to .229 bits per
subword** over practicing with only C,D. But forecasts
for targets found only in D cost .096 to .124 bits more.
Across all targets the saving was just **.00167 to .00297
bits** and every interval included zero. The threshold
was .005.

The fourth panel confirmed the tradeoff. On this new open
sample the repeated oldest message saved .22871 on B-only
targets, lost .11878 on D-only targets and saved .00258
overall. No shape passed both requirements on even one
panel, under either training assignment.

## The same three pieces of evidence

Write M for a single application of the shared merge.
Every comparison preserves chronological order. The
doubled variants reference an existing record twice.
Only the three distinct passages and the literal suffix
are available.

| Shape | Computation |
|---|---|
| Left | M(M(B,C),D) |
| Right | M(B,M(C,D)) |
| DoubleB | M(M(B,B),M(C,D)) |
| DoubleC | M(M(B,C),M(C,D)) |
| DoubleD | M(M(B,C),M(D,D)) |

All four-number sequences give **F348 / shard 44 / shard
40 / shard 39**. Each panel contains 8,192 stories with
eight scored predictions. Positive savings favor the
named shape. Brackets give 95% intervals from 5,000
bootstrap samples of whole donor pairs, seed 4872.

For **Quarter DoubleB** require .005 overall and .10 on
Earlier against each of three controls, with positive
lower bounds throughout. The controls are a dedicated
short model on C,D, the same weights on C,D, and
replacing every occurrence of B with another story's
corresponding passage. Replacing B hurt sharply, but
keeping it was worth much less compared with dropping it.

| DoubleB savings over | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Dedicated Short | 0.00297 [−0.00091, 0.00693] | 0.00227 [−0.00146, 0.00603] | 0.00167 [−0.00213, 0.00537] | 0.00258 [−0.00130, 0.00645] |
| Own short path | 0.00630 [0.00241, 0.01019] | 0.00732 [0.00355, 0.01110] | 0.00201 [−0.00170, 0.00576] | 0.00608 [0.00211, 0.00983] |
| Donor B | 0.16580 [0.15817, 0.17320] | 0.16959 [0.16204, 0.17724] | 0.16328 [0.15573, 0.17050] | 0.16441 [0.15702, 0.17175] |
| Short on Earlier | 0.22481 [0.17851, 0.27368] | 0.19189 [0.14114, 0.24203] | 0.20373 [0.15385, 0.25548] | 0.22871 [0.18389, 0.27489] |
| Own short on Earlier | 0.22608 [0.17961, 0.27423] | 0.21930 [0.16771, 0.27259] | 0.22514 [0.17756, 0.27537] | 0.24466 [0.19729, 0.29345] |
| Donor B on Earlier | 0.49111 [0.41353, 0.57206] | 0.47359 [0.39138, 0.55848] | 0.51503 [0.43522, 0.59597] | 0.50649 [0.42126, 0.59213] |

The other shapes and Repeat are separate checks. Earlier
requires that the target only occurred in B among the
available passages, with exclusions below.

| Shape | Savings over Short | Savings over Short on Earlier | Panels passed |
| --- | ---: | ---: | ---: |
| Quarter Left | 0.00127 / −0.00167 / −0.00065 / 0.00080 | 0.19276 / 0.16162 / 0.12554 / 0.18656 | 0 |
| Quarter Right | 0.00524 / 0.00335 / 0.00691 / 0.00514 | 0.06790 / 0.05420 / 0.07842 / 0.05512 | 0 |
| Quarter DoubleB | 0.00297 / 0.00227 / 0.00167 / 0.00258 | 0.22481 / 0.19189 / 0.20373 / 0.22871 | 0 |
| Quarter DoubleC | 0.00433 / 0.00124 / 0.00214 / 0.00291 | 0.11865 / 0.09067 / 0.08858 / 0.11193 | 0 |
| Quarter DoubleD | 0.00193 / 0.00069 / 0.00183 / 0.00267 | 0.10025 / 0.04375 / 0.05683 / 0.07973 | 0 |
| Repeat Left | 0.00158 / −0.00177 / −0.00209 / 0.00067 | 0.18953 / 0.15324 / 0.13789 / 0.18769 | 0 |
| Repeat Right | 0.00590 / 0.00321 / 0.00536 / 0.00530 | 0.07575 / 0.03477 / 0.08332 / 0.07614 | 0 |
| Repeat DoubleB | 0.00311 / 0.00126 / 0.00128 / 0.00376 | 0.20561 / 0.17714 / 0.19180 / 0.22290 | 0 |
| Repeat DoubleC | 0.00415 / 0.00077 / 0.00129 / 0.00177 | 0.11105 / 0.07869 / 0.08507 / 0.11548 | 0 |
| Repeat DoubleD | 0.00234 / 0.00028 / 0.00157 / 0.00250 | 0.08622 / 0.04597 / 0.05324 / 0.09056 | 0 |

## Where did the gains go?

Right gave the lowest measured overall cost on each panel.
DoubleB beat Right by .125 to .174 bits on Earlier and
lost .073 to .115 on D-only targets. All eight of these
paired intervals excluded zero. Left preserved B at a
cost to D. DoubleB had a small overall advantage over
Left, with positive lower bounds on just one panel.
The registered condition for resolving the tradeoff
therefore failed.

| DoubleB savings over | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Left | 0.00169 [−0.00131, 0.00473] | 0.00393 [0.00105, 0.00685] | 0.00231 [−0.00066, 0.00525] | 0.00178 [−0.00127, 0.00481] |
| Left on Earlier | 0.03205 [−0.00127, 0.06732] | 0.03028 [−0.00383, 0.06440] | 0.07819 [0.04274, 0.11387] | 0.04215 [0.00769, 0.07613] |
| Right | −0.00227 [−0.00544, 0.00098] | −0.00108 [−0.00410, 0.00202] | −0.00525 [−0.00828, −0.00221] | −0.00256 [−0.00589, 0.00062] |
| Right on Earlier | 0.15691 [0.11549, 0.19814] | 0.13770 [0.09586, 0.17960] | 0.12531 [0.08796, 0.16416] | 0.17359 [0.13356, 0.21355] |
| DoubleC | −0.00136 [−0.00435, 0.00175] | 0.00102 [−0.00188, 0.00397] | −0.00047 [−0.00354, 0.00262] | −0.00033 [−0.00348, 0.00277] |
| DoubleC on Earlier | 0.10616 [0.07244, 0.14278] | 0.10122 [0.06381, 0.13848] | 0.11515 [0.07668, 0.15565] | 0.11679 [0.08120, 0.15262] |
| DoubleD | 0.00103 [−0.00225, 0.00458] | 0.00157 [−0.00185, 0.00514] | −0.00016 [−0.00355, 0.00317] | −0.00009 [−0.00354, 0.00332] |
| DoubleD on Earlier | 0.12457 [0.08488, 0.16711] | 0.14814 [0.10282, 0.19486] | 0.14691 [0.10363, 0.19299] | 0.14898 [0.11070, 0.18686] |

These exploratory slices compare each Quarter shape to
dedicated Short. C-only and D-only targets identify
isolated repeats from the middle and most recent passages.
New targets were absent from the entire available context.

| Shape | C only | D only | New |
| --- | ---: | ---: | ---: |
| Left | 0.02413 / 0.03359 / 0.04039 / 0.05825 | −0.10912 / −0.11830 / −0.12860 / −0.14905 | −0.01022 / −0.01854 / −0.01667 / −0.01507 |
| Right | −0.00371 / −0.00380 / −0.00721 / −0.00953 | −0.01850 / −0.03183 / −0.00879 / −0.03697 | 0.00325 / 0.00208 / 0.00461 / 0.00533 |
| DoubleB | −0.05054 / −0.02100 / −0.05303 / −0.02263 | −0.09570 / −0.10462 / −0.12387 / −0.11878 | −0.00392 / −0.00893 / −0.00776 / −0.00646 |
| DoubleC | 0.05330 / 0.06080 / 0.06673 / 0.05350 | −0.09056 / −0.09020 / −0.08165 / −0.12079 | −0.00203 / −0.00793 / −0.00911 / −0.00511 |
| DoubleD | −0.07479 / −0.07994 / −0.10188 / −0.07209 | 0.01645 / 0.02157 / 0.03607 / 0.00889 | 0.00593 / 0.00273 / 0.00300 / 0.00630 |

Among the three balanced shapes, the one doubling a
particular passage always had the lowest measured cost
on that passage's exclusive repeats. For example, relative
to DoubleC, DoubleB saved .101 to .117 on B-only targets
and cost .076 to .120 more on C-only targets. The paired
intervals for both differences excluded zero on all
panels. The result is consistent with competition among
passages for a limited message. It leaves open how much
of that tradeoff a different merge or practice schedule
could avoid.

| DoubleB savings over | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Left on C only | −0.07467 [−0.11090, −0.03992] | −0.05459 [−0.08609, −0.02393] | −0.09341 [−0.12650, −0.06073] | −0.08088 [−0.11471, −0.04809] |
| Left on D only | 0.01342 [−0.01912, 0.04564] | 0.01368 [−0.01736, 0.04359] | 0.00473 [−0.02379, 0.03433] | 0.03027 [0.00026, 0.06093] |
| Left on New | 0.00630 [0.00137, 0.01150] | 0.00961 [0.00477, 0.01460] | 0.00891 [0.00379, 0.01406] | 0.00860 [0.00361, 0.01342] |
| Right on C only | −0.04683 [−0.08798, −0.00685] | −0.01720 [−0.05382, 0.02043] | −0.04581 [−0.07929, −0.01197] | −0.01310 [−0.04734, 0.02121] |
| Right on D only | −0.07720 [−0.11141, −0.04266] | −0.07279 [−0.10345, −0.04172] | −0.11509 [−0.14750, −0.08395] | −0.08181 [−0.11560, −0.04996] |
| Right on New | −0.00717 [−0.01231, −0.00214] | −0.01100 [−0.01605, −0.00607] | −0.01237 [−0.01732, −0.00745] | −0.01179 [−0.01698, −0.00673] |
| DoubleC on C only | −0.10384 [−0.14119, −0.06721] | −0.08180 [−0.11794, −0.04567] | −0.11976 [−0.15446, −0.08595] | −0.07614 [−0.10962, −0.04312] |
| DoubleC on D only | −0.00514 [−0.03606, 0.02741] | −0.01442 [−0.04359, 0.01455] | −0.04222 [−0.07099, −0.01300] | 0.00201 [−0.02755, 0.03233] |
| DoubleC on New | −0.00189 [−0.00678, 0.00319] | −0.00100 [−0.00565, 0.00392] | 0.00135 [−0.00363, 0.00642] | −0.00135 [−0.00639, 0.00361] |
| DoubleD on C only | 0.02425 [−0.01703, 0.06493] | 0.05894 [0.01846, 0.10054] | 0.04885 [0.01281, 0.08493] | 0.04946 [0.00995, 0.08914] |
| DoubleD on D only | −0.11215 [−0.14871, −0.07525] | −0.12619 [−0.16133, −0.08974] | −0.15994 [−0.20014, −0.12216] | −0.12767 [−0.16363, −0.09256] |
| DoubleD on New | −0.00985 [−0.01527, −0.00416] | −0.01166 [−0.01713, −0.00604] | −0.01076 [−0.01635, −0.00546] | −0.01276 [−0.01823, −0.00725] |

## Absolute costs

Bits per predicted subword, lower is better. The large
gap to the uncompressed raw text remains.

| Model | All | Earlier |
| --- | ---: | ---: |
| Raw110 | 2.57393 / 2.57262 / 2.57271 / 2.60424 | 5.64493 / 6.13468 / 5.89984 / 6.31710 |
| Raw158 | 2.51205 / 2.50217 / 2.50609 / 2.53312 | 3.92508 / 4.13395 / 4.05303 / 4.36157 |
| Short | 3.08737 / 3.07148 / 3.08206 / 3.11377 | 6.02904 / 6.32163 / 6.26974 / 6.59949 |
| Quarter Short | 3.09071 / 3.07653 / 3.08241 / 3.11727 | 6.03031 / 6.34904 / 6.29114 / 6.61544 |
| Quarter Left | 3.08610 / 3.07314 / 3.08271 / 3.11297 | 5.83628 / 6.16001 / 6.14419 / 6.41292 |
| Quarter Right | 3.08213 / 3.06813 / 3.07515 / 3.10863 | 5.96114 / 6.26743 / 6.19132 / 6.54436 |
| Quarter DoubleB | 3.08441 / 3.06921 / 3.08040 / 3.11119 | 5.80423 / 6.12973 / 6.06600 / 6.37077 |
| Quarter DoubleC | 3.08305 / 3.07024 / 3.07992 / 3.11086 | 5.91039 / 6.23095 / 6.18115 / 6.48756 |
| Quarter DoubleD | 3.08544 / 3.07078 / 3.08023 / 3.11110 | 5.92880 / 6.27788 / 6.21291 / 6.51975 |

## Reused weights and packet accounting

Use [F491 Quarter and Repeat](../00491-subword-edgemix/README.md)
without updates. These use two or four leaves during
practice, with one of every four examples at the shorter
depth. Repeat has a different assignment of short examples.
The initial weights and stream are shared. Short is the
dedicated [F487 two-leaf model](../00487-subword-edgelevel/README.md).
B, C and D are consecutive 48-subword passages, followed
by 14 literal IDs and eight targets. No prediction or
score mask uses the earlier passage A.

Each message has 28 signed [four-bit coordinates](../00484-subword-edgepack/README.md).
Store three 14-byte leaf records once. Each nonterminal
merge uses the same quantization. At the root send only
28 hard signs, followed by 196 bits for the literal IDs.
Both the intermediate records and final packet were read
from disk before use. Order and stride are fixed by the
treatment, so no per-story pointer or delimiter is needed.

| Route | Parent calls | Stored leaves | Additional merged records | Delivered | Total retained |
|---|---:|---:|---:|---:|---:|
| Two leaves | 1 | 28 B | 0 B | 28 B | 56 B |
| Left or Right | 2 | 42 B | 14 B | 28 B | 84 B |
| Any doubled leaf | 3 | 42 B | 28 B | 28 B | 98 B |

These figures exclude shared weights, upstream feature
extraction, transient activations and verification files.
The reader uses 16 context positions in each case.
The implementation feeds a redundant B alongside B to
preserve the original batched geometry of the writer.
Only one B record is stored. The larger retained size and
extra merge matter when comparing to either original
shape. Comparisons among the three repeated-leaf variants
hold both costs fixed.

## Cases and setup

Keep [F491's three open panels](../00491-subword-edgemix/README.md),
including its eight known training matches on F348.
Add an open transfer panel from TinyStories shard 39.
Only the latter raw shard was needed for selection. Skip
83,827 short documents, 52 cases crossing a blank line and
four duplicate documents. Of 16,117 eligible cases order a
reserve of 9,216 by PCG64 seed 4971 after the within-story
offset draws. Exclude any 48-ID leaf or final 24-ID tail
matching a prior panel, pilot or exact training substring.
There were 16 training matches on A and 12 on the tail.
Take the first 8,192 clean cases. The fourth panel is new
to this comparison. Earlier open work may have used some
of these stories. The closed exam stayed sealed.

Each comparison uses identical targets, scored before
revealing the next subword. The donor is halfway around
each panel, with the same position in that story. For
Earlier require a subword with an ASCII letter and at
most 400,000 training occurrences, present in B and
absent from C, D, the suffix, previous answers and donor B.
Apply the same rule with the corresponding source and
donor to the C-only and D-only slices. New excludes the
158-ID context, previous answers and donor B. All masks
are for scoring only.

| Targets | F348 | Shard 44 | Shard 40 | Shard 39 |
|---|---:|---:|---:|---:|
| Earlier | 986 | 1,088 | 1,051 | 1,060 |
| C only | 1,048 | 1,084 | 1,096 | 1,080 |
| D only | 1,390 | 1,352 | 1,399 | 1,325 |
| New | 23,649 | 23,949 | 23,773 | 24,016 |

Before testing the new shapes, require at least 100 targets
per slice and raw evidence that B is useful. With 158 raw
IDs require .005 overall and .20 on Earlier versus the
last 110, and .20 on Earlier versus replacing B.
Require positive lower bounds throughout. Replay both
original brackets, their donor substitutions and the short
forecasts on the three archived panels. Use the separate
512 pilots to check intermediate bytes, causal inputs
and the final packet at the new shapes. All checks passed.

| Raw158 savings over | F348 | Shard 44 | Shard 40 | Shard 39 |
|---|---:|---:|---:|---:|
| Raw110 | 0.06188 [0.05708, 0.06688] | 0.07046 [0.06518, 0.07586] | 0.06662 [0.06137, 0.07204] | 0.07113 [0.06597, 0.07643] |
| Raw110 on Earlier | 1.71986 [1.55541, 1.89583] | 2.00073 [1.82243, 2.18538] | 1.84681 [1.68786, 2.01737] | 1.95553 [1.78451, 2.13941] |
| Donor B on Earlier | 1.95098 [1.77673, 2.13780] | 2.21811 [2.03067, 2.41495] | 2.07728 [1.90289, 2.25986] | 2.21774 [2.03248, 2.41561] |

Use source commit `a9503598` on a 4090 with verified F491
dependencies, TinyStories shard 39 and a fresh `OUT`.
Run `make test preflight` here. Inspect admission evidence
before `make run verify`. Six focused tests, both shared
suites, full fresh replay and the independent CPU audit
passed. No training or timing comparison was performed.

A useful next test would give the same merge a small
share of three-leaf practice. Check transfer to a bracket
held out during training, and retain the same tests on
two and four leaves. Repeating a leaf alone does not
establish a general way to handle missing branches.
