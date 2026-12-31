# F472 · Can literal overlap rescue the second reader choice?

[Plan](../tasks/00460-subword-lexvote.md)
· [Gates](../tasks/00460-subword-lexvote.json)
· [Literal ranking](../dev/lexvote_index.py)
· [Scoring](../dev/lexvote_probe.py)
· [Study](../dev/subword_lexvote.py)
· [Tests](../dev/test_subword_lexvote.py)
· [Independent CPU check](../dev/audit472.py)
· Source `c82eff63` · `exp/00472`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00472/001_lexvote/verified.json)

**The combined vote passed.** Keep the learned tree's
first candidate. Choose its companion by combining
learned rank with the rank from literal text overlap.
This raised correct selections from 653 to 727 on F460
and 500 to 556 on F455, still using just two reader
checks. Rotating the same overlap scores among the
wrong records lost the benefit.

**Giving the second place entirely to literal overlap
did even better on average**, with 792 and 619 correct
selections. That was a descriptive comparison. It
narrowly missed the missing-source uncertainty margin
on F455. Both panels are reused open evidence.

## How much did prediction improve?

Each query has one bank with its source and one without.
Count savings over the same reader with the latest 96
subwords alone. Positive changes mean fewer bits per
next subword. At full size the added savings over Even
were **.002638 and .003135 bits**. This increases the
savings by 8.3% and 12.0%. Relative to the entire loss
of Even the reduction is only 0.10% and 0.13%.

| Panel | Chunks | Blend vs Even | Blend vs Shift | Finalist rate vs Even, points |
|---|---:|---:|---:|---:|
| F460 | 64 | +0.002638 [+0.000547, +0.004769] | +0.005623 [+0.003109, +0.008137] | +4.69 [+3.65, +5.68] |
| F460 | 56 | +0.002510 [+0.000468, +0.004650] | +0.005134 [+0.002463, +0.007876] | +4.73 [+3.72, +5.79] |
| F455 | 64 | +0.003135 [+0.001343, +0.005016] | +0.003446 [+0.001060, +0.005814] | +4.44 [+3.30, +5.59] |
| F455 | 56 | +0.004124 [+0.001873, +0.006673] | +0.004120 [+0.001095, +0.007137] | +4.62 [+3.47, +5.95] |

At 64 chunks the registered test required positive
average gains over both Even and Shift on both panels
and positive lower bounds on F460. Both panels cleared
zero at the lower bounds too. Finalist rate improved
by over four percentage points on each, clearing the
−2 point mean and −5 point lower limits. The missing
controls below also passed. The partial bank results
at 56 chunks are descriptive.

Intervals use 5,000 whole-story paired resamples with
both banks and all arms together. Report the 2.5th and
97.5th percentiles using seeds 4720 plus the completed
chunk count for F460 and 4820 plus that count for F455.
Do not combine snapshots as independent observations.

## Where the extra correct records came from

F460 uses previously evaluated endings and F455 uses
different stories, also tested earlier. The source
documents across panels are disjoint. Their prior use
makes a separate confirmation important.

| Panel | Chunks | Histories | Reached of 192 | Among 16 | First | Second | Ranks 3–16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F460 | 64 | 1920 | 1179 | 1008 | 557 | 135 | 316 |
| F460 | 56 | 1692 | 1029 | 877 | 499 | 113 | 265 |
| F455 | 64 | 1396 | 891 | 778 | 437 | 95 | 246 |
| F455 | 56 | 1211 | 763 | 665 | 369 | 86 | 210 |

In F467 the full-bank scan located 274 and 199 missed
sources at exact ranks 3–16. Qualification confirmed
that every one remained inside the beam's top 16. The
actual shortlists yielded 316 and 246 cases at ranks 3–16 in
total. They can include records beyond full-bank rank 16
when stronger distractors fall out of the beam.

All seven arms share the first candidate. Second counts
correct sources in the other slot, before choosing
between the two. The + / − columns count changes in
which individual stories have a correct finalist and a
correct winner relative to Even. The last column divides
savings by the original Static reader's savings. Static
used the whole-bank layout and its original folded-key
ranking. It did not pay for this lexical pass.

| Panel | Arm | Second | Finalists + / − | Chosen | Chosen + / − | Savings | Fraction of Static |
|---|---|---:|---:|---:|---:|---:|---:|
| F460 | Even | 135 | +0 / −0 | 653 | +0 / −0 | 0.031808 | 93.17% |
| F460 | Blend | 225 | +97 / −7 | 727 | +96 / −22 | 0.034445 | 100.90% |
| F460 | Shift | 68 | +31 / −98 | 592 | +43 / −104 | 0.028822 | 84.43% |
| F460 | Literal | 294 | +195 / −36 | 792 | +194 / −55 | 0.039004 | 114.25% |
| F460 | Singles | 230 | +106 / −11 | 735 | +105 / −23 | 0.035251 | 103.26% |
| F460 | Pairs | 216 | +96 / −15 | 717 | +94 / −30 | 0.034241 | 100.30% |
| F460 | Count | 214 | +92 / −13 | 723 | +96 / −26 | 0.034457 | 100.93% |
| F455 | Even | 95 | +0 / −0 | 500 | +0 / −0 | 0.026142 | 92.12% |
| F455 | Blend | 157 | +65 / −3 | 556 | +67 / −11 | 0.029277 | 103.16% |
| F455 | Shift | 45 | +17 / −67 | 462 | +31 / −69 | 0.025831 | 91.02% |
| F455 | Literal | 231 | +155 / −19 | 619 | +156 / −37 | 0.034380 | 121.14% |
| F455 | Singles | 152 | +64 / −7 | 548 | +65 / −17 | 0.030100 | 106.06% |
| F455 | Pairs | 152 | +64 / −7 | 551 | +67 / −16 | 0.029443 | 103.75% |
| F455 | Count | 144 | +55 / −6 | 543 | +57 / −14 | 0.029410 | 103.63% |

On F460, Blend recovered 97 new correct finalists and
displaced seven. Among stories whose true record was
already first, the reader chose it 519 times instead
of 531. An appealing second choice can divert the
reader even when the first candidate stays fixed.

In a descriptive breakdown by the true record's
original shortlist rank, Literal won 39 cases from
ranks 9–16 on F460 and 46 on F455. Blend won none
from those positions in either panel. The second
vote for key rank may be too strong after the key has
already restricted the pool to a shortlist.

### Changes against Even, full banks

Changed counts queries receiving a different second
candidate. Accepted counts queries whose retrieved
text starts with the higher mixture weight.

| Panel | Arm | Changed | Accepted | Prediction change | Finalist change, points |
|---|---|---:|---:|---:|---:|
| F460 | Blend | 990 | 526 | +0.002638 [+0.000547, +0.004769] | +4.69 [+3.65, +5.68] |
| F460 | Shift | 1297 | 461 | −0.002986 [−0.005186, −0.000814] | −3.49 [−4.64, −2.34] |
| F460 | Literal | 1582 | 567 | +0.007196 [+0.004340, +0.009968] | +8.28 [+6.77, +9.74] |
| F460 | Singles | 992 | 532 | +0.003444 [+0.001157, +0.005763] | +4.95 [+3.85, +5.99] |
| F460 | Pairs | 1033 | 521 | +0.002433 [+0.000432, +0.004510] | +4.22 [+3.18, +5.26] |
| F460 | Count | 1008 | 524 | +0.002649 [+0.000639, +0.004723] | +4.11 [+3.07, +5.11] |
| F455 | Blend | 701 | 384 | +0.003135 [+0.001343, +0.005016] | +4.44 [+3.30, +5.59] |
| F455 | Shift | 915 | 343 | −0.000311 [−0.002059, +0.001600] | −3.58 [−4.94, −2.36] |
| F455 | Literal | 1143 | 432 | +0.008238 [+0.004950, +0.011714] | +9.74 [+8.02, +11.53] |
| F455 | Singles | 747 | 377 | +0.003958 [+0.001878, +0.006240] | +4.08 [+2.94, +5.30] |
| F455 | Pairs | 710 | 382 | +0.003301 [+0.001487, +0.005173] | +4.08 [+2.94, +5.30] |
| F455 | Count | 713 | 376 | +0.003268 [+0.001426, +0.005248] | +3.51 [+2.44, +4.66] |

Using only singles still improved the mean over Even.
With both types present, Count matched or slightly
exceeded Blend's mean. This study supports assigning
literal evidence to the correct candidates. It leaves
open whether the large pair-frequency table or inverse
frequency weights are necessary.

### What happens when the record is missing?

| Panel | Arm | Changed | Accepted | Missing vs Recent | Missing vs Even |
|---|---|---:|---:|---:|---:|
| F460 | Even | 0 | 112 | +0.001759 [+0.000774, +0.002816] | +0.000000 [+0.000000, +0.000000] |
| F460 | Blend | 1103 | 111 | +0.001818 [+0.000787, +0.002920] | +0.000059 [−0.000732, +0.000851] |
| F460 | Shift | 1242 | 93 | +0.001971 [+0.001009, +0.003012] | +0.000212 [−0.000494, +0.000912] |
| F460 | Literal | 1688 | 121 | +0.002455 [+0.001325, +0.003721] | +0.000697 [−0.000283, +0.001716] |
| F460 | Singles | 1099 | 118 | +0.002111 [+0.001078, +0.003183] | +0.000352 [−0.000419, +0.001147] |
| F460 | Pairs | 1113 | 120 | +0.001462 [+0.000428, +0.002552] | −0.000297 [−0.001064, +0.000483] |
| F460 | Count | 1076 | 118 | +0.001832 [+0.000757, +0.002959] | +0.000073 [−0.000684, +0.000898] |
| F455 | Even | 0 | 75 | +0.002297 [+0.000952, +0.003793] | +0.000000 [+0.000000, +0.000000] |
| F455 | Blend | 743 | 80 | +0.002472 [+0.001147, +0.003961] | +0.000175 [−0.000650, +0.000962] |
| F455 | Shift | 930 | 77 | +0.002224 [+0.000760, +0.003863] | −0.000073 [−0.000866, +0.000721] |
| F455 | Literal | 1194 | 82 | +0.002291 [+0.000868, +0.003862] | −0.000006 [−0.001096, +0.001078] |
| F455 | Singles | 761 | 81 | +0.002643 [+0.001291, +0.004157] | +0.000346 [−0.000497, +0.001124] |
| F455 | Pairs | 763 | 81 | +0.002208 [+0.000834, +0.003751] | −0.000089 [−0.001002, +0.000761] |
| F455 | Count | 765 | 81 | +0.002234 [+0.000888, +0.003708] | −0.000063 [−0.000858, +0.000715] |

Blend's gains over Recent and changes against Even
both stayed above −.001 including lower bounds. Literal's
F455 mean change was −.000006. Its lower bound of
−.001096 misses the same margin by .000096. This is
uncertainty about safety under the proposed rule.
There is no clear average harm in this interval.

### Incomplete banks

| Panel | Arm | Second | Chosen | Present savings | Missing savings | Present change vs Even |
|---|---|---:|---:|---:|---:|---:|
| F460 | Even | 113 | 573 | 0.033046 | 0.001733 | +0.000000 [+0.000000, +0.000000] |
| F460 | Blend | 193 | 635 | 0.035556 | 0.001720 | +0.002510 [+0.000468, +0.004650] |
| F460 | Shift | 75 | 549 | 0.030422 | 0.002061 | −0.002624 [−0.004920, −0.000450] |
| F460 | Literal | 252 | 697 | 0.040349 | 0.002403 | +0.007303 [+0.004213, +0.010416] |
| F460 | Singles | 192 | 648 | 0.036915 | 0.002046 | +0.003868 [+0.002079, +0.005728] |
| F460 | Pairs | 191 | 638 | 0.035825 | 0.001273 | +0.002779 [+0.000773, +0.004841] |
| F460 | Count | 181 | 633 | 0.035056 | 0.001314 | +0.002010 [−0.000188, +0.004185] |
| F455 | Even | 86 | 428 | 0.028197 | 0.002306 | +0.000000 [+0.000000, +0.000000] |
| F455 | Blend | 142 | 480 | 0.032321 | 0.002859 | +0.004124 [+0.001873, +0.006673] |
| F455 | Shift | 38 | 383 | 0.028201 | 0.002638 | +0.000004 [−0.002152, +0.002308] |
| F455 | Literal | 195 | 527 | 0.035865 | 0.001844 | +0.007668 [+0.004464, +0.011006] |
| F455 | Singles | 144 | 478 | 0.031788 | 0.002829 | +0.003591 [+0.001446, +0.006052] |
| F455 | Pairs | 133 | 475 | 0.031907 | 0.002735 | +0.003710 [+0.001608, +0.006001] |
| F455 | Count | 129 | 465 | 0.031612 | 0.002343 | +0.003415 [+0.001291, +0.005890] |

### Most recent four chunks

Restrict to records in the last 1,536 arrived positions
and keep the same missing-bank partners. These smaller
groups show less consistent forecast effects. On F455
at full size, Blend increased correct selections by one
but decreased mean present savings.

| Panel | Chunks | Arm | Histories | Finalists | Chosen | Present savings | Missing savings |
|---|---:|---|---:|---:|---:|---:|---:|
| F460 | 64 | Even | 112 | 43 | 39 | 0.029851 | 0.003169 |
| F460 | 64 | Blend | 112 | 46 | 40 | 0.030664 | 0.001907 |
| F460 | 64 | Shift | 112 | 36 | 32 | 0.025621 | 0.000858 |
| F460 | 56 | Even | 105 | 30 | 29 | 0.034242 | -0.000963 |
| F460 | 56 | Blend | 105 | 34 | 32 | 0.029353 | -0.000162 |
| F460 | 56 | Shift | 105 | 29 | 29 | 0.034459 | -0.000866 |
| F455 | 64 | Even | 87 | 39 | 35 | 0.028724 | 0.003143 |
| F455 | 64 | Blend | 87 | 40 | 36 | 0.027335 | 0.002503 |
| F455 | 64 | Shift | 87 | 36 | 35 | 0.031668 | 0.000474 |
| F455 | 56 | Even | 82 | 26 | 23 | 0.024176 | 0.000121 |
| F455 | 56 | Blend | 82 | 32 | 29 | 0.024551 | 0.003995 |
| F455 | 56 | Shift | 82 | 23 | 19 | 0.019669 | -0.000523 |

## What information changes the second choice?

Start from [F467](../00467-subword-depthbudget/README.md)'s
flat beam. Each bank contains older 128-subword passages.
The search sees only 96 subwords following a hidden gap
of 96. It scores 192 records and uses the sum of two unit
keys per record. Among the best 16, keep the original
first choice for every arm. The other 15 form the pool
for the second reader check. All methods have access to
the same pool and price exactly two passages.

The literal score uses [F360](../00360-subword-longrecall/README.md)'s
single subword IDs and ordered adjacent pairs. Each event
must contain at least one ASCII letter. Sum the weights
of all distinct events shared by the query and candidate.
At each snapshot the weight is log₂((N+1)/(df+1)), where
df counts the N arrived records containing that event.
Never count an event twice within the same record. No
locations or posting lists are stored by the literal method.

Rank 1 means no candidate in the pool has a strictly
higher literal score. Ties get the same literal rank.
Use the original key order to break any remaining ties.

| Policy | Selection for the second place |
|---|---|
| Even | Keep the original runner-up. |
| Blend | Minimize the sum of key rank and literal rank. |
| Shift | Same as Blend after rotating literal scores among the 15 by 1–14 places. |
| Literal | Take the highest literal score alone. |
| Singles | As Blend, count only weighted single IDs. |
| Pairs | As Blend, count only weighted ordered adjacent pairs. |
| Count | As Blend, count each distinct event equally. |

Shift uses offset one plus the sum of query IDs modulo
14. Each candidate gets a different candidate's score
from the same pool. This preserves the score distribution.
The same literal features are computed for every method,
including the original Even control.

Use the frozen F258 reader to predict the observed
query from the last 64 IDs of each finalist. Select
the cheaper candidate and reuse the original acceptance
rule. These choices precede the release of correct
addresses and answers. The retrieved view then sees
all 128 selected subwords before the observed query.
Its starting weight in the mixture is 75% if accepted
and 6.25% otherwise. Recent receives the rest. Update
the two mixture weights as each actual answer arrives.
The score measures savings over Recent alone on the
next 32 subwords. No training or recalibration.

## Extra work and space

The deployed beam has the same dot and reader budgets
as F467. At 56 and 64 chunks it scores 1,184 and 1,214
vectors per query respectively. It prices two passages
and spends 1,302 logical reader positions. Here we replay
the archived 192 visited records and perform the final
key scoring and sorting once, taking 16 results instead
of two. Only qualification also reruns the tree descent.
All policies share the same beam and diagnostics.

At append time, read each 128-ID record once. Check 128
single IDs and 127 adjacent pairs. Increment one count
per distinct eligible event. At each stop the table
below reports cumulative updates and stored distinct
keys by type. An exact packed representation at these
sizes would need two 32-bit fields per key, 10,000
letter flags and two 64-bit counters. The rightmost
column measures Python dictionary storage, distinct
integer objects, flags and counters with `sys.getsizeof`.
It excludes the small wrapper, allocator overhead and
temporary arrays. The packed count is a space estimate.

| Panel | Chunks | Bank | Updates | Single IDs | Ordered pairs | Packed MiB | In use MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| F460 | 64 | 0 | 4,328,711 | 8,436 | 217,505 | 1.73 | 16.11 |
| F460 | 64 | 1 | 4,328,588 | 8,431 | 217,200 | 1.73 | 16.10 |
| F460 | 56 | 0 | 3,788,163 | 8,328 | 202,350 | 1.62 | 15.69 |
| F460 | 56 | 1 | 3,787,021 | 8,328 | 202,284 | 1.62 | 15.69 |
| F455 | 64 | 0 | 4,328,547 | 8,431 | 216,490 | 1.73 | 16.08 |
| F455 | 64 | 1 | 4,328,311 | 8,435 | 216,749 | 1.73 | 16.09 |
| F455 | 56 | 0 | 3,788,532 | 8,307 | 201,409 | 1.61 | 15.67 |
| F455 | 56 | 1 | 3,787,554 | 8,316 | 201,310 | 1.61 | 15.67 |

Even alone needs none of this additional state. For the
matched comparison compute all features once per query
on each bank. At deployment each literal policy would
have to read the same 15 candidate records. That is
1,920 extra stored IDs, or 3,840 bytes, plus access to
the observed 96 IDs. Examine up to 191 events in the
query and 255 in each candidate. Look up a weight for
each distinct eligible query event. The membership
column sums the smaller of the two set sizes across
the 15 intersections. It bounds iterations over set
members. Hash collisions can increase low-level work.

| Panel | Chunks | Paid queries | Extra IDs | Query events | Candidate events | Shared singles | Shared pairs | Membership bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F460 | 64 | 4,096 | 7,864,320 | 533,847 | 10,495,993 | 821,723 | 309,575 | 8,003,551 |
| F460 | 56 | 4,096 | 7,864,320 | 533,847 | 10,505,683 | 817,423 | 305,585 | 8,003,932 |
| F455 | 64 | 3,072 | 5,898,240 | 400,639 | 7,882,446 | 617,341 | 231,413 | 6,006,642 |
| F455 | 56 | 3,072 | 5,898,240 | 400,639 | 7,890,153 | 613,924 | 227,951 | 6,006,640 |

Paid queries include all missing and pending cases,
256 padding copies per F460 stop and 280 per F455 stop.
The totals charge the original order. Reversal changes
which histories supply copies, so their event counts
can differ. The audit reconstructs the paid forward
counts independently. Only real eligible pairs enter
the savings and coverage estimates.

For a batch, the 16 addresses, three literal scores and
two event counts per candidate, and 16 set sizes need
516 bytes per query, including diagnostics. The rank
calculation compares 15 by 15 scores, with a 225-byte
temporary Boolean matrix per query. In addition keep
the current query and candidate event sets, at most 191
and 255 items, up to 191 query weights and the current
intersection. The implementation processes one
candidate's literal evidence at a time. Sorted frequency
exports and ownership checks are offline verification
work. These figures describe data structures and leave
out interpreter scratch and heap overhead.

With expected constant-time dictionary operations and
fixed record, shortlist and beam lengths, literal work
adds a bounded cost per append and lookup. Distinct
events take O(N) space in the worst stream of N records.
The overall algorithm stays inside the capped index's
O(N log N) total work under those assumptions. The
additional CPU cost is measurable.

### CPU measurements

We measured one forward pass per bank on a single
AMD EPYC 7702P thread on a shared host. Extension shows seconds to process
the first 56 chunks or add the final eight for each bank.
Sort includes key scoring and choosing the top 16 from
the visited addresses in both banks. Lookup computes
the literal features. Blend times the final choice alone.

| Panel | Chunks | Extend seconds, banks 0 / 1 | Sort s | Lookup s | Blend ms | Lookup ms/query |
|---|---:|---:|---:|---:|---:|---:|
| F460 | 64 | 0.284 / 0.278 | 0.293 | 4.490 | 3.085 | 1.096 |
| F460 | 56 | 1.858 / 1.887 | 0.289 | 4.441 | 3.124 | 1.084 |
| F455 | 64 | 0.289 / 0.282 | 0.225 | 3.344 | 2.365 | 1.089 |
| F455 | 56 | 1.959 / 1.902 | 0.222 | 3.384 | 2.355 | 1.101 |

The Python lexical pass added 1.08–1.10 ms per query.
As a scale reference, F467's entire search for Even
took roughly .35 ms per query on the same processor.
An optimized lookup would matter for throughput.
These are separate measurements. No GPU speed claim.

## Controls and reproduction

The five tests include constructed ID counts, repeated
events, ordering, ties, shifted assignment and the entire
paired scoring procedure through an independent CPU
check on synthetic forecasts. Qualification reproduced
every F467 Even trace, visit, finalist, price, forecast
and paired outcome on both panels at both boundaries.
The supplied-source pilot cost 2.417220 bits compared
with 2.529621 for Recent and 2.654560 for rotated records.
Changing later answers left the first prediction unchanged.

Use [the Makefile](Makefile), an RTX 4090, a fresh
`OUT` and the F467 archives and their verified dependencies
in `DATA`. Run `make test preflight`, inspect the gates
and run `make run verify`. Fresh replay reverses queries
and changes duplicated rows. The CPU audit independently
rebuilds the event sets and prefix counts, verifies key
order and literal ranks, checks original work including
padded rows, reconstructs observed prices and mixtures,
and checks each interval and decision. No closed exam.

## Next test

Confirm Literal on a separate open panel against
Even, Blend and a matched wrong-assignment version
of Literal itself. Keep the missing-source requirement.
Try a second literal choice based on single subword
IDs alone, with and without weighting. A direct table
for 10,000 IDs could replace the current dictionary.
At these sizes counts fit in 20,000 bytes using two
bytes per ID. Distinguish this reduction in lookup
metadata from shrinking the stored passages, which
the reader still needs to access. [F471](../00471-subword-tags/README.md)
found that a small number of rare IDs preserved lookup
on a different task. Test whether the literal vote
here can rely on such small addresses too.
