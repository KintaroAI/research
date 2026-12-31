# F566 · Broader lexical search at a fixed posting budget

[Plan](../tasks/00554-recsa-spread.md) · [Checks](../tasks/00554-recsa-spread.json)
· [Runner](../dev/recsa_spread.py) · [Search](../dev/recsa_spread_search.py)
· [Prediction](../dev/recsa_spread_read.py) · [Statistics](../dev/recsa_spread_stats.py)
· [Tests](../dev/test_recsa_spread.py) · [CPU replay](../dev/audit566.py)
· [CPU retrieval](../dev/audit566_search.py) · [CPU inference checks](../dev/audit566_stats.py)
· Source `efb6d6fd` · Tag `exp/00566`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00566/001_spread/verified.json)

**At equal posting visits, searching more clues lost sources and
hurt prediction. Fair16 failed the primary test and cleared only
one of the two full single-index comparisons.** Keep Sample or
Mix when imposing this visit limit.

The eight-clue Sample search reached **1,870** true sources by
lexical lookup. Spreading its visits across up to 16 clues
increased the number of sources sharing a selected clue from
2,041 to 3,465. The shorter lists actually reached only
**1,517**. At 32 clues, 4,991 sources shared a clue and only
**1,140** were reached.

After mixing in the same tree, Fair16 put **142 fewer** sources
in the two reader slots than Sample [108, 177 fewer]. It gave up
**.001397** balanced bits per subword [.000880, .001906].
The decline appeared in both cohorts. It also lost 129 pairs
and .001480 balanced bits against Mix. Missing-source safeguards,
the comparison to displaced nominations and the read budget
all passed. Fair16 beat the full tree. Against full lexical search
it gained 127 pairs yet failed the forecast thresholds. Estimated
balanced savings fell by .000787, with an interval spanning zero.

Sampling affected **which arrivals** reached the reader. Among
earlier and later questions, First16 reached 998 and 495 sources
through postings. Fair16 reached 752 and 765. Their pooled
forecast difference was small and uncertain.

Spending more of the same maximum budget helped. AllFair16
reached 2,008 sources, put 2,162 in the final pair and saved
.022116 balanced bits over Recent. It used 108.12 posting visits
and 98.42 lexical record reads on average, against 65.41 and 61.52
for Sample. Wide retained the highest average savings at .023860
and used both full searches. For the next test, keep the depth
of the rarest lists and try directing visits to repeated words
or combinations of words that identify specific passages.
[F571](../00571-recsa-pairclue/README.md) tests unordered pairs.

## Allocation and controls

Use [F561](../00561-recsa-doublebank/README.md)'s two banks of
98,304 passages. Each contains 49,152 records from F478 followed
by 49,152 from F542. These are the earlier and later cohorts.
Store 128 subwords. Skip 96, observe 96 and forecast 32.
Resumption time is supplied. The reader observes the previous
true targets after each prediction. Run the same 6,144 questions
against each bank. One bank has the source and the other lacks
it. Other passages differ too. All labels remain with the
evaluator.

A clue is a distinct subword or adjacent pair containing a
letter. Order the clues in the observed question from lowest
positive document frequency to highest, breaking ties by term
ID. The per-question budget B is the sum of the first eight
such frequencies, each capped at 16. This is the exact number
of addresses visited by F561's Mix and Sample, computed before
reading any posting.

* **Mix** takes the earliest 16 records per clue. **Sample**
  retains the lowest 16 random priorities for each clue. Both
  use up to eight clues. Reuse F561's independent record draws,
  shared between clues, seed [5611, bank].
* **First16** and **Fair16** pass through the first 16 clues
  in rounds, taking one more posting when available and
  stopping at B. First uses arrival order. Fair uses ascending
  priority. **First32** and **Fair32** use the same method with
  up to 32 clues. Allow eight rounds for 16 clues or four for
  32. If too few eligible clues remain, finish within the
  original eight lists up to 16 entries each.
* **All16** and **AllFair16** use all available postings through
  eight rounds. **All32** and **AllFair32** use four rounds.
  They have the same cap of 128 visits and can spend more
  visits than B. **Shift** rotates Fair16's lexical nominations
  by 1,536 within each cohort and bank before alternating.

Score reached records by summed inverse-frequency weights of
all matching clues. Add early unused addresses as needed to
reach 16 unique records before lexical ranking. Keep the best
16, resolving ties by smaller address. Alternate these with
the same 16 narrow tree nominations, tree first. Skip duplicate
addresses. Score 16 finalists with frozen [F548](../00548-recsa-admitted/README.md)
Found at step 3,072 and read two with [F546](../00546-recsa-sharedprice/README.md)
Shared. Ties preserve finalist order. Only the lexical proposals
change in Shift. The real question is always used to rank and read.

Full single-index controls Even and RareKeys use F561's
1,470-score tree or the first 16 addresses from each of up to
16 clues. Wide alternates those two full lists. All controls
use the same Found and Shared models.

## Decisions

Compare Fair16 against both Sample and Mix. Require at least
120 new sources by net count among 16, 60 among two, .0015
more bits saved per present subword and .00075 balanced, with
positive lower bounds for all four. Allow at most .001 missing
deterioration with a lower bound above −.002 and up to two
percentage points more missing continuations harmed. Require
a positive balanced lower bound over Shift and positive point
gains over Sample in both cohorts. Match every trial's posting
count and allow up to 10% more lexical record scans in total
than Sample. Report the four gains and missing safeguards
separately against both full single searches.

## Source retrieval and forecasts

Each policy faces 6,144 present and 6,144 missing questions.
Columns 16, First and Two count questions where the source
reached the shortlist, ranked first or entered the pair.
Positive savings mean fewer bits per predicted subword than
Recent, which costs 2.412449. Balanced weights present and
missing equally. Harm counts missing questions where the 32
predictions cost more than Recent. Lost sums that extra cost
in bits. Worst is the largest such loss.

| Policy | 16 | First | Two | Present | Missing | Balanced | Harm | Lost | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sample | 2,510 | 1,850 | 2,130 | 0.036581 | 0.006022 | 0.021302 | 4,064 | 1,530.5 | 1.9 |
| Mix | 2,501 | 1,847 | 2,117 | 0.036552 | 0.006217 | 0.021384 | 4,051 | 1,531.3 | 1.9 |
| Fair16 | 2,325 | 1,736 | 1,988 | 0.033806 | 0.006002 | 0.019904 | 4,046 | 1,508.5 | 1.9 |
| First16 | 2,295 | 1,737 | 1,978 | 0.033861 | 0.006027 | 0.019944 | 4,055 | 1,531.7 | 1.9 |
| Fair32 | 2,121 | 1,622 | 1,838 | 0.030598 | 0.005747 | 0.018172 | 4,053 | 1,495.5 | 1.9 |
| First32 | 2,086 | 1,602 | 1,806 | 0.031119 | 0.005538 | 0.018328 | 4,077 | 1,517.9 | 1.9 |
| AllFair16 | 2,532 | 1,881 | 2,162 | 0.037378 | 0.006854 | 0.022116 | 4,018 | 1,509.2 | 1.9 |
| All16 | 2,531 | 1,877 | 2,142 | 0.037234 | 0.006386 | 0.021810 | 4,049 | 1,527.9 | 1.9 |
| AllFair32 | 2,319 | 1,740 | 1,985 | 0.033714 | 0.006214 | 0.019964 | 4,030 | 1,507.7 | 1.9 |
| All32 | 2,292 | 1,744 | 1,973 | 0.034203 | 0.005933 | 0.020068 | 4,052 | 1,525.7 | 1.9 |
| Shift | 1,356 | 1,093 | 1,232 | 0.021152 | 0.005329 | 0.013241 | 4,094 | 1,457.7 | 2.0 |
| Even | 2,017 | 1,480 | 1,691 | 0.027538 | 0.006137 | 0.016838 | 4,032 | 1,475.1 | 2.0 |
| RareKeys | 2,112 | 1,646 | 1,861 | 0.034729 | 0.006654 | 0.020692 | 4,049 | 1,380.2 | 1.9 |
| Wide | 2,927 | 2,101 | 2,441 | 0.041050 | 0.006671 | 0.023860 | 3,985 | 1,538.4 | 1.9 |

### By arrival cohort

Each cohort contributes 3,072 pairs of trials. The two cohorts
differ in questions, stories and distractors. Compare the same
questions under different rules to isolate policy effects.

| Policy | Earlier 16 / two | Earlier present | Earlier missing | Earlier balanced | Later 16 / two | Later present | Later missing | Later balanced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sample | 1,255 / 1,068 | 0.036304 | 0.006240 | 0.021272 | 1,255 / 1,062 | 0.036859 | 0.005803 | 0.021331 |
| Mix | 1,289 / 1,088 | 0.037340 | 0.006321 | 0.021831 | 1,212 / 1,029 | 0.035763 | 0.006112 | 0.020938 |
| Fair16 | 1,165 / 1,009 | 0.033228 | 0.006291 | 0.019760 | 1,160 / 979 | 0.034384 | 0.005714 | 0.020049 |
| First16 | 1,301 / 1,112 | 0.037368 | 0.006287 | 0.021827 | 994 / 866 | 0.030353 | 0.005768 | 0.018061 |
| Fair32 | 1,067 / 932 | 0.029648 | 0.006009 | 0.017828 | 1,054 / 906 | 0.031548 | 0.005485 | 0.018517 |
| First32 | 1,190 / 1,023 | 0.034454 | 0.005806 | 0.020130 | 896 / 783 | 0.027784 | 0.005269 | 0.016527 |
| AllFair16 | 1,264 / 1,087 | 0.036819 | 0.006986 | 0.021903 | 1,268 / 1,075 | 0.037936 | 0.006722 | 0.022329 |
| All16 | 1,406 / 1,179 | 0.040495 | 0.006349 | 0.023422 | 1,125 / 963 | 0.033973 | 0.006422 | 0.020197 |
| AllFair32 | 1,165 / 1,006 | 0.033587 | 0.006351 | 0.019969 | 1,154 / 979 | 0.033842 | 0.006077 | 0.019959 |
| All32 | 1,306 / 1,113 | 0.037665 | 0.005974 | 0.021820 | 986 / 860 | 0.030740 | 0.005891 | 0.018315 |
| Shift | 686 / 627 | 0.020653 | 0.005400 | 0.013027 | 670 / 605 | 0.021651 | 0.005258 | 0.013455 |
| Even | 1,001 / 848 | 0.026940 | 0.006428 | 0.016684 | 1,016 / 843 | 0.028137 | 0.005846 | 0.016991 |
| RareKeys | 1,220 / 1,065 | 0.039478 | 0.007002 | 0.023240 | 892 / 796 | 0.029980 | 0.006306 | 0.018143 |
| Wide | 1,554 / 1,295 | 0.042957 | 0.006782 | 0.024869 | 1,373 / 1,146 | 0.039143 | 0.006560 | 0.022851 |

### Fair16 minus each comparison

The 95% percentile intervals use 5,000 paired draws. Each
draw samples 12 groups of 128 within each of four chronological
shards, seed 5612. Both trials of each question and all methods
stay together. Count intervals round to questions. Extra harm
is the change in missing harm in percentage points.

| Cohort | Subtract | In 16 | In two | Present | Balanced | Missing | Extra harm |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled | Sample | −185 [−223, −147] | −142 [−177, −108] | −0.002775 [−0.003703, −0.001758] | −0.001397 [−0.001906, −0.000880] | −0.000020 [−0.000496, 0.000425] | −0.29 |
| Pooled | Mix | −176 [−215, −138] | −129 [−166, −93] | −0.002746 [−0.003689, −0.001704] | −0.001480 [−0.002003, −0.000915] | −0.000214 [−0.000724, 0.000293] | −0.08 |
| Pooled | First16 | 30 [−18, 78] | 10 [−31, 51] | −0.000055 [−0.001222, 0.001089] | −0.000040 [−0.000594, 0.000530] | −0.000025 [−0.000617, 0.000610] | −0.15 |
| Pooled | Fair32 | 204 [179, 230] | 150 [127, 173] | 0.003208 [0.002257, 0.004234] | 0.001732 [0.001180, 0.002287] | 0.000255 [−0.000091, 0.000586] | −0.11 |
| Pooled | First32 | 239 [193, 287] | 182 [134, 229] | 0.002687 [0.001314, 0.004098] | 0.001576 [0.000802, 0.002367] | 0.000465 [−0.000060, 0.001029] | −0.50 |
| Pooled | AllFair16 | −207 [−240, −174] | −174 [−202, −146] | −0.003572 [−0.004573, −0.002595] | −0.002212 [−0.002768, −0.001657] | −0.000852 [−0.001280, −0.000434] | 0.46 |
| Pooled | All16 | −206 [−249, −162] | −154 [−193, −114] | −0.003428 [−0.004619, −0.002284] | −0.001906 [−0.002523, −0.001307] | −0.000383 [−0.000993, 0.000243] | −0.05 |
| Pooled | AllFair32 | 6 [−23, 36] | 3 [−20, 26] | 0.000092 [−0.000774, 0.000954] | −0.000060 [−0.000531, 0.000419] | −0.000212 [−0.000591, 0.000148] | 0.26 |
| Pooled | All32 | 33 [−10, 78] | 15 [−25, 56] | −0.000396 [−0.001640, 0.000915] | −0.000163 [−0.000838, 0.000536] | 0.000070 [−0.000544, 0.000742] | −0.10 |
| Pooled | Shift | 969 [924, 1,014] | 756 [713, 799] | 0.012654 [0.011091, 0.014241] | 0.006663 [0.005739, 0.007594] | 0.000673 [−0.000011, 0.001384] | −0.78 |
| Pooled | Even | 308 [244, 371] | 297 [243, 350] | 0.006268 [0.004345, 0.008296] | 0.003067 [0.001957, 0.004203] | −0.000135 [−0.000961, 0.000663] | 0.23 |
| Pooled | RareKeys | 213 [149, 280] | 127 [72, 185] | −0.000923 [−0.002967, 0.001087] | −0.000787 [−0.002004, 0.000384] | −0.000652 [−0.001631, 0.000255] | −0.05 |
| Pooled | Wide | −602 [−658, −543] | −453 [−505, −400] | −0.007244 [−0.008614, −0.005891] | −0.003956 [−0.004752, −0.003181] | −0.000669 [−0.001403, 0.000063] | 0.99 |
| Earlier | Sample | −90 [−114, −67] | −59 [−85, −34] | −0.003075 [−0.004558, −0.001440] | −0.001513 [−0.002315, −0.000661] | 0.000050 [−0.000682, 0.000684] | −0.39 |
| Earlier | Mix | −124 [−154, −96] | −79 [−108, −50] | −0.004112 [−0.005581, −0.002430] | −0.002071 [−0.002880, −0.001148] | −0.000031 [−0.000795, 0.000733] | −0.26 |
| Earlier | Even | 164 [127, 203] | 161 [126, 198] | 0.006289 [0.003453, 0.009343] | 0.003076 [0.001432, 0.004915] | −0.000137 [−0.001421, 0.001116] | 0.98 |
| Earlier | RareKeys | −55 [−105, −1] | −56 [−97, −12] | −0.006250 [−0.009313, −0.003265] | −0.003481 [−0.005365, −0.001724] | −0.000712 [−0.002279, 0.000709] | −0.49 |
| Earlier | Wide | −389 [−431, −345] | −286 [−328, −242] | −0.009728 [−0.011858, −0.007608] | −0.005110 [−0.006298, −0.003934] | −0.000492 [−0.001594, 0.000671] | 1.07 |
| Later | Sample | −95 [−125, −66] | −83 [−107, −60] | −0.002475 [−0.003576, −0.001377] | −0.001282 [−0.001907, −0.000688] | −0.000089 [−0.000721, 0.000527] | −0.20 |
| Later | Mix | −52 [−79, −25] | −50 [−72, −27] | −0.001380 [−0.002549, −0.000083] | −0.000889 [−0.001551, −0.000235] | −0.000398 [−0.001075, 0.000264] | 0.10 |
| Later | Even | 144 [92, 195] | 136 [95, 176] | 0.006247 [0.003703, 0.008808] | 0.003057 [0.001643, 0.004484] | −0.000132 [−0.001119, 0.000871] | −0.52 |
| Later | RareKeys | 268 [228, 307] | 183 [147, 220] | 0.004404 [0.001945, 0.007126] | 0.001906 [0.000438, 0.003483] | −0.000593 [−0.001782, 0.000604] | 0.39 |
| Later | Wide | −213 [−252, −174] | −167 [−199, −136] | −0.004759 [−0.006385, −0.003125] | −0.002802 [−0.003791, −0.001848] | −0.000846 [−0.001757, 0.000046] | 0.91 |

## Reach before lexical ranking

Before counts questions where a selected clue with at least one
allocated address appears in the source. After requires the
source among actual posting visits. This counts lexical access
before any fallback or scoring. The tree may also propose that
source.

| Rule | All before / after | Earlier before / after | Later before / after |
|---|---:|---:|---:|
| Sample | 2,041 / 1,870 | 1,014 / 924 | 1,027 / 946 |
| Mix | 2,041 / 1,850 | 1,014 / 987 | 1,027 / 863 |
| Fair16 | 3,465 / 1,517 | 1,738 / 752 | 1,727 / 765 |
| First16 | 3,465 / 1,493 | 1,738 / 998 | 1,727 / 495 |
| Fair32 | 4,991 / 1,140 | 2,509 / 565 | 2,482 / 575 |
| First32 | 4,991 / 1,108 | 2,509 / 783 | 2,482 / 325 |
| AllFair16 | 3,472 / 2,008 | 1,740 / 992 | 1,732 / 1,016 |
| All16 | 3,472 / 1,985 | 1,740 / 1,245 | 1,732 / 740 |
| AllFair32 | 5,102 / 1,570 | 2,557 / 771 | 2,545 / 799 |
| All32 | 5,102 / 1,546 | 2,557 / 1,038 | 2,545 / 508 |

## Work and storage

Visits count posting addresses. Reads count distinct 128-ID
records scanned for lexical scoring, including fallback records.
Fallback counts their total across all trials. Events count
distinct clues per scanned record, summed across records.
Matches count shared clues. Means use all 12,288 trials.
Shift costs as much as Fair16 for lexical search. Wide uses
RareKeys and the full tree.

| Rule | Mean clues | Visits mean / max | Reads mean / max | Fallback | Mean events | Mean matches |
|---|---:|---:|---:|---:|---:|---:|
| Sample | 8.00 | 65.41 / 128 | 61.52 / 128 | 977 | 10,670.98 | 1,249.88 |
| Mix | 8.00 | 65.41 / 128 | 61.51 / 128 | 977 | 10,667.25 | 1,249.49 |
| Fair16 | 15.96 | 65.41 / 128 | 60.06 / 128 | 935 | 10,425.37 | 1,199.92 |
| First16 | 15.96 | 65.41 / 128 | 60.05 / 128 | 904 | 10,415.89 | 1,200.55 |
| Fair32 | 30.83 | 65.41 / 128 | 57.59 / 122 | 918 | 9,991.41 | 1,117.99 |
| First32 | 30.83 | 65.41 / 128 | 57.62 / 120 | 898 | 10,004.20 | 1,120.58 |
| AllFair16 | 16.00 | 108.12 / 128 | 98.42 / 128 | 0 | 17,088.44 | 1,934.56 |
| All16 | 16.00 | 108.12 / 128 | 98.41 / 128 | 0 | 17,079.26 | 1,935.10 |
| AllFair32 | 32.00 | 122.93 / 128 | 107.01 / 126 | 0 | 18,584.77 | 2,030.91 |
| All32 | 32.00 | 122.93 / 128 | 107.00 / 125 | 0 | 18,578.64 | 2,034.91 |
| RareKeys | 16.00 | 187.58 / 256 | 169.86 / 256 | 0 | 29,479.70 | 3,334.95 |

Every matched allocation used the same number of visits as
Sample on every trial. Fair16 read 97.63% as many distinct
records as Sample. Neither the 16-clue nor the 32-clue rule
needed visits beyond the initial round limit.
The offline comparison shared 3,147,589 distinct trial-record
scans across the new rules. It computed 43,262 distinct views
of records under the same question, padded to 43,296, out
of 221,184 nominal views. Five archived controls reused
their original readings.

| Per bank | First | Second |
|---|---:|---:|
| Distinct clues | 465,143 | 465,231 |
| Posting links | 2,009,573 | 2,010,107 |
| Frequency updates | 17,196,693 | 17,196,255 |
| Sample replacements | 1,222,004 | 1,223,812 |
| Packed table estimate in bytes | 13,620,012 | 13,623,204 |
| Additional priority bytes | 786,432 | 786,432 |

Each new search retains F561's narrow beam of 29 with 642
internal vector scores and 87 leaf scores. Its index includes
16,776,960 bytes of 128-dimensional FP16 summaries and 393,216
bytes of ordering addresses per bank. The original records and
their folded keys each take 24 MiB per bank. Both stored halves
take another 48 MiB. All compared policies operate on this fixed
capacity. Single-index controls can omit the other index.

The lexical storage figures estimate packed 32-bit term IDs,
counts, offsets and addresses. They exclude lookup structure,
allocator overhead and spare capacity. Fair adds eight bytes
per record for priority. This implementation orders sampled
lists by priority once at build time, sorting at most 16
entries per clue. Each insertion may replace the highest
retained priority. Offline evaluation also rebuilt F561's
latest-address lists solely to check the earlier history.
A deployed Fair policy needs only its sampled lists.

In addition to lexical scans, Found uses 16 raw records, 16
folded keys and their 32 half vectors, then 16 calls to a
705-parameter comparator. Shared uses 637 hidden positions
and 352 vocabulary projections. These workload figures make
no statement about wall-clock latency.

## Checks and limits

Use the [Makefile](Makefile) with a fresh `OUT`, pinned archives
under `DATA` and a 4090. Run `make test preflight`, check and
admit, then `make run verify`. Qualification recovered F561's
posting lists, work counts, rankings and Shared prices on 128
trials across both banks and cohorts. It checked mutated
futures, swapped pair order, quotas, synthetic lists and paired
decision boundaries. Supplying the real passage saved .103163
bits on 256 F542 pilots versus −.120481 after rotation.

We repeated the checks on 101,888 distinct canonical documents,
source availability and exact training and validation windows.
No record contained a full question or a complete target span.
These are the same open stories used to develop the hypothesis.
Some distractors occurred in earlier research, including 7,477
from F342. Only one set of record priorities was tested. The
closed exam stayed sealed.

Fresh execution reproduced the complete traces. The CPU audit
reconstructed list membership and nomination from uncapped
histories, recalculated ranking scores and forecast probabilities
from saved prices, and checked workload counts, intervals and
decisions. Both development suites passed.
