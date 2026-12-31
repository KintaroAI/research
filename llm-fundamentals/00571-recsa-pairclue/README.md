# F571 · Unordered pairs at the original posting budget

[Plan](../tasks/00559-recsa-pairclue.md) · [Checks](../tasks/00559-recsa-pairclue.json)
· [Runner](../dev/recsa_pairclue.py) · [Posting search](../dev/recsa_pairclue_search.py)
· [Reading](../dev/recsa_pairclue_read.py) · [Statistics](../dev/recsa_pairclue_stats.py)
· [Tests](../dev/test_recsa_pairclue.py) · [CPU audit](../dev/audit571.py)
· [CPU index](../dev/audit571_search.py) · [CPU decisions](../dev/audit571_stats.py)
· Source `6adc871a` · Tag `exp/00571`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00571/001_pairclue/verified.json)

**Half passed both pooled tests.** Reserving at most half the
posting visits for unordered subword pairs, then spending the
rest on the original lexical search, put the source in the
reader's two slots **2,260 times in 6,144**. Sample found 2,130
and Mix found 2,117. The same tree, comparator and reader were
used throughout.

Against Sample, Half gained **130** correct pairs [91, 167] and
**.001231** balanced bits per predicted subword [.000655, .001839].
Both cohorts improved. Against Mix it gained **143** correct pairs
and **.001148** balanced bits [.000557, .001773]. The missing-source
safeguards passed. In absolute terms, 4,022 of 6,144 missing
questions still lost probability relative to Recent, despite a
positive mean gain of .006447 bits.

Combining the two kinds of clues mattered. Pair visits alone
reached 1,407 sources under Half, then Sample visits added 783.
Giving pairs first claim on the whole budget reached 1,654,
yet left room for just 91 more sources. Substituting single tags
lost 212 final hits and .002171 balanced bits. Displacing only
the pair requests lost 275 hits and .002948 balanced bits.

Half beat both full single-index controls on the pooled panel.
The earlier cohort's forecast advantage over full lexical search
remained uncertain. Wide, which runs both full searches, still
saved .001328 more balanced bits than Half.

**The same 65.41 average posting visits required extra work
and storage.** Half scanned 59.71 raw records on average, down
from 61.52 for Sample. But its 120 extra pair requests required
996.48 column comparisons per query on average. The pair index
added about 22.28 MB per bank. A useful next step is to process
pairs in rarity order and stop probing when the selected lists
cannot change, then check exact agreement and actual traffic.

## The index and its controls

Repeat [F561](../00561-recsa-doublebank/README.md) with both banks
of 98,304 stored records. Query the same 6,144 stories after
appending F542 to F478. Each source occurs in exactly one bank.
The other bank lacks the source. Other passages differ too.
Store 128 subwords, skip 96, observe 96 and predict 32, revealing
each outcome in turn. The reader knows the resumption point.
It receives no address or source label.

A tag is one distinct letter-bearing subword. Keep the eight
rarest tags per record and 16 per question. Sort by document
frequency in [F471](../00471-subword-tags/README.md)'s first
65,536 training blocks of 64, then by smaller ID. Put each
record under all unordered pairs of its saved tags, at most
28 entries. Use [F481](../00481-subword-pairpost/README.md)'s
sparse row directory. For each query pair, read the row for
the smaller tag, then binary-search the sorted second tags.

Rank matching lists by descending sum of the two tag weights,
then shorter list, then smaller pair. A tag's weight is the
natural logarithm of 65,537 divided by one plus its training
block count, with that division inside the logarithm. Address
order follows arrival. For the last partial list take the
midpoints of equally sized subdivisions.

Hold posting visits to the actual F561 Sample budget B on
each question. F561 uses the eight rarest subwords or adjacent
pairs from the question, by positive document frequency in
the bank then by clue ID. Each list contributes its size up to
16. Mix uses the earliest addresses. Sample uses the same random
record priorities as F561, retaining the lowest 16 per list.
Take the lists in rarity order, and each list in priority order
when using fewer visits.

* **Half** uses at most half of B for unordered pairs, rounded
  down. Spend the rest on Sample.
* **Fill** uses up to B for pairs, then Sample for the balance.
  **Pair** stops after the pair portion of Fill.
* **Tags** uses Half's rule with individual tags in training
  rarity order, using the same 16 query tags and same eight
  stored per record.
* **Shift** rotates only Half's pair requests by 1,536 questions
  within each cohort and bank. The actual question still
  supplies B, all Sample nominations, scoring and prediction.

Count duplicates before enforcing B. Then deduplicate. Add
earliest unused addresses until 16 distinct records are
available. Score by the same full weighted lexical overlap as
F561. Take the best 16, resolving ties by smaller address.
Alternate with the same 16 narrow tree proposals, tree first,
skipping repeated addresses until there are 16 candidates.
Score these with [F548](../00548-recsa-admitted/README.md)
Found at step 3,072. Preserve candidate order for score ties.
Read two using [F546](../00546-recsa-sharedprice/README.md)
Shared. All models stay frozen.

Even keeps the full tree alone. RareKeys uses just the first
16 postings of up to 16 lexical clues. Wide combines those two
full proposals. Each control uses the same Found and Shared.

## Decision

Require Half to beat both Mix and Sample by at least 120 sources
among the 16, 60 among the two, .0015 bits per present subword
and .00075 balanced, all with positive lower bounds. Allow up
to .001 worse on missing with a lower bound above −.002, and
at most two additional percentage points of harmed missing
questions. Require a positive balanced lower bound over Shift
and positive balanced points over Sample for both cohorts.
Allow up to 110% of Sample's lexical scans. Separately compare
the four gains and missing safeguards against both Even and
RareKeys. A point miss fails. An interval miss alone leaves
the result inconclusive.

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
| Half | 2,662 | 1,969 | 2,260 | 0.038618 | 0.006447 | 0.022533 | 4,022 | 1,522.9 | 1.9 |
| Tags | 2,413 | 1,782 | 2,048 | 0.034653 | 0.006071 | 0.020362 | 4,046 | 1,521.4 | 1.9 |
| Fill | 2,419 | 1,831 | 2,088 | 0.035367 | 0.006491 | 0.020929 | 4,025 | 1,493.4 | 2.0 |
| Pair | 2,381 | 1,815 | 2,061 | 0.034836 | 0.006474 | 0.020655 | 4,027 | 1,483.3 | 2.0 |
| Shift | 2,318 | 1,731 | 1,985 | 0.033547 | 0.005622 | 0.019585 | 4,067 | 1,530.7 | 1.9 |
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
| Half | 1,321 / 1,136 | 0.038163 | 0.006653 | 0.022408 | 1,341 / 1,124 | 0.039074 | 0.006240 | 0.022657 |
| Tags | 1,220 / 1,037 | 0.033689 | 0.006464 | 0.020076 | 1,193 / 1,011 | 0.035616 | 0.005679 | 0.020648 |
| Fill | 1,199 / 1,042 | 0.034422 | 0.006559 | 0.020490 | 1,220 / 1,046 | 0.036312 | 0.006423 | 0.021367 |
| Pair | 1,178 / 1,027 | 0.034080 | 0.006418 | 0.020249 | 1,203 / 1,034 | 0.035593 | 0.006531 | 0.021062 |
| Shift | 1,169 / 1,007 | 0.033413 | 0.005776 | 0.019595 | 1,149 / 978 | 0.033682 | 0.005469 | 0.019575 |
| Even | 1,001 / 848 | 0.026940 | 0.006428 | 0.016684 | 1,016 / 843 | 0.028137 | 0.005846 | 0.016991 |
| RareKeys | 1,220 / 1,065 | 0.039478 | 0.007002 | 0.023240 | 892 / 796 | 0.029980 | 0.006306 | 0.018143 |
| Wide | 1,554 / 1,295 | 0.042957 | 0.006782 | 0.024869 | 1,373 / 1,146 | 0.039143 | 0.006560 | 0.022851 |

### Half minus each comparison

The 95% percentile intervals use 5,000 paired draws. Each
draw samples 12 groups of 128 within each of four chronological
shards, seed 5612. Both trials of each question and all methods
stay together. Count intervals round to questions. Extra harm
is the change in missing harm in percentage points.

| Cohort | Subtract | In 16 | In two | Present | Balanced | Missing | Extra harm |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled | Sample | 152 [116, 188] | 130 [91, 167] | 0.002037 [0.000875, 0.003201] | 0.001231 [0.000655, 0.001839] | 0.000425 [−0.000049, 0.000900] | −0.68 |
| Pooled | Mix | 161 [127, 197] | 143 [109, 176] | 0.002067 [0.000924, 0.003219] | 0.001148 [0.000557, 0.001773] | 0.000230 [−0.000256, 0.000723] | −0.47 |
| Pooled | Tags | 249 [219, 279] | 212 [180, 244] | 0.003966 [0.002979, 0.004969] | 0.002171 [0.001572, 0.002794] | 0.000375 [−0.000135, 0.000907] | −0.39 |
| Pooled | Fill | 243 [198, 289] | 172 [137, 207] | 0.003251 [0.002233, 0.004232] | 0.001604 [0.001051, 0.002158] | −0.000044 [−0.000518, 0.000465] | −0.05 |
| Pooled | Pair | 281 [233, 329] | 199 [162, 237] | 0.003782 [0.002688, 0.004862] | 0.001877 [0.001285, 0.002469] | −0.000027 [−0.000532, 0.000491] | −0.08 |
| Pooled | Shift | 344 [314, 374] | 275 [241, 308] | 0.005071 [0.004094, 0.006104] | 0.002948 [0.002425, 0.003494] | 0.000824 [0.000396, 0.001288] | −0.73 |
| Pooled | Even | 645 [585, 705] | 569 [517, 618] | 0.011080 [0.009244, 0.012997] | 0.005695 [0.004683, 0.006742] | 0.000310 [−0.000480, 0.001102] | −0.16 |
| Pooled | RareKeys | 550 [495, 605] | 399 [350, 451] | 0.003889 [0.001945, 0.005788] | 0.001841 [0.000682, 0.002993] | −0.000208 [−0.001034, 0.000574] | −0.44 |
| Pooled | Wide | −265 [−315, −213] | −181 [−230, −130] | −0.002431 [−0.003750, −0.001026] | −0.001328 [−0.002065, −0.000559] | −0.000224 [−0.000863, 0.000422] | 0.60 |
| Earlier | Sample | 66 [39, 94] | 68 [40, 95] | 0.001859 [0.000167, 0.003547] | 0.001136 [0.000299, 0.001995] | 0.000413 [−0.000118, 0.000895] | −0.65 |
| Earlier | Mix | 32 [4, 61] | 48 [21, 75] | 0.000822 [−0.000764, 0.002484] | 0.000577 [−0.000259, 0.001482] | 0.000332 [−0.000228, 0.000905] | −0.52 |
| Earlier | Tags | 101 [79, 124] | 99 [74, 123] | 0.004474 [0.003081, 0.005866] | 0.002332 [0.001425, 0.003243] | 0.000189 [−0.000508, 0.000926] | −0.26 |
| Earlier | Even | 320 [286, 353] | 288 [249, 325] | 0.011223 [0.008641, 0.014175] | 0.005724 [0.004359, 0.007264] | 0.000226 [−0.000928, 0.001394] | 0.72 |
| Earlier | RareKeys | 101 [57, 144] | 71 [32, 113] | −0.001315 [−0.004254, 0.001682] | −0.000832 [−0.002677, 0.000995] | −0.000349 [−0.001619, 0.000786] | −0.75 |
| Earlier | Wide | −233 [−268, −196] | −159 [−199, −115] | −0.004794 [−0.006680, −0.002641] | −0.002461 [−0.003440, −0.001369] | −0.000129 [−0.000937, 0.000787] | 0.81 |
| Later | Sample | 86 [62, 109] | 62 [34, 87] | 0.002215 [0.000717, 0.003779] | 0.001326 [0.000561, 0.002153] | 0.000437 [−0.000362, 0.001252] | −0.72 |
| Later | Mix | 129 [109, 149] | 95 [73, 115] | 0.003311 [0.001747, 0.004895] | 0.001719 [0.000903, 0.002571] | 0.000128 [−0.000700, 0.000902] | −0.42 |
| Later | Tags | 148 [129, 166] | 113 [92, 133] | 0.003457 [0.002059, 0.004902] | 0.002009 [0.001199, 0.002843] | 0.000561 [−0.000170, 0.001306] | −0.52 |
| Later | Even | 325 [275, 375] | 281 [247, 314] | 0.010937 [0.008431, 0.013448] | 0.005666 [0.004220, 0.007132] | 0.000394 [−0.000585, 0.001405] | −1.04 |
| Later | RareKeys | 449 [416, 481] | 328 [297, 356] | 0.009094 [0.006829, 0.011423] | 0.004514 [0.003154, 0.005840] | −0.000066 [−0.001172, 0.000995] | −0.13 |
| Later | Wide | −32 [−67, 4] | −22 [−47, 4] | −0.000069 [−0.001804, 0.001832] | −0.000194 [−0.001252, 0.000891] | −0.000319 [−0.001308, 0.000632] | 0.39 |

## Source access before ranking

Each triple shows the number of sources sharing an indexed
pair or tag, the sources actually encountered in that part of
the visits, then the total sources after adding Sample visits.
Shift uses the displaced pairs. For Sample and Mix the two
figures show matches with the chosen lexical clues and actual
posting access. These counts precede scoring, address fallback
and tree nominations.

| Rule | Pooled | Earlier | Later |
|---|---:|---:|---:|
| Sample | 2,041 / 1,870 | 1,014 / 924 | 1,027 / 946 |
| Mix | 2,041 / 1,850 | 1,014 / 987 | 1,027 / 863 |
| Half | 2,012 / 1,407 / 2,190 | 1,021 / 704 / 1,091 | 991 / 703 / 1,099 |
| Tags | 4,282 / 533 / 1,668 | 2,135 / 282 / 853 | 2,147 / 251 / 815 |
| Fill | 2,012 / 1,654 / 1,745 | 1,021 / 837 / 884 | 991 / 817 / 861 |
| Pair | 2,012 / 1,654 / 1,654 | 1,021 / 837 / 837 | 991 / 817 / 817 |
| Shift | 21 / 9 / 1,444 | 14 / 6 / 735 | 7 / 3 / 709 |

## Exact work accounting

A posting is an address visited, including repeated addresses.
A raw read scans one distinct 128-subword record for lexical
scoring. It can add a fallback record, counted separately by
total across all trials. Events are distinct lexical clues
per scored record, summed across records. Matches are shared
clues. Means use all 12,288 trials. Wide uses RareKeys and the
full tree. Even uses the full tree alone.

| Policy | Pair or tag visits | Sample or first | All visits mean / max | Raw reads mean / max | Fallback | Mean events | Mean matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sample | 0.00 | 65.41 | 65.41 / 128 | 61.52 / 128 | 977 | 10,670.98 | 1,249.88 |
| Mix | 0.00 | 65.41 | 65.41 / 128 | 61.51 / 128 | 977 | 10,667.25 | 1,249.49 |
| Half | 31.88 | 33.53 | 65.41 / 128 | 59.71 / 128 | 1,457 | 10,297.49 | 1,256.36 |
| Tags | 32.46 | 32.96 | 65.41 / 128 | 60.33 / 128 | 882 | 10,500.24 | 1,153.26 |
| Fill | 60.84 | 4.57 | 65.41 / 128 | 60.36 / 128 | 1,328 | 10,327.96 | 1,291.73 |
| Pair | 60.84 | 0.00 | 60.84 / 128 | 56.14 / 126 | 1,541 | 9,595.02 | 1,203.73 |
| Shift | 32.10 | 33.32 | 65.41 / 128 | 61.68 / 128 | 754 | 10,641.77 | 1,099.69 |
| RareKeys | 0.00 | 187.58 | 187.58 / 256 | 169.86 / 256 | 0 | 29,479.70 | 3,334.95 |

Half, Fill, Tags and Shift exactly matched both original
budgets on every trial. Half scanned 97.05% as many records
as Sample. The original query requires 130.93 frequency
lookups on average, a maximum of 159. Each extra directory
has these additional costs. Row and offset reads refer to
32-bit locations. Columns use 16-bit comparisons. Hits count
matching directory keys before taking any postings. Lists count
nonempty Sample lists actually opened after pair or tag visits.

| Policy | Tags | Requests mean / max | Hits | Row reads | Columns mean / max | Offset reads | Sample lists |
|---|---:|---:|---:|---:|---:|---:|---:|
| Half | 16.00 | 120.00 / 120 | 43.59 | 30.00 | 996.48 / 1175 | 87.17 | 5.97 |
| Fill | 16.00 | 120.00 / 120 | 43.59 | 30.00 | 996.48 / 1175 | 87.17 | 0.62 |
| Pair | 16.00 | 120.00 / 120 | 43.59 | 30.00 | 996.48 / 1175 | 87.17 | 0.00 |
| Tags | 16.00 | 16.00 / 16 | 15.84 | 0.00 | 0.00 / 0 | 32.00 | 5.93 |
| Shift | 16.00 | 120.00 / 120 | 43.59 | 30.00 | 996.48 / 1175 | 87.17 | 5.96 |

Tag selection checks the 96 query IDs against fixed letter
flags and ranks distinct eligible IDs by a shared 40,000-byte
frequency table. Precomputed weights take 80,000 more bytes
in this implementation. Pair enumeration uses at most 120
unordered requests. Sorting matches and checking ties add work.
The offline comparison shared 1,738,508 distinct trial-record
scans and 35,507 readings, padded to 35,552, out of 122,880
nominal readings. Five controls reused F561's immutable results.

| Per bank | First | Second |
|---|---:|---:|
| Lexical events | 465,143 | 465,231 |
| Frequency updates | 17,196,693 | 17,196,255 |
| Lexical posting slots | 2,009,573 | 2,010,107 |
| Sample replacements | 1,222,004 | 1,223,812 |
| Packed Mix bytes | 13,620,012 | 13,623,204 |
| Sample additional priority bytes | 786,432 | 786,432 |
| Tag occurrences | 786,432 | 786,432 |
| Distinct pairs | 1,871,594 | 1,871,647 |
| Pair postings | 2,752,512 | 2,752,512 |
| Pair directory and posting bytes | 22,279,620 | 22,279,938 |
| Singleton index bytes | 3,185,732 | 3,185,732 |
| Tag array bytes at construction | 1,572,864 | 1,572,864 |
| Pair code bytes at construction | 11,010,048 | 11,010,048 |
| Sort permutation bytes at construction | 22,020,096 | 22,020,096 |
| Sample total bytes | 14,406,444 | 14,409,636 |
| Half and Fill total bytes | 36,686,064 | 36,689,574 |
| Tags total bytes | 17,592,176 | 17,595,368 |
| Pair with frequency-only table bytes | 26,000,764 | 26,001,786 |

These estimates cover one packed lexical policy at a time.
Mix stores 32-bit term IDs, document counts, posting offsets
and addresses. Pair alone still needs term IDs and counts to
set B and rescore records. Each pair lookup needs row boundaries,
second-tag IDs, offsets and addresses. Build it by ranking
distinct eligible IDs in every 128-subword record, generating
28 code slots per record and stable-sorting the codes. Skip
padding when writing postings. The packed estimate omits tags
after construction, temporary arrays, spare space, dictionary
overhead and the F481 helper's unused 524,288-byte workspace.
The offline run constructs all directories together.

The narrow tree makes 642 internal and 87 leaf vector comparisons.
The full tree makes 1,278 and 192 respectively. The tree index
costs 16,776,960 bytes of FP16 summaries and 393,216 address bytes
per bank. All policies store 24 MiB each of original records
and folded keys, plus 48 MiB for halves. Found reads 16 records,
their keys and 32 half keys and applies the same 705-parameter
comparator to each. Shared uses 637 hidden positions and 352
vocabulary projections including Recent. Computation shared
between arms serves only offline replay. None of the counts
establish wall-clock speed.

## Checks and limits

Use a 4090, the original releases under `DATA`, a fresh `OUT` and
the [Makefile](Makefile). Run `make test preflight`, inspect
and admit, then run `make run verify`. Qualification reproduced
F471's frequency table and eight-tag addresses, plus F561
Sample and Mix postings, rankings and Shared prices on 128 trials.
It checked 101,888 distinct documents, including pilots, and
excluded exact comparator fit and validation windows. Each
source appeared once. No stored record contained a whole visible
question or complete 32-target span. The supplied-source pilot
saved .103163 bits over Recent against −.120481 after rotation.
Other checks covered future corruption, damaged pair requests,
exhaustive lists on smaller banks, ties and partial lists.

Fresh replay matched the complete results. Independent CPU
checks rebuilt dictionaries, addressed each list, checked
probe counts, recovered all Found rankings and reconstructed
Shared forecasts from saved prices, intervals and decisions.
Both development suites passed.

The stories are reused open evidence. F478 includes 7,477
F342 documents as distractors. Near-duplicates can remain
and the two cohorts differ. This is one fixed interruption
length and one priority draw, with no training or closed exam.
