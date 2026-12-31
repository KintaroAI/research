# F561 · Mixed search after doubling the bank

[Plan](../tasks/00549-recsa-doublebank.md) · [Checks](../tasks/00549-recsa-doublebank.json)
· [Runner](../dev/recsa_doublebank.py) · [Histories](../dev/recsa_doublebank_data.py)
· [Search](../dev/recsa_doublebank_search.py) · [Reading](../dev/recsa_doublebank_read.py)
· [Statistics](../dev/recsa_doublebank_stats.py) · [Tests](../dev/test_recsa_doublebank.py)
· [CPU audit](../dev/audit561.py) · [CPU retrieval](../dev/audit561_search.py)
· [CPU decisions](../dev/audit561_stats.py) · Source `2eb162d0`
· Tag `exp/00561` · [Verified results](/home/user/data/research/llm-fundamentals/exp_00561/001_doublebank/verified.json)

**Pooled Mix failed its gain target. The later cohort passed.
The posting order mattered. Uniform sampling missed its recovery target.**

With 98,304 records per bank, mixing the two narrow searches
put 256 more sources into the final pair than full lexical
search. It saved **.000693** additional balanced bits per
predicted subword [−.000348, .001735]. We required .00075
with a positive lower bound. Mix cleared all the other pooled
requirements. Against the full tree it saved **.004547**
[.003490, .005636].

Mix beat the full lexical search on later stories by **.002795**
balanced bits. On earlier ones the estimate was **−.001409**
and the two slots gained only 23 sources against a requirement
of 30. Using both full searches, Wide, saved the most on average,
.023860 bits over Recent. It spent both full search budgets.

Changing only which records were kept in each posting list gave
the favored cohort **1.497 percentage points** more correct pairs
and **.000752** extra balanced bits. Both exceeded the thresholds
of one point and .0005 bits with positive lower bounds.
Uniform sampling recovered 51 of 92 lost pairs, 55.4%.
It recovered **31.8%** of the corresponding forecast gain.
That missed the one-third target. The improvement over the
disfavored order had a positive lower bound, and aggregate
savings stayed within the allowed .001 decrease versus Mix.
One priority draw gives limited evidence about the recovery
rate across different samples.

## Same stories, new competition for places

Append the 49,152 passages in each [F542](../00542-recsa-calibration/README.md)
bank to the corresponding [F478](../00478-subword-lexbank/README.md)
bank. Storage addresses remain fixed. Their earlier and later labels
refer to this simulated arrival order. We query each of the 6,144
stories against both banks after the append. Each bank contains
3,072 query sources. Each source appears exactly once across the
two banks. They share many distractors and differ in other passages.

Store 128 earlier subwords, skip 96, observe 96 and forecast 32.
Reveal each true subword after prediction. Supply the resumption
time. Keep the [F548](../00548-recsa-admitted/README.md) comparator
Found at step 3,072 with training normalization. It scores four
cosine and 16 lexical features per candidate. Preserve candidate
order for ties. [F546](../00546-recsa-sharedprice/README.md) Shared
reads the two highest candidates and uses their original cosines
and the visible text to weight three forecasts. It adjusts weights
after seeing each outcome. Availability, cohort, addresses, ranks
and later answers stay outside both learned decisions.

* **Even** uses the two prior tree layouts joined at the next
  level. Follow the best 64 children to 192 leaves and retain 16
  by raw folded score. **Tree** narrows the beam to 29 and
  scores 87 leaves. Use smaller leaf addresses for ties.
* **RareKeys** selects the 16 rarest observed letter-bearing
  subword or adjacent-pair clues by merged document frequency.
  **Lex** selects eight. For each clue visit up to the first 16
  addresses. Add the earliest unused addresses if fewer than 16
  records were reached. Score every reached record by the sum of
  inverse-frequency weights over all matching clues. Retain the
  top 16, breaking ties by smaller address.
* **Mix** alternates Tree and Lex by rank, tree first, skipping
  duplicates to make 16 candidates. **Wide** does the same with
  Even and RareKeys. **Shift** first rotates Lex by half the
  questions within each cohort. **Exact** changes only the
  final ranking on Mix, replacing Found with FP64 cosine.
* **Reverse** changes only the posting contents in Mix. It keeps
  the latest 16 addresses per clue. **Sample** keeps the
  addresses with the lowest 16 random priorities per clue.
  Draw one independent unsigned 64-bit priority per record,
  seed [5611, bank]. These priorities are unique here. This
  gives a uniform sample for each clue. Samples are correlated
  across clues because one record reuses its priority.

For a pooled pass, Mix must beat both Even and RareKeys by
120 sources in 16, 60 in two, .0015 present and .00075 balanced
bits, all with positive lower bounds. Limit missing deterioration
to .001 with savings lower bound above −.002 and no more than two
percentage points more missing trials harmed. Require positive
balanced lower bounds over Tree, Lex and Shift. Use half the
count requirements for the separate cohort checks.

## Retrieval and prediction

There are 6,144 present and 6,144 missing trials. Each cohort
supplies half. Two counts questions where at least one of the
two selected records was the source. Positive savings mean the
forecast used fewer bits per predicted subword than Recent,
which cost 2.412449. Balanced gives equal weight to present and
missing. Harm counts missing trials whose 32 forecasts cost more
than Recent. Lost adds those losses in bits across harmed trials.

| Policy | Source in 16 | First | Two | Present | Missing | Balanced | Harm | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Even | 2,017 | 1,480 | 1,691 | 0.027538 | 0.006137 | 0.016838 | 4,032 | 1,475.1 |
| RareKeys | 2,112 | 1,646 | 1,861 | 0.034729 | 0.006654 | 0.020692 | 4,049 | 1,380.2 |
| Tree | 1,486 | 1,127 | 1,280 | 0.022124 | 0.005708 | 0.013916 | 4,053 | 1,433.2 |
| Lex | 1,733 | 1,404 | 1,558 | 0.029772 | 0.005641 | 0.017707 | 4,128 | 1,337.6 |
| Mix | 2,501 | 1,847 | 2,117 | 0.036552 | 0.006217 | 0.021384 | 4,051 | 1,531.3 |
| Reverse | 2,500 | 1,850 | 2,133 | 0.036858 | 0.006127 | 0.021492 | 4,058 | 1,528.2 |
| Sample | 2,510 | 1,850 | 2,130 | 0.036581 | 0.006022 | 0.021302 | 4,064 | 1,530.5 |
| Shift | 1,356 | 1,092 | 1,232 | 0.021127 | 0.005357 | 0.013242 | 4,093 | 1,456.3 |
| Exact | 2,501 | 1,398 | 1,690 | 0.029122 | 0.005234 | 0.017178 | 4,101 | 1,486.4 |
| Wide | 2,927 | 2,101 | 2,441 | 0.041050 | 0.006671 | 0.023860 | 3,985 | 1,538.4 |

### Cohorts measured after the append

Earlier is F478 and later is F542. Their stories, questions and
distractors differ. Compare the **same** stories under each
posting order to isolate a change in policy. The direct gap
between cohorts can include differences in story difficulty.

| Policy | Earlier in 16 / two | Earlier present | Earlier missing | Earlier balanced | Later in 16 / two | Later present | Later missing | Later balanced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Even | 1,001 / 848 | 0.026940 | 0.006428 | 0.016684 | 1,016 / 843 | 0.028137 | 0.005846 | 0.016991 |
| RareKeys | 1,220 / 1,065 | 0.039478 | 0.007002 | 0.023240 | 892 / 796 | 0.029980 | 0.006306 | 0.018143 |
| Tree | 748 / 654 | 0.021861 | 0.006082 | 0.013972 | 738 / 626 | 0.022388 | 0.005334 | 0.013861 |
| Lex | 917 / 819 | 0.031253 | 0.005917 | 0.018585 | 816 / 739 | 0.028291 | 0.005365 | 0.016828 |
| Mix | 1,289 / 1,088 | 0.037340 | 0.006321 | 0.021831 | 1,212 / 1,029 | 0.035763 | 0.006112 | 0.020938 |
| Reverse | 1,222 / 1,050 | 0.036274 | 0.006101 | 0.021188 | 1,278 / 1,083 | 0.037443 | 0.006152 | 0.021797 |
| Sample | 1,255 / 1,068 | 0.036304 | 0.006240 | 0.021272 | 1,255 / 1,062 | 0.036859 | 0.005803 | 0.021331 |
| Shift | 686 / 627 | 0.020615 | 0.005405 | 0.013010 | 670 / 605 | 0.021639 | 0.005310 | 0.013474 |
| Exact | 1,289 / 877 | 0.029116 | 0.005580 | 0.017348 | 1,212 / 813 | 0.029128 | 0.004887 | 0.017008 |
| Wide | 1,554 / 1,295 | 0.042957 | 0.006782 | 0.024869 | 1,373 / 1,146 | 0.039143 | 0.006560 | 0.022851 |

### Mix compared to the other policies

The 95% percentile intervals use 5,000 paired draws, with 12
whole streams of 128 questions sampled within each origin shard,
seed 5612. The two bank trials, all rankings and both posting
orders stay together. Address intervals round to questions.

| Cohort | Subtract from Mix | In 16 | In two | Present | Balanced | Missing |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Even | 484 [427, 540] | 426 [376, 473] | 0.009014 [0.007029, 0.011095] | 0.004547 [0.003490, 0.005636] | 0.000080 [−0.000769, 0.000960] |
| Pooled | RareKeys | 389 [332, 445] | 256 [211, 303] | 0.001823 [0.000175, 0.003472] | 0.000693 [−0.000348, 0.001735] | −0.000438 [−0.001248, 0.000369] |
| Pooled | Tree | 1,015 [965, 1,065] | 837 [791, 885] | 0.014427 [0.012717, 0.016191] | 0.007468 [0.006522, 0.008426] | 0.000509 [−0.000240, 0.001283] |
| Pooled | Lex | 768 [719, 817] | 559 [512, 609] | 0.006780 [0.005269, 0.008228] | 0.003678 [0.002699, 0.004629] | 0.000575 [−0.000306, 0.001404] |
| Pooled | Reverse | 1 [−20, 22] | −16 [−36, 3] | −0.000306 [−0.000825, 0.000200] | −0.000108 [−0.000416, 0.000193] | 0.000090 [−0.000153, 0.000333] |
| Pooled | Sample | −9 [−29, 11] | −13 [−30, 5] | −0.000029 [−0.000449, 0.000395] | 0.000083 [−0.000183, 0.000353] | 0.000195 [−0.000083, 0.000471] |
| Pooled | Shift | 1,145 [1,096, 1,193] | 885 [838, 930] | 0.015425 [0.013672, 0.017204] | 0.008142 [0.007227, 0.009083] | 0.000859 [0.000183, 0.001548] |
| Pooled | Exact | 0 [0, 0] | 427 [384, 470] | 0.007430 [0.005770, 0.009151] | 0.004206 [0.003331, 0.005127] | 0.000983 [0.000203, 0.001819] |
| Pooled | Wide | −426 [−470, −381] | −324 [−366, −282] | −0.004498 [−0.005672, −0.003354] | −0.002476 [−0.003151, −0.001828] | −0.000454 [−0.001176, 0.000276] |
| Earlier | Even | 288 [252, 323] | 240 [208, 273] | 0.010401 [0.007441, 0.013707] | 0.005147 [0.003614, 0.006808] | −0.000106 [−0.001429, 0.001147] |
| Earlier | RareKeys | 69 [22, 116] | 23 [−11, 58] | −0.002138 [−0.004679, 0.000367] | −0.001409 [−0.003078, 0.000225] | −0.000681 [−0.001913, 0.000458] |
| Earlier | Reverse | 67 [53, 83] | 38 [27, 50] | 0.001067 [0.000350, 0.001784] | 0.000643 [0.000197, 0.001077] | 0.000220 [−0.000151, 0.000589] |
| Earlier | Sample | 34 [20, 50] | 20 [8, 32] | 0.001037 [0.000485, 0.001639] | 0.000559 [0.000150, 0.000974] | 0.000081 [−0.000382, 0.000519] |
| Later | Even | 196 [151, 241] | 186 [149, 222] | 0.007627 [0.004961, 0.010511] | 0.003946 [0.002555, 0.005420] | 0.000266 [−0.000864, 0.001462] |
| Later | RareKeys | 320 [287, 349] | 233 [202, 261] | 0.005783 [0.003819, 0.007836] | 0.002795 [0.001550, 0.004090] | −0.000194 [−0.001293, 0.000930] |
| Later | Reverse | −66 [−81, −51] | −54 [−70, −39] | −0.001680 [−0.002403, −0.000990] | −0.000860 [−0.001254, −0.000459] | −0.000040 [−0.000346, 0.000306] |
| Later | Sample | −43 [−57, −30] | −33 [−47, −20] | −0.001095 [−0.001705, −0.000504] | −0.000393 [−0.000725, −0.000060] | 0.000309 [−0.000008, 0.000641] |

| Cohort | Decision | Balanced over Tree | Balanced over Lex | Balanced over Shift | Extra missing harm over Even | Extra missing harm over RareKeys |
|---|---|---:|---:|---:|---:|---:|
| Pooled | negative | 0.007468 [0.006522, 0.008426] | 0.003678 [0.002699, 0.004629] | 0.008142 [0.007227, 0.009083] | 0.31 pp | 0.03 pp |
| Earlier | negative | 0.007859 [0.006495, 0.009264] | 0.003246 [0.001939, 0.004452] | 0.008821 [0.007452, 0.010226] | 1.24 pp | −0.23 pp |
| Later | success | 0.007077 [0.005803, 0.008336] | 0.004109 [0.002693, 0.005500] | 0.007463 [0.006208, 0.008748] | −0.62 pp | 0.29 pp |

Change in balanced savings for the same later questions relative
to [F555](../00555-recsa-blendlist/README.md)'s original Mix, at
49,152 records per bank. The new bank adds older distractors
ahead of those records. This changes the tree, the frequencies,
the competing passages and access to the first postings.

| New policy | Change versus original Mix |
|---|---:|
| Mix | −0.003752 [−0.005037, −0.002458] |
| Sample | −0.003359 [−0.004683, −0.002033] |
| Wide | −0.001839 [−0.003168, −0.000531] |

## Does arrival order matter?

Before counts sources that share at least one of the eight
selected query clues, without imposing the posting cap. After
counts sources still reachable through one or more posting lists,
before fallback or lexical ranking. These checks use labels only
for evaluation. The same source may still arrive by tree search.

| Cohort | Before cap | First 16 | Last 16 | Uniform sample |
|---|---:|---:|---:|---:|
| Pooled | 2,041 | 1,850 | 1,850 | 1,870 |
| Earlier | 1,014 | 987 | 853 | 924 |
| Later | 1,027 | 863 | 997 | 946 |

For earlier questions the favored order is Mix and for later
questions it is Reverse. Disfavored means the other order.
This selection by source cohort is an analysis of the two runs.
No policy knows which order favors a question. The table reports
pair differences as percentages of the 6,144 questions.

| Contrast | Two in percentage points | Balanced bits per subword |
|---|---:|---:|
| Favored − disfavored | 1.497 [1.172, 1.839] | 0.000752 [0.000453, 0.001046] |
| Sample − disfavored | 0.830 [0.570, 1.107] | 0.000239 [0.000012, 0.000472] |

Sample versus Mix saved −0.000083 [−0.000353, 0.000183] balanced bits per subword.

## What the larger retrieval costs

Tree and lexical work are separate resources. The narrow tree
scores 642 internal summaries and 87 leaves, the full one 1,278
and 192. Each score compares 128 coordinates. A lexical posting
visit is an address lookup. Scoring the distinct reached records
requires scanning 128 subword IDs per record. These reads are
additional to the final 16. The query uses the same frequency
table for all posting orders.

| Posting rule | Mean clues | Visits mean / max | Reads mean / max | Fallback rows | Mean distinct record events | Mean matches |
|---|---:|---:|---:|---:|---:|---:|
| RareKeys | 16.00 | 187.58 / 256 | 169.86 / 256 | 0 | 29,479.70 | 3,334.95 |
| Lex | 8.00 | 65.41 / 128 | 61.51 / 128 | 977 | 10,667.25 | 1,249.49 |
| Reverse | 8.00 | 65.41 / 128 | 61.51 / 128 | 977 | 10,667.20 | 1,250.42 |
| Sample | 8.00 | 65.41 / 128 | 61.52 / 128 | 977 | 10,670.98 | 1,249.88 |

| Per bank | First | Second |
|---|---:|---:|
| Raw record bytes | 25,165,824 | 25,165,824 |
| Folded key bytes | 25,165,824 | 25,165,824 |
| Stored half bytes | 50,331,648 | 50,331,648 |
| Internal vector bytes | 16,776,960 | 16,776,960 |
| Leaf ordering bytes | 393,216 | 393,216 |
| Distinct events | 465,143 | 465,231 |
| Posting links | 2,009,573 | 2,010,107 |
| Frequency updates | 17,196,693 | 17,196,255 |
| Latest replacements | 15,187,120 | 15,186,148 |
| Sample replacements | 1,222,004 | 1,223,812 |
| Packed table estimate in bytes | 13,620,012 | 13,623,204 |
| Sample priority bytes | 786,432 | 786,432 |

For each selected group of 16 records, Found uses 4,096 raw
bytes, 4,096 folded-key bytes and 8,192 half-vector bytes plus
16 evaluations of a 705-parameter model. Shared processes 637
hidden positions and 352 vocabulary projections. A single
deployed policy has no access to another policy's results.
Across policies, offline evaluation reused record scans and
computed 2,319,838 distinct trial-record scans. It also
shared 80,420 distinct trial-record forecasts, padded to 80,448,
out of 245,760 nominal readings.

Packed bytes estimate one posting policy using 32-bit term
IDs, counts, offsets and record addresses. It excludes indexing
overhead, growth space and runtime allocations. Sample also uses
eight bytes per record, plus a mutable list or heap per clue.
The experiment builds all three policies together on CPU for
comparison. It shares exact record event scans across them only
for offline evaluation. A deployed Mix requires both a tree and
a posting table. Even can omit postings. RareKeys can omit
the tree. Only the tree grows by one level here. No throughput
claim follows from these counts.

## Verification and scope

Use the [Makefile](Makefile) on a 4090, the pinned histories under
`DATA` and a fresh `OUT`. Run `make test preflight`, inspect the
setup, admit, then run `make run verify`. An initial preflight
stopped when the overlap check used an absent key for the corpus
directory. Passing the data root directly fixed it. We repeated
qualification before admission and kept the failed setup log.
No new comparisons had run.

The two releases comprise 101,888 distinct canonical documents,
including pilots. We checked query and storage exclusions against
the comparator fit and validation windows. Each of the 6,144
sources occurred once and no stored record contained a complete
visible question or 32-target span. F478 had used 7,477 F342
documents as distractors. No such documents entered its queries
or pilots. Both panels have been evaluated previously, and
partial phrases, names and related stories can still recur.
Mutual document exclusion does not establish transfer outside
this corpus.

Qualification recovered [F551](../00551-recsa-finalists/README.md)
and [F553](../00553-recsa-streamrank/README.md) rankings and reader
anchors, F555 index controls, and the F542 supplied-source
pilot gain of .103163 against −.120481 after rotation. It also
checked future mutations, saturated lists and synthetic paired
decisions. Fresh execution reproduced the new searches, selected
addresses, readings and decisions. Independent CPU checks
reconstructed tree and posting choices, priorities, comparator
scores, Shared probabilities from stored prices, work and paired
intervals. Both development suites passed. The closed exam
remained sealed.
