# F555 · Two smaller searches found more useful passages

**Coverage, pair selection and forecasting all passed.**
[Plan](../tasks/00543-recsa-blendlist.md) · [Checks](../tasks/00543-recsa-blendlist.json)
· [Search](../dev/recsa_blendlist_index.py) · [Ranking](../dev/recsa_blendlist_data.py)
· [Runner](../dev/recsa_blendlist.py) · [Tests](../dev/test_recsa_blendlist.py)
· [Scoring](../dev/recsa_blendlist_stats.py) · [CPU search](../dev/audit555_search.py)
· [CPU replay](../dev/audit555.py) · [CPU statistics](../dev/audit555_stats.py)
· Source `a5a65860` · Tag `exp/00555`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00555/001_blendlist/verified.json)

Alternating results from a narrower tree and fewer lexical clues
put the source into one of the reader's two slots on **1,319 of
3,072** questions. Searching the full tree alone gave 1,160.
Full lexical search alone gave 1,155. Against these two controls
Mix saved another **.002797** and **.001878** bits per predicted
subword respectively, giving equal weight to paired trials where
the source was present or absent.

The searches were complementary. Among the reduced lists, 644
sources appeared only on the tree side and 578 only on the lexical
side. Just 418 appeared in both. Alternating kept 1,536 of their
1,640 available sources. Choosing the two highest cosines on that
same list would have sent only 1,039 sources to the reader.

Mix halves each *search ceiling*. It still needs both indexes.
Its 671 tree scores and 46.76 average posting visits came with
43.96 lexical record scans before reranking. These are different
operations. We held the number of comparator inputs and readings
fixed. Running both full searches, Wide, increased balanced
savings by another .002682 [.001126, .004199] relative to Mix.

## What changed

Use both [F542](../00542-recsa-calibration/README.md) banks of
49,152 passages. Each story supplies 128 earlier subwords, then a
gap of 96, 96 visible subwords and 32 targets. The true previous
targets become visible after each prediction. The same question
is evaluated against both banks, one containing its source and
one missing it. The two banks also differ in other records.

* **Even** retains the 16 best raw folded scores among the 192
  leaves reached at beam 64. **Tree** narrows this to beam 29
  and 87 leaves. The internal scores preserve F542's tree order.
* **RareKeys** uses the 16 rarest matching clues. A clue is a
  letter-bearing subword or adjacent pair. **Lex** uses only
  eight clues. Both keep up to the first 16 posting addresses per
  clue, add unused low addresses if fewer than 16 records were
  reached, and rank by inverse-frequency weight over all shared
  clues. Retain the best 16. Both searches break final ties by
  smaller record address.
* **Mix** alternates Tree and Lex in rank order, starting with
  Tree, skipping duplicates and stopping at 16. **Shift** first
  rotates the Lex lists by 1,536 questions in the same bank.
  **Wide** alternates Even and RareKeys. The same real question
  is always used to compare nominees and read the winners.

[F548](../00548-recsa-admitted/README.md)'s Found at step 3,072
uses four cosine and 16 word and pair features per nominee.
**Exact** replaces it with FP64 cosine on the Mix nominees.
Ties preserve nominee order. Two winners go to the same frozen
[F546](../00546-recsa-sharedprice/README.md) Shared reader,
which uses visible prices and cosines to mix Recent and the two
passage-conditioned forecasts. It revises weights after observing
each outcome. The source labels stay outside all decisions.

Against each full single search we required 60 more sources in
16 and 30 more in two. Require at least .0015 additional present
and .00075 balanced savings, all with positive lower bounds.
Missing savings could fall by at most .001 with the lower bound
above −.002. The share harmed could increase by two percentage
points. Mix also needed positive balanced lower bounds against
Tree, Lex and Shift. Wide and Exact are diagnostics.

## Which passages reached the reader?

The denominator is 3,072 questions where the bank contains
the earlier passage. The last three columns track savings on
these same questions paired with their missing-source trials.
Recent costs 2.413565 bits per predicted subword. Positive
savings mean fewer bits than Recent. Balanced averages the
two conditions equally.

| Search and ranking | Source in 16 | Source first | Source in two | Present | Missing | Balanced |
|---|---:|---:|---:|---:|---:|---:|
| Even | 1,346 | 1,006 | 1,160 | 0.039209 | 0.004576 | 0.021893 |
| RareKeys | 1,295 | 1,021 | 1,155 | 0.041050 | 0.004573 | 0.022812 |
| Tree | 1,062 | 805 | 928 | 0.031212 | 0.004568 | 0.017890 |
| Lex | 996 | 822 | 914 | 0.031217 | 0.003599 | 0.017408 |
| Mix | 1,536 | 1,133 | 1,319 | 0.044610 | 0.004770 | 0.024690 |
| Shift | 978 | 779 | 895 | 0.030080 | 0.004513 | 0.017297 |
| Exact | 1,536 | 873 | 1,039 | 0.035225 | 0.004567 | 0.019896 |
| Wide | 1,769 | 1,275 | 1,474 | 0.048988 | 0.005756 | 0.027372 |

All choices except Exact use the frozen Found model. For reference,
the verified [F553](../00553-recsa-streamrank/README.md) balanced
savings with the original rule and exact cosine were .017617 and
.018712 on Even, .020858 and .021549 on RareKeys.

| Proposal lists | Source in either | In both | Only tree | Only lexical | Lost at 16 | Mean duplicated IDs |
|---|---:|---:|---:|---:|---:|---:|
| Half | 1,640 | 418 | 644 | 578 | 104 | 0.47 |
| Full | 1,938 | 703 | 643 | 592 | 169 | 0.72 |

The duplicate count measures shared records across the two original
lists of 16, averaged over all 6,144 bank trials. Lost at 16
counts sources available in either list that the alternation
left out.

## Paired differences

95% percentile intervals keep both banks and all methods
together. Resample 12 whole streams of 128 questions within
each of two shards, 5,000 times with seed 5491. Address
intervals below are rounded to the nearest question.

| Contrast | Source in 16 | Source first | Source in two | Added / lost in two |
|---|---:|---:|---:|---:|
| Mix − Even | 190 [142, 236] | 127 [90, 164] | 159 [114, 205] | 348 / 189 |
| Mix − RareKeys | 241 [184, 295] | 112 [76, 148] | 164 [116, 210] | 390 / 226 |
| Mix − Tree | 474 [426, 518] | 328 [291, 363] | 391 [344, 436] | 433 / 42 |
| Mix − Lex | 540 [490, 587] | 311 [267, 352] | 405 [357, 448] | 487 / 82 |
| Mix − Shift | 558 [513, 600] | 354 [317, 391] | 424 [378, 469] | 448 / 24 |
| Mix − Exact | 0 [0, 0] | 260 [227, 292] | 280 [231, 328] | 322 / 42 |
| Mix − Wide | −233 [−284, −180] | −142 [−177, −106] | −155 [−202, −107] | 102 / 257 |
| Wide − Even | 423 [381, 467] | 269 [237, 301] | 314 [281, 347] | 381 / 67 |
| Wide − RareKeys | 474 [427, 520] | 254 [220, 287] | 319 [275, 363] | 436 / 117 |

| Contrast | Present | Missing | Balanced | Change in harmed missing trials |
|---|---:|---:|---:|---:|
| Mix − Even | 0.005400 [0.003045, 0.007674] | 0.000193 [−0.000663, 0.001014] | 0.002797 [0.001529, 0.004031] | -23 |
| Mix − RareKeys | 0.003560 [0.001380, 0.005906] | 0.000197 [−0.000979, 0.001342] | 0.001878 [0.000597, 0.003293] | 1 |
| Mix − Tree | 0.013398 [0.011120, 0.015698] | 0.000202 [−0.000586, 0.000935] | 0.006800 [0.005581, 0.008019] | 8 |
| Mix − Lex | 0.013393 [0.010852, 0.015951] | 0.001171 [0.000181, 0.002134] | 0.007282 [0.005964, 0.008522] | -52 |
| Mix − Shift | 0.014530 [0.012173, 0.016921] | 0.000257 [−0.000437, 0.000932] | 0.007393 [0.006165, 0.008638] | -13 |
| Mix − Exact | 0.009385 [0.007401, 0.011482] | 0.000203 [−0.000605, 0.000972] | 0.004794 [0.003591, 0.006034] | -9 |
| Mix − Wide | −0.004379 [−0.007209, −0.001438] | −0.000986 [−0.001811, −0.000095] | −0.002682 [−0.004199, −0.001126] | 19 |
| Wide − Even | 0.009779 [0.007449, 0.012197] | 0.001179 [0.000450, 0.001859] | 0.005479 [0.004217, 0.006778] | -42 |
| Wide − RareKeys | 0.007938 [0.005003, 0.011106] | 0.001183 [0.000156, 0.002213] | 0.004561 [0.003016, 0.006231] | -18 |

Harmed counts missing-source continuations where the 32
forecasts cost more than Recent. Lost adds those extra bits.
Worst is the largest total extra cost for one continuation.

| Policy | Harmed / 3,072 | Lost | Worst |
|---|---:|---:|---:|
| Even | 2,089 | 742.5 | 2.00 |
| RareKeys | 2,065 | 662.4 | 1.91 |
| Tree | 2,058 | 714.8 | 1.92 |
| Lex | 2,118 | 635.9 | 1.96 |
| Mix | 2,066 | 733.3 | 1.96 |
| Shift | 2,079 | 718.2 | 1.92 |
| Exact | 2,075 | 707.8 | 1.96 |
| Wide | 2,047 | 736.5 | 1.99 |

### Which questions contributed?

For present sources, partition Mix's gains over each full
single-list control. Each cell gives a question count and
its group's contribution to the average change over all 3,072.
The columns add to the corresponding present gain, up to rounding.
These groups are descriptive. Other passages can change even
when the earlier passage stays in the pair.

| Reference and stage | Added source | Lost source | Both reached it | Neither reached it |
|---|---:|---:|---:|---:|
| Even in 16 | 421 / 0.010415 | 231 / −0.005880 | 1,115 / 0.001081 | 1,305 / −0.000215 |
| Even in two | 348 / 0.011790 | 189 / −0.006128 | 971 / 0.000104 | 1,564 / −0.000365 |
| RareKeys in 16 | 482 / 0.010231 | 241 / −0.007172 | 1,054 / −0.000477 | 1,295 / 0.000978 |
| RareKeys in two | 390 / 0.010747 | 226 / −0.008412 | 929 / 0.000151 | 1,527 / 0.001074 |

## The cost of both indexes

Counts are per bank question. A tree comparison scores a
128-coordinate vector. A posting visit reads a record ID.
Lexical scoring of a reached record scans all 128 subwords
to recover exact word and neighboring-pair evidence. The
following lexical costs precede all 16 comparator inputs.

| Resource | Half mean | Half max | Full mean | Full max |
|---|---:|---:|---:|---:|
| Internal tree scores | 584 | 584 | 1,150 | 1,150 |
| Leaf scores | 87 | 87 | 192 | 192 |
| Unique query events | 130.912 | 159 | 130.912 | 159 |
| Clues | 8.000 | 8 | 16.000 | 16 |
| Posting visits | 46.758 | 128 | 157.762 | 256 |
| Distinct records reached | 43.683 | 127 | 141.809 | 244 |
| Fallback records | 0.274 | 12 | 0.000 | 0 |
| Records scored | 43.957 | 127 | 141.809 | 244 |
| Distinct events across records | 7,626.330 | 21,902 | 24,617.133 | 42,196 |
| Event matches | 888.230 | 3,383 | 2,769.199 | 6,082 |

The full lexical workload comes from [F542](../00542-recsa-calibration/README.md).
The half search rebuilds the same indexes and uses narrower
limits. Proposal work is identical for Tree, Lex, Mix and Shift
when comparing choices from both lists in one run. A deployment
using only one list can omit the other search entirely. The
two ceilings describe separate resources.

| Per bank | First | Second |
|---|---:|---:|
| Raw IDs in bytes | 12,582,912 | 12,582,912 |
| Folded keys in bytes | 12,582,912 | 12,582,912 |
| Two half vectors in bytes | 25,165,824 | 25,165,824 |
| Tree nodes, order and bookkeeping in bytes | 8,601,424 | 8,601,424 |
| Lexical tables, lists and integers in bytes | 65,786,396 | 65,784,384 |
| Both indexes and shared payloads in bytes | 124,719,468 | 124,717,456 |
| Lexical packed estimate in bytes | 9,366,232 | 9,366,412 |
| Tree split vector projections | 13,762,560 | 13,762,560 |
| Reassigned addresses during construction | 196,608 | 196,608 |
| Tree summaries written | 130,916 | 130,916 |
| Bridge writes | 741 | 741 |
| Distinct terms | 331,391 | 331,331 |
| Frequency updates | 8,597,111 | 8,595,835 |
| Posting addresses stored | 1,347,384 | 1,347,609 |

The full bank includes both indexes and two FP16 half vectors per
record. Byte counts use array payloads and the Python lexical
tables, lists and distinct integer objects. They exclude common
model parameters and character flags, allocation overhead, local
wrappers and temporary buffers. The packed estimate uses 32-bit
terms, counts, offsets and posting addresses. It is an alternative
to the Python lexical bytes, without room for growth or lookup
acceleration. Both half and full mixtures need the same storage.
A stand-alone tree can omit about 62.7 MiB of lexical structures.
A stand-alone lexical search using Found can omit roughly 8.2 MiB
of tree nodes, ordering and bookkeeping. Both keep the other
48 MiB of record text and key payloads.

Found uses 16 records of 128 subwords (4,096 bytes), 16 folded
keys (4,096 bytes), 32 half vectors (8,192 bytes) and 16 evaluations
of a 705-parameter model. Reuse between nomination and ranking
is possible. Exact only needs 16 cosine comparisons before
reading two records. Shared always uses 637 hidden positions and
352 vocabulary projections. Each arm has 6,144 trials. We computed
six new arms and reused the two full controls. The code rebuilds
both indexes and key halves in offline verification. This study
makes no timing claim. [F550](../00550-recsa-fastpost/README.md)
measured a native version of the full lexical search separately.

## Reproduction and limits

Use the [Makefile](Makefile) with the indicated archives under
`DATA`, a fresh `OUT` and a 4090. Run `make test preflight`,
inspect controls, admit, then run `make run verify`. This repeated
the F553 corpus exclusions and F548 rankings. It recovered every
F549 original pair and F553 choice, the earlier summaries and
64 actual Shared traces per search across both banks. Full beam
and posting anchors matched on 32 queries per bank. The 256
separate known-source pilots saved .103163 bits, above the
required .02, versus −.120481 after cyclic rotation. Controls
also checked future mutation, pair order, ties, fallback,
duplicate handling, damage and synthetic aggregate decisions.

Fresh execution reproduced every new proposal and forecast.
CPU checks reconstructed normalized summaries, visited leaves,
posting lists and counts, all choices, Shared weights and
probabilities from the saved forecast traces, work, paired
intervals and decisions. Both development suites passed.

These are previously studied open streams. Resumption time is
supplied. We used a fixed gap and bank capacity and left the
closed exam sealed.
