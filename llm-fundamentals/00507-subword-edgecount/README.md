# F507 · Child sizes changed the messages without a reliable prediction gain

**Negative on both practiced and held-out groupings.**
· [Plan](../tasks/00495-subword-edgecount.md)
· [Gates](../tasks/00495-subword-edgecount.json)
· [Study](../dev/subword_edgecount.py)
· [Training](../dev/edgecount_fit.py)
· [Messages](../dev/edgecount_io.py)
· [Scoring](../dev/edgecount_score.py)
· [Tests](../dev/test_subword_edgecount.py)
· [CPU audit](../dev/audit507.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00507/001_edgecount/verified.json)

We told the shared merge how many passages each child
represented. This changed the messages sent to the reader.
On the primary task, reversing the two counts changed
about **16% of packets**. Correct counts gave no reliable
advantage over reversed or erased counts. Against the
matched [F501 model](../00501-subword-edgepractice/README.md)
the overall differences were smaller than .001 bits
per subword on each of the four primary panels.

The same tradeoff remained. With three passages B, C
and D in chronological order, **Right** combines C,D
and then combines B with that pair. **Left** combines
B,C and then combines the result with D. Across both
training directions Right had better average predictions.
Left made better use of repeats exclusive to B. Neither
grouping met both criteria on any panel.

Keep [F491 Quarter](../00491-subword-edgemix/README.md)
as the simpler reference for two and four leaves. The
evidence here does not support adding these two count
columns to handle an uneven tree.

## Practiced and held-out groupings

Read the arrow as training shape followed by test shape.
The first row is primary. The second is the grouping
withheld from that model. The last two rows check transfer
in the reverse direction. Four-number sequences give
**F348 / shard 44 / shard 40 / shard 39**. Each panel
has 8,192 stories and eight teacher-forced predictions
per story. Positive savings mean lower cost in bits
per subword. Brackets show 95% intervals using 5,000
bootstrap samples of whole donor pairs with seed 4872.
Donor stories are half a panel apart.

| Train → test | Savings over Short | Savings over Short on Earlier | Panels passed |
| --- | ---: | ---: | ---: |
| Right → Right | 0.00451 / 0.00347 / 0.00611 / 0.00597 | 0.07985 / 0.05904 / 0.08873 / 0.07613 | 0 |
| Right → Left | 0.00270 / −0.00292 / −0.00085 / 0.00155 | 0.19614 / 0.16106 / 0.13944 / 0.17663 | 0 |
| Left → Left | 0.00315 / −0.00171 / 0.00138 / 0.00273 | 0.17908 / 0.13790 / 0.13228 / 0.17738 | 0 |
| Left → Right | 0.00516 / 0.00357 / 0.00615 / 0.00409 | 0.07431 / 0.04893 / 0.06553 / 0.04788 | 0 |

Require .005 overall and .10 on Earlier, the B-only
repeat slice, against each of three controls. Use
dedicated Short trained on C,D, the same weights
restricted to C,D, and replacing B with the donor
passage. All lower bounds must exceed zero.

With Right practice and Right evaluation, savings
against Short fell below .005 overall on F348 and
shard 44. Earlier savings of .059 to .089 missed
.10 on every panel. Left after Right practice
cleared .10 on Earlier but missed .005 overall on
all panels.

| Right after Right practice saves over | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Dedicated Short | 0.00451 [0.00164, 0.00726] | 0.00347 [0.00061, 0.00631] | 0.00611 [0.00324, 0.00899] | 0.00597 [0.00307, 0.00884] |
| Own short | 0.00887 [0.00664, 0.01111] | 0.00840 [0.00619, 0.01055] | 0.00743 [0.00519, 0.00970] | 0.00931 [0.00710, 0.01152] |
| Donor B | 0.04373 [0.03959, 0.04778] | 0.04403 [0.03984, 0.04840] | 0.04493 [0.04081, 0.04893] | 0.04662 [0.04239, 0.05089] |
| Matched Latest | 0.00839 [0.00560, 0.01114] | 0.00558 [0.00264, 0.00845] | 0.01025 [0.00737, 0.01315] | 0.00949 [0.00657, 0.01241] |
| Matched Broken | 0.00665 [0.00356, 0.00968] | 0.00740 [0.00423, 0.01061] | 0.00783 [0.00476, 0.01087] | 0.00953 [0.00629, 0.01268] |
| Short on Earlier | 0.07985 [0.04885, 0.11162] | 0.05904 [0.02589, 0.09422] | 0.08873 [0.05294, 0.12565] | 0.07613 [0.04458, 0.10710] |
| Own short on Earlier | 0.08737 [0.06345, 0.11288] | 0.08193 [0.05431, 0.10961] | 0.10405 [0.07775, 0.13222] | 0.09491 [0.06816, 0.12291] |
| Donor B on Earlier | 0.13982 [0.09933, 0.18013] | 0.15839 [0.11574, 0.20123] | 0.15462 [0.10989, 0.20064] | 0.17302 [0.12561, 0.22239] |
| Latest on Earlier | 0.07503 [0.04367, 0.10829] | 0.03952 [0.00828, 0.07083] | 0.09352 [0.05578, 0.13122] | 0.07817 [0.04575, 0.11241] |
| Broken on Earlier | 0.05924 [0.02498, 0.09409] | 0.06695 [0.03122, 0.10374] | 0.05575 [0.02040, 0.09272] | 0.06210 [0.02570, 0.09877] |
| Quarter | −0.00073 [−0.00229, 0.00076] | 0.00012 [−0.00144, 0.00162] | −0.00080 [−0.00226, 0.00067] | 0.00084 [−0.00069, 0.00236] |
| Quarter on Earlier | 0.01195 [−0.00658, 0.03032] | 0.00484 [−0.01315, 0.02250] | 0.01031 [−0.00482, 0.02561] | 0.02101 [0.00283, 0.03934] |

The stronger matched comparisons required the same
margins over Latest and Broken on top of the original
criteria. Latest duplicates recent evidence and Broken
trains on unrelated older evidence. The Left evaluations
did poorly against Broken on average despite their
advantages against Latest.

| Train → test | Latest | Broken | Earlier vs Latest | Earlier vs Broken |
| --- | ---: | ---: | ---: | ---: |
| Right → Right | 0.00839 / 0.00558 / 0.01025 / 0.00949 | 0.00665 / 0.00740 / 0.00783 / 0.00953 | 0.07503 / 0.03952 / 0.09352 / 0.07817 | 0.05924 / 0.06695 / 0.05575 / 0.06210 |
| Right → Left | 0.01977 / 0.01524 / 0.01878 / 0.02052 | 0.00198 / −0.00410 / −0.00325 / 0.00155 | 0.18435 / 0.15156 / 0.15173 / 0.18637 | 0.14399 / 0.12423 / 0.10651 / 0.12558 |
| Left → Left | 0.01525 / 0.01025 / 0.01365 / 0.01595 | 0.00332 / −0.00080 / −0.00067 / 0.00197 | 0.17017 / 0.13759 / 0.12804 / 0.17133 | 0.14233 / 0.11357 / 0.09917 / 0.12907 |
| Left → Right | 0.00982 / 0.00800 / 0.01033 / 0.00766 | 0.00990 / 0.00869 / 0.00888 / 0.00778 | 0.07749 / 0.04853 / 0.06481 / 0.06226 | 0.05568 / 0.05922 / 0.06252 / 0.03749 |

## Comparison with matched training without counts

Every row below directly compares the count-aware model
to its [F501 counterpart](../00501-subword-edgepractice/README.md)
on the same grouping. All sixteen overall intervals
include zero. On Earlier there was one isolated negative
interval after Left practice. No grouping showed reliable
improvement across all four panels, the requirement for
either improvement claim.

| Train → test | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Right → Right | −0.00079 [−0.00222, 0.00060] | 0.00010 [−0.00133, 0.00154] | −0.00092 [−0.00228, 0.00041] | −0.00035 [−0.00171, 0.00106] |
| Right → Right on Earlier | −0.00112 [−0.01786, 0.01475] | 0.00982 [−0.00597, 0.02544] | 0.00328 [−0.01128, 0.01819] | 0.00764 [−0.00935, 0.02442] |
| Right → Left | 0.00043 [−0.00104, 0.00187] | −0.00055 [−0.00196, 0.00089] | −0.00011 [−0.00152, 0.00131] | 0.00114 [−0.00034, 0.00258] |
| Right → Left on Earlier | 0.00585 [−0.00843, 0.02064] | 0.00311 [−0.01285, 0.01830] | 0.00331 [−0.01528, 0.02100] | −0.00240 [−0.02035, 0.01510] |
| Left → Left | −0.00055 [−0.00191, 0.00082] | −0.00085 [−0.00227, 0.00060] | 0.00120 [−0.00017, 0.00258] | 0.00018 [−0.00130, 0.00160] |
| Left → Left on Earlier | 0.00017 [−0.01397, 0.01378] | −0.01609 [−0.03121, −0.00065] | 0.00475 [−0.01031, 0.02020] | 0.00028 [−0.01634, 0.01675] |
| Left → Right | −0.00123 [−0.00267, 0.00024] | 0.00105 [−0.00036, 0.00248] | 0.00007 [−0.00136, 0.00146] | −0.00101 [−0.00244, 0.00036] |
| Left → Right on Earlier | 0.01189 [−0.00579, 0.02903] | 0.01081 [−0.00593, 0.02803] | −0.01041 [−0.03059, 0.00778] | −0.01144 [−0.02646, 0.00415] |

For diagnosis these are savings against F501 on
middle-only repeats, latest-only repeats and targets
absent from the source.

| Train → test | C only | D only | New |
| --- | ---: | ---: | ---: |
| Right → Right | 0.00207 / 0.00542 / 0.00349 / −0.00356 | −0.01101 / 0.00093 / −0.00647 / −0.00520 | −0.00107 / −0.00086 / −0.00276 / −0.00409 |
| Right → Left | −0.00803 / −0.00454 / 0.00220 / −0.00907 | −0.00093 / 0.01455 / 0.01086 / 0.00192 | 0.00110 / −0.00036 / −0.00058 / 0.00260 |
| Left → Left | −0.01536 / −0.00108 / 0.00907 / −0.01168 | 0.00216 / −0.00742 / 0.00539 / −0.00329 | 0.00251 / 0.00027 / 0.00322 / 0.00159 |
| Left → Right | −0.00844 / −0.00777 / 0.01560 / 0.00718 | −0.00249 / 0.00363 / −0.00725 / −0.01405 | −0.00242 / −0.00032 / 0.00114 / −0.00204 |

## Did the supplied counts affect prediction?

Flip reverses the two counts at the final merge. Erase
sets both to one. The trained parameters, earlier merges,
positions and target IDs stay fixed. For evidence of a
benefit from the correct assignment require positive lower
bounds against both interventions on every panel,
separately overall and on Earlier. No model passed either
test. The few individual differences changed direction
between panels.

| Train → test | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Right → Right vs flip | −0.00004 [−0.00106, 0.00101] | 0.00063 [−0.00036, 0.00159] | 0.00051 [−0.00049, 0.00153] | 0.00051 [−0.00039, 0.00142] |
| Right → Right vs erase | −0.00056 [−0.00167, 0.00049] | −0.00087 [−0.00180, 0.00008] | 0.00001 [−0.00095, 0.00096] | 0.00018 [−0.00080, 0.00119] |
| Right → Right vs flip on Earlier | 0.00586 [−0.00790, 0.02054] | 0.00549 [−0.00617, 0.01697] | 0.00356 [−0.00527, 0.01218] | 0.00950 [−0.00210, 0.02150] |
| Right → Right vs erase on Earlier | 0.00299 [−0.01048, 0.01632] | −0.00102 [−0.01241, 0.01005] | 0.00289 [−0.00908, 0.01452] | −0.00206 [−0.01360, 0.00985] |
| Right → Left vs flip | 0.00099 [−0.00022, 0.00216] | −0.00030 [−0.00147, 0.00084] | 0.00028 [−0.00091, 0.00145] | 0.00076 [−0.00039, 0.00196] |
| Right → Left vs erase | 0.00168 [0.00011, 0.00317] | 0.00031 [−0.00120, 0.00180] | 0.00004 [−0.00151, 0.00158] | 0.00144 [−0.00015, 0.00301] |
| Right → Left vs flip on Earlier | 0.00078 [−0.01036, 0.01252] | 0.00559 [−0.00550, 0.01666] | 0.01277 [−0.00214, 0.02865] | 0.00065 [−0.01329, 0.01459] |
| Right → Left vs erase on Earlier | −0.00260 [−0.01864, 0.01354] | 0.00677 [−0.00954, 0.02328] | 0.00240 [−0.01729, 0.02264] | 0.00141 [−0.01785, 0.02048] |
| Left → Left vs flip | 0.00000 [−0.00104, 0.00102] | −0.00051 [−0.00156, 0.00060] | 0.00063 [−0.00038, 0.00170] | 0.00125 [0.00016, 0.00235] |
| Left → Left vs erase | 0.00079 [−0.00053, 0.00211] | 0.00021 [−0.00105, 0.00147] | 0.00083 [−0.00037, 0.00206] | 0.00030 [−0.00108, 0.00165] |
| Left → Left vs flip on Earlier | 0.00858 [−0.00215, 0.01969] | −0.01374 [−0.02538, −0.00268] | 0.00156 [−0.00981, 0.01251] | 0.00864 [−0.00566, 0.02278] |
| Left → Left vs erase on Earlier | 0.00526 [−0.00791, 0.01848] | −0.00708 [−0.01895, 0.00470] | 0.00093 [−0.01488, 0.01692] | 0.01136 [−0.00540, 0.02878] |
| Left → Right vs flip | −0.00037 [−0.00123, 0.00051] | 0.00031 [−0.00046, 0.00109] | −0.00044 [−0.00137, 0.00051] | 0.00013 [−0.00072, 0.00098] |
| Left → Right vs erase | −0.00052 [−0.00177, 0.00071] | 0.00035 [−0.00073, 0.00147] | −0.00011 [−0.00134, 0.00115] | −0.00107 [−0.00224, 0.00008] |
| Left → Right vs flip on Earlier | −0.00024 [−0.00751, 0.00739] | 0.00169 [−0.00623, 0.00954] | −0.00964 [−0.02706, 0.00365] | −0.00088 [−0.01097, 0.00959] |
| Left → Right vs erase on Earlier | −0.00030 [−0.01548, 0.01379] | 0.00776 [−0.00659, 0.02319] | −0.01280 [−0.03353, 0.00476] | −0.00619 [−0.01982, 0.00675] |

The interventions did reach the packet. As a descriptive
check we compared the first 28 bits and verified that the
remaining 196 literal bits were identical. On the primary
task Flip changed **16.16 / 15.72 / 16.16 / 16.03%**
of packets, averaging .172 to .176 changed signs per
packet. Erase changed **20.58 / 19.47 / 19.10 / 19.75%**.
A change in the wire representation alone gives little
information about prediction quality.

To reproduce this diagnostic with NumPy and the output
directory as the Path `out`, run the following after
`make verify`.

```python
import numpy as np

for name in ("base", "other", "novel", "fresh"):
    def bits(treatment):
        f = out / (name + "RightTreeRight" + treatment + ".bin")
        return np.unpackbits(np.fromfile(f, "u1")).reshape(8192, 224)
    for change in ("Flip", "Erase"):
        altered = bits("") != bits(change)
        assert not altered[:, 28:].any()
        print(name, change, altered.any(1).mean(), altered.sum(1).mean())
```

## Comparisons with the original short and deep schedule

These rows compare to [F491 Quarter](../00491-subword-edgemix/README.md)
using the same test grouping, as in F501. That model
had no triple practice and no count inputs. No comparison
showed a reliable improvement on all four panels, either
overall or on Earlier.

| Train → test | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Right → Right | −0.00073 [−0.00229, 0.00076] | 0.00012 [−0.00144, 0.00162] | −0.00080 [−0.00226, 0.00067] | 0.00084 [−0.00069, 0.00236] |
| Right → Right on Earlier | 0.01195 [−0.00658, 0.03032] | 0.00484 [−0.01315, 0.02250] | 0.01031 [−0.00482, 0.02561] | 0.02101 [0.00283, 0.03934] |
| Right → Left | 0.00143 [−0.00013, 0.00294] | −0.00126 [−0.00284, 0.00028] | −0.00020 [−0.00171, 0.00132] | 0.00075 [−0.00078, 0.00224] |
| Right → Left on Earlier | 0.00338 [−0.01230, 0.02002] | −0.00056 [−0.01635, 0.01512] | 0.01390 [−0.00538, 0.03256] | −0.00994 [−0.02752, 0.00789] |
| Left → Left | 0.00187 [0.00029, 0.00346] | −0.00004 [−0.00171, 0.00156] | 0.00203 [0.00047, 0.00364] | 0.00193 [0.00025, 0.00363] |
| Left → Left on Earlier | −0.01369 [−0.03090, 0.00335] | −0.02371 [−0.04017, −0.00685] | 0.00674 [−0.01233, 0.02589] | −0.00918 [−0.02770, 0.00909] |
| Left → Right | −0.00008 [−0.00156, 0.00145] | 0.00022 [−0.00123, 0.00172] | −0.00076 [−0.00238, 0.00083] | −0.00104 [−0.00265, 0.00045] |
| Left → Right on Earlier | 0.00641 [−0.01219, 0.02616] | −0.00527 [−0.02101, 0.01072] | −0.01289 [−0.03325, 0.00595] | −0.00724 [−0.02358, 0.00941] |

Absolute costs below use bits per subword, lower is better.

| Model | All | Earlier |
| --- | ---: | ---: |
| Dedicated Short | 3.08737 / 3.07148 / 3.08206 / 3.11377 | 6.02904 / 6.32163 / 6.26974 / 6.59949 |
| Quarter Right | 3.08213 / 3.06813 / 3.07515 / 3.10863 | 5.96114 / 6.26743 / 6.19132 / 6.54436 |
| Quarter Left | 3.08610 / 3.07314 / 3.08271 / 3.11297 | 5.83628 / 6.16001 / 6.14419 / 6.41292 |
| Right short | 3.09173 / 3.07641 / 3.08338 / 3.11711 | 6.03656 / 6.34452 / 6.28506 / 6.61827 |
| Left short | 3.09134 / 3.07645 / 3.08402 / 3.11777 | 6.03336 / 6.35883 / 6.28322 / 6.63093 |
| Right → Right | 3.08286 / 3.06801 / 3.07595 / 3.10780 | 5.94919 / 6.26259 / 6.18101 / 6.52335 |
| Right → Left | 3.08467 / 3.07440 / 3.08291 / 3.11223 | 5.83290 / 6.16057 / 6.13029 / 6.42286 |
| Left → Left | 3.08422 / 3.07318 / 3.08068 / 3.11104 | 5.84997 / 6.18372 / 6.13745 / 6.42211 |
| Left → Right | 3.08221 / 3.06791 / 3.07591 / 3.10968 | 5.95473 / 6.27270 / 6.20421 / 6.55160 |

## Retention on two and four leaves

Left practice passed every original gate. Right practice
passed both closeness checks and the short retention test.
It missed the full four-leaf utility gate on shard 40,
saving .00949 against Broken where .01 was required. The
interval was [.00595, .01301]. This is a point miss under
the preregistered rule. It does not establish that adding
counts damaged four-leaf performance.

Use the three original panels. The first nine rows in each
table are **four-leaf savings**. Require .01 overall
against dedicated and frozen Short, Latest, Broken and
pair displacement. Require .10 on Old against Short,
Latest and pair displacement, and on First against
displacing A. All required lower bounds must exceed zero.

The final four rows are **penalties**, positive when worse.
Require upper penalties below .01 at two leaves against
both short references. At four leaves require below .005
against [F487 Tree](../00487-subword-edgelevel/README.md)
and .01 against its Direct alternative.

| Right practice | F348 | Shard 44 | Shard 40 |
| --- | ---: | ---: | ---: |
| Short | 0.01105 [0.00745, 0.01472] | 0.01192 [0.00831, 0.01561] | 0.01100 [0.00735, 0.01454] |
| Frozen Short | 0.02162 [0.01738, 0.02576] | 0.01910 [0.01501, 0.02336] | 0.01860 [0.01460, 0.02249] |
| Latest | 0.01333 [0.00973, 0.01697] | 0.01351 [0.00985, 0.01713] | 0.01312 [0.00950, 0.01671] |
| Broken | 0.01059 [0.00704, 0.01425] | 0.01244 [0.00875, 0.01614] | 0.00949 [0.00595, 0.01301] |
| PairSwap | 0.17962 [0.17240, 0.18702] | 0.18896 [0.18110, 0.19687] | 0.18036 [0.17260, 0.18758] |
| Short on Old | 0.15194 [0.12141, 0.18335] | 0.16611 [0.13406, 0.19831] | 0.17124 [0.13920, 0.20328] |
| Latest on Old | 0.16688 [0.13552, 0.19872] | 0.16116 [0.12897, 0.19363] | 0.18921 [0.15662, 0.22228] |
| PairSwap on Old | 0.41573 [0.36186, 0.47459] | 0.46519 [0.40691, 0.52703] | 0.40985 [0.35710, 0.46501] |
| FirstSwap on First | 0.13329 [0.08094, 0.18605] | 0.14690 [0.09529, 0.20064] | 0.13669 [0.08987, 0.18426] |
| Short penalty | 0.00436 [0.00164, 0.00710] | 0.00493 [0.00218, 0.00767] | 0.00132 [−0.00138, 0.00400] |
| Frozen short penalty | −0.00620 [−0.00943, −0.00302] | −0.00225 [−0.00552, 0.00108] | −0.00628 [−0.00956, −0.00306] |
| Tree penalty | 0.00038 [−0.00138, 0.00219] | −0.00121 [−0.00299, 0.00067] | 0.00113 [−0.00075, 0.00292] |
| Direct penalty | 0.00294 [0.00009, 0.00568] | 0.00181 [−0.00102, 0.00461] | 0.00424 [0.00143, 0.00714] |

| Left practice | F348 | Shard 44 | Shard 40 |
| --- | ---: | ---: | ---: |
| Short | 0.01143 [0.00796, 0.01492] | 0.01096 [0.00754, 0.01442] | 0.01207 [0.00859, 0.01546] |
| Frozen Short | 0.02200 [0.01786, 0.02602] | 0.01814 [0.01412, 0.02219] | 0.01967 [0.01571, 0.02346] |
| Latest | 0.01354 [0.01005, 0.01697] | 0.01466 [0.01105, 0.01815] | 0.01463 [0.01118, 0.01802] |
| Broken | 0.01323 [0.00974, 0.01671] | 0.01330 [0.00977, 0.01677] | 0.01166 [0.00815, 0.01515] |
| PairSwap | 0.15230 [0.14544, 0.15918] | 0.15862 [0.15154, 0.16590] | 0.15591 [0.14889, 0.16262] |
| Short on Old | 0.13384 [0.10360, 0.16460] | 0.14653 [0.11712, 0.17684] | 0.15056 [0.12103, 0.18102] |
| Latest on Old | 0.14329 [0.11290, 0.17526] | 0.15404 [0.12331, 0.18550] | 0.15568 [0.12474, 0.18791] |
| PairSwap on Old | 0.34304 [0.29105, 0.39667] | 0.38669 [0.33353, 0.44238] | 0.37609 [0.32612, 0.42857] |
| FirstSwap on First | 0.10364 [0.05709, 0.15090] | 0.12844 [0.08013, 0.17961] | 0.12343 [0.08000, 0.16627] |
| Short penalty | 0.00397 [0.00119, 0.00678] | 0.00497 [0.00222, 0.00774] | 0.00196 [−0.00075, 0.00474] |
| Frozen short penalty | −0.00659 [−0.00991, −0.00331] | −0.00221 [−0.00544, 0.00110] | −0.00564 [−0.00885, −0.00236] |
| Tree penalty | 0.00000 [−0.00174, 0.00184] | −0.00025 [−0.00207, 0.00164] | 0.00006 [−0.00181, 0.00193] |
| Direct penalty | 0.00256 [−0.00022, 0.00528] | 0.00277 [0.00000, 0.00552] | 0.00317 [0.00047, 0.00597] |

## Count intervention

A merge takes two Q4 messages. Each message represents
one or two consecutive 48-subword passages. Let x and y
be the input vectors, and let a and b be the numbers of
passages beneath them. Before GELU and normalization the
first hidden vector becomes

```
W [x, y] + bias + (a − 1) u + (b − 1) v
```

The 512-dimensional columns u and v start at zero. All
existing weights start exactly as in [F501](../00501-subword-edgepractice/README.md).
That study's 322,076 trainable parameters become 323,100.
The two original language models, writer and leaf compressor
remain frozen. Calls joining two leaves receive a zero
offset. The shared parent has the same rule at every depth.

| Merge inputs | Counts | Added offset |
|---|---|---|
| Two leaves | 1, 1 | None |
| Leaf followed by pair | 1, 2 | v |
| Pair followed by leaf | 2, 1 | u |
| Two pairs | 2, 2 | u + v |

The tested tree shapes determine both counts. The count
projection adds work and 1,024 parameters. It requires no
per-example count field for these fixed topologies. An
irregular tree may need to store or recompute that metadata.
Individual leaf and intermediate records each cost 14 bytes,
with 28 coordinates of four bits each. Evaluation reads the
actual stored records before the next operation. The final
packet sends 28 hard signs and 14 literal IDs at 14 bits
each. That costs 28 bytes and 16 reader positions. Retaining
all leaves, intermediates and the packet costs 56, 84 or
112 bytes for two, three or four leaves.

## Matched training and cases

Use all [F501 practice settings](../00501-subword-edgepractice/README.md#what-each-fit-practiced).
Each fit uses exactly 4,096 updates on 256 examples. In
every batch 32 examples use two leaves, 32 use one specific
three-leaf grouping and 192 use four leaves. The assignment
uses paired rows half a batch apart with PCG64 seed 4911.
The schedule is identical across fits and matches the
archived F501 schedule. Three parent calls are computed
on every example. Unused paths have no gradient. Use
AdamW with gradient norm limit one, warm up to .0005 in
128 steps and apply cosine decay to .00005. Score one
forecast of eight subwords per case, 8,388,608 supervised
targets per fit. Use terminal weights only.

Each practice shape has three fits. Latest substitutes C
for B on triples and C,D for A,B on four leaves during
both training and testing. Broken trains with B or A,B
from the corresponding donor, then receives intact inputs
at evaluation. Controls have exactly the same supplied
counts as the intact model. The short rows use C,D in
all fits. No shape is chosen per example at evaluation.

All panels are familiar open data. The closed exam stayed
sealed. A held-out grouping here is a shape absent from
the specified fit's training objective. There is one
initialization and one training order. No tuning on the
report panels occurred. F348 retains the eight training
matches described in [F497](../00497-subword-edgefill/README.md#cases-and-setup).

Use the original F497 three-leaf masks. Earlier targets
contain an ASCII letter, occur at most 400,000 times in
training, occur in B and are absent from C,D, the suffix,
previous answers and the donor's B. Apply the analogous
rules to C and D. New excludes all 158 available source
IDs, prior answers and donor B. Neither forecasts nor
masks in this task use A. The original four-leaf test
uses [F487's Old and First masks](../00487-subword-edgelevel/README.md#cases-and-checks)
on three panels.

## Verification

Before fitting, check the archived F501 costs, raw scores,
decisions and schedules. Replay F487 and F497 references.
Verify the ordered training features, byte formats, causal
scoring, six disposable updates, zero-projection parity
with the matching F501 routes, distinct gradients through
both count columns and zero gradient on omitted passages.
All checks passed.

Require at least 100 targets per three-leaf slice per
panel. Earlier counts were 986 / 1,088 / 1,051 / 1,060.
The 158 raw IDs had to save .005 over 110 overall and
.20 over both 110 and donor replacement on Earlier with
positive lower bounds. The full set passed.

| Raw158 savings over | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Raw110 | 0.06188 [0.05708, 0.06688] | 0.07046 [0.06518, 0.07586] | 0.06662 [0.06137, 0.07204] | 0.07113 [0.06597, 0.07643] |
| Raw110 on Earlier | 1.71986 [1.55541, 1.89583] | 2.00073 [1.82243, 2.18538] | 1.84681 [1.68786, 2.01737] | 1.95553 [1.78451, 2.13941] |
| Donor B on Earlier | 1.95098 [1.77673, 2.13780] | 2.21811 [2.03067, 2.41495] | 2.07728 [1.90289, 2.25986] | 2.21774 [2.03248, 2.41561] |

On the 512 separate pilots every fit had to save .02
against displacing the whole root, for all three
practiced sizes at 1,024 and 4,096 updates. The minimum
observed gain was .42204. Update and pilot times on a
4090 ranged from 17.33 to 18.54 seconds, excluding feature
preparation, final evaluation and verification. The timing
does not support a comparison across studies.

For reproduction use source commit `9c33b68b` on a 4090
with the verified F501 dependencies and a fresh `OUT`.
Run `make test preflight` here. Inspect the admission
evidence and run `make run verify`. Six focused tests,
both shared suites, fresh terminal replay and the
independent CPU audit passed.

The test gives a negative result for a specific additive
count signal with one training order. Other forms of size
conditioning, additional practice or a wider message may
behave differently. An informative next test would measure
what a reader can recover from all three Q4 leaf records
directly before spending more runs on the shared merge.
