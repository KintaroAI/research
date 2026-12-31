# F491 · Practicing two depths protects both

**Mixed practice passed. Transfer to three leaves missed.**
· [Plan](../tasks/00479-subword-edgemix.md)
· [Gates](../tasks/00479-subword-edgemix.json)
· [Study](../dev/subword_edgemix.py)
· [Training](../dev/edgemix_fit.py)
· [Packets](../dev/edgemix_io.py)
· [Scoring](../dev/edgemix_score.py)
· [Tests](../dev/test_subword_edgemix.py)
· [CPU audit](../dev/audit491.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00491/001_edgemix/verified.json)

One shared merge learned to use either two or four
48-subword passages. Give it the short case **one time in
four**. The longer case still saved **.01131 / .01115 /
.01204 bits per predicted subword** against a model given
as many updates on the short task alone. The short case
stayed within .01 of that specialist on all three panels.
The worst upper cost penalty fell from .01154 with
[all-deep practice](../00487-subword-edgelevel/README.md)
to **.00776**. Both depths use the same 28-byte packet
and 16 reader positions.

There is evidence for protecting the practiced operations.
Neither way of combining an unmatched third passage with
a pair passed the independent transfer test. One ordering
helped on words found in the oldest passage but did little
overall. The other had more consistent overall gains but
used that oldest passage less effectively.

## Four leaves at the same training budget

All triples give **F348 / shard 44 / shard 40**. Each
panel has 8,192 stories with eight teacher-forced answers.
Costs are bits per predicted subword. In savings tables,
positive favors the tested treatment. Brackets give paired
95% bootstrap intervals.

The comparison to dedicated Short matters because the same
weights on just the latest pair make a weaker baseline.
Quarter cleared .01 overall against both short references,
Latest, Broken and PairSwap. On Old targets it cleared .10
against Short, Latest and PairSwap. On First targets it
cleared .10 against FirstSwap. All required lower bounds
exceeded zero. Old identifies earlier repeats from either
of the two oldest passages and First isolates the oldest.

| Four-leaf savings over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Dedicated Short | 0.01131 [0.00777, 0.01491] | 0.01115 [0.00756, 0.01473] | 0.01204 [0.00858, 0.01552] |
| Frozen Short | 0.02188 [0.01779, 0.02599] | 0.01833 [0.01417, 0.02243] | 0.01964 [0.01571, 0.02348] |
| Matched Latest | 0.01257 [0.00899, 0.01614] | 0.01350 [0.00986, 0.01713] | 0.01380 [0.01041, 0.01723] |
| Matched Broken | 0.01113 [0.00761, 0.01463] | 0.01178 [0.00828, 0.01530] | 0.01077 [0.00736, 0.01419] |
| PairSwap | 0.16679 [0.15967, 0.17421] | 0.17454 [0.16702, 0.18197] | 0.16985 [0.16232, 0.17703] |
| Short on Old | 0.15604 [0.12523, 0.18832] | 0.14955 [0.11798, 0.18123] | 0.15726 [0.12642, 0.18939] |
| Latest on Old | 0.16061 [0.13012, 0.19308] | 0.15534 [0.12225, 0.18911] | 0.17651 [0.14342, 0.21110] |
| PairSwap on Old | 0.40369 [0.35022, 0.45982] | 0.42962 [0.37204, 0.49182] | 0.40106 [0.34658, 0.45620] |
| FirstSwap on First | 0.14163 [0.09203, 0.19296] | 0.13342 [0.07906, 0.18790] | 0.13461 [0.08951, 0.18115] |
| Own short path | 0.01465 [0.01099, 0.01828] | 0.01620 [0.01275, 0.01972] | 0.01238 [0.00901, 0.01576] |

PairSwap substitutes both oldest passages at evaluation.
FirstSwap substitutes only the oldest. Both are interventions
on the same trained model. The large cost of displacement
alone would overstate the benefit of keeping the original
message.

## Retention and improvement

Here **positive penalties mean worse predictions**. Require
upper bounds below .01 against both short references and
against Direct, and below .005 against the all-deep Tree.
Direct reads all four Q4 records in one operation with
28,672 additional weights. All four limits held. Direct
still had lower measured cost.

| Quarter penalty against | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Frozen Short at two leaves | −0.00722 [−0.01039, −0.00419] | −0.00213 [−0.00517, 0.00106] | −0.00725 [−0.01038, −0.00403] |
| Dedicated Short at two leaves | 0.00334 [0.00051, 0.00614] | 0.00505 [0.00239, 0.00776] | 0.00035 [−0.00242, 0.00305] |
| Tree at four leaves | 0.00012 [−0.00169, 0.00192] | −0.00044 [−0.00233, 0.00139] | 0.00010 [−0.00176, 0.00194] |
| Direct at four leaves | 0.00268 [−0.00019, 0.00547] | 0.00257 [−0.00028, 0.00552] | 0.00321 [0.00038, 0.00604] |

The short path improved over all-deep practice and over
merely omitting the same examples. Each lower bound
exceeded zero. The gains are small, and the independent
assignment repeat missed this stronger improvement test.
Both passed the practical retention limits.

| Quarter savings over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Tree at two leaves | 0.00183 [0.00031, 0.00331] | 0.00356 [0.00198, 0.00511] | 0.00257 [0.00111, 0.00400] |
| Omit at two leaves | 0.00239 [0.00083, 0.00400] | 0.00237 [0.00071, 0.00401] | 0.00401 [0.00249, 0.00554] |
| Omit at four leaves | −0.00041 [−0.00231, 0.00142] | −0.00030 [−0.00226, 0.00161] | 0.00176 [−0.00006, 0.00367] |
| Tree on Old at four leaves | 0.00133 [−0.01370, 0.01632] | −0.00404 [−0.01952, 0.01142] | −0.01138 [−0.02668, 0.00428] |
| Tree on New at four leaves | 0.00193 [−0.00147, 0.00534] | 0.00009 [−0.00307, 0.00324] | 0.00030 [−0.00290, 0.00358] |
| Tree on Old at two leaves | 0.01044 [−0.00190, 0.02250] | 0.01572 [0.00238, 0.02831] | −0.00697 [−0.01907, 0.00481] |
| Tree on New at two leaves | 0.00257 [−0.00047, 0.00558] | 0.00338 [0.00078, 0.00617] | 0.00184 [−0.00072, 0.00449] |
| Short on New at four leaves | −0.00227 [−0.00853, 0.00412] | −0.00362 [−0.00963, 0.00246] | −0.00404 [−0.00981, 0.00189] |

New targets are absent from the source. There is no clear
benefit on them against the dedicated short baseline.
Combined with the larger Old savings, this points to
reuse of prior subwords. These probes do not establish
a general semantic representation.

## How much short practice?

Eighth and Repeat also passed all practical gates. With
Half the short task was closer to dedicated Short. The
four-leaf gains on shards 44 and 40 fell below .01 against
both Short and Broken. The assignment repeat and fractions
are secondary checks.

| Fraction | Four-leaf cost | Two-leaf cost | Latest cost | Broken cost |
|---|---:|---:|---:|---:|
| Eighth | 3.07609 / 3.06047 / 3.07106 | 3.09146 / 3.07700 / 3.08427 | 3.08961 / 3.07378 / 3.08384 | 3.08803 / 3.07363 / 3.08116 |
| Quarter | 3.07606 / 3.06033 / 3.07003 | 3.09071 / 3.07653 / 3.08241 | 3.08863 / 3.07383 / 3.08383 | 3.08719 / 3.07210 / 3.08080 |
| Repeat | 3.07510 / 3.06041 / 3.07079 | 3.09135 / 3.07713 / 3.08405 | 3.08906 / 3.07258 / 3.08407 | 3.08741 / 3.07168 / 3.08100 |
| Half | 3.07654 / 3.06272 / 3.07234 | 3.08857 / 3.07485 / 3.08222 | 3.08981 / 3.07420 / 3.08321 | 3.08666 / 3.06941 / 3.07914 |

| Reference | Overall | First answer | Old | First | New |
|---|---:|---:|---:|---:|---:|
| FrozenShort | 3.09793 / 3.07866 / 3.08966 | 3.12754 / 3.05990 / 3.09119 | 6.15968 / 6.46492 / 6.28525 | 6.30073 / 6.58965 / 6.25803 | 4.22196 / 4.09507 / 4.14458 |
| Frozen | 3.09388 / 3.07545 / 3.08635 | 3.12219 / 3.06185 / 3.09811 | 5.99780 / 6.33054 / 6.13354 | 6.18349 / 6.49994 / 6.14645 | 4.23676 / 4.11174 / 4.15578 |
| Short | 3.08737 / 3.07148 / 3.08206 | 3.11713 / 3.05467 / 3.08829 | 6.15476 / 6.46782 / 6.27692 | 6.26195 / 6.60475 / 6.23011 | 4.20791 / 4.08124 / 4.12761 |
| Direct | 3.07338 / 3.05775 / 3.06682 | 3.10048 / 3.03448 / 3.07067 | 6.00088 / 6.32992 / 6.10336 | 6.13729 / 6.47134 / 6.05935 | 4.21106 / 4.08162 / 4.12950 |
| Tree | 3.07594 / 3.06077 / 3.06993 | 3.10331 / 3.04003 / 3.07397 | 6.00005 / 6.31422 / 6.10828 | 6.13589 / 6.47848 / 6.09820 | 4.21211 / 4.08495 / 4.13196 |
| TreeShort | 3.09254 / 3.08009 / 3.08498 | 3.12519 / 3.06251 / 3.09043 | 6.18874 / 6.50966 / 6.27849 | 6.31233 / 6.64221 / 6.22532 | 4.21164 / 4.08882 / 4.13036 |
| OmitTree | 3.07564 / 3.06003 / 3.07178 | 3.10335 / 3.04027 / 3.08125 | 6.00214 / 6.30512 / 6.10534 | 6.15120 / 6.46051 / 6.09733 | 4.21017 / 4.08516 / 4.13287 |
| OmitTreeShort | 3.09310 / 3.07890 / 3.08642 | 3.12584 / 3.06237 / 3.09328 | 6.18093 / 6.51126 / 6.27928 | 6.31035 / 6.64485 / 6.21421 | 4.21238 / 4.08727 / 4.13157 |

Names ending in Short use that model's two-leaf path.
Short alone is the dedicated model. Frozen is the original
model run recursively. All fits and all intervals are in
the verified scores.

| Secondary checks | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Eighth savings over Short | 0.01129 [0.00768, 0.01494] | 0.01101 [0.00742, 0.01467] | 0.01100 [0.00741, 0.01448] |
| Eighth savings over Broken | 0.01194 [0.00824, 0.01558] | 0.01316 [0.00950, 0.01681] | 0.01010 [0.00648, 0.01355] |
| Eighth penalty at two leaves vs Short | 0.00409 [0.00118, 0.00690] | 0.00552 [0.00273, 0.00842] | 0.00221 [−0.00064, 0.00506] |
| Eighth savings at two leaves over Tree | 0.00108 [−0.00017, 0.00235] | 0.00310 [0.00173, 0.00448] | 0.00071 [−0.00052, 0.00189] |
| Repeat savings over Short | 0.01227 [0.00872, 0.01584] | 0.01107 [0.00752, 0.01461] | 0.01127 [0.00768, 0.01482] |
| Repeat savings over Broken | 0.01231 [0.00878, 0.01576] | 0.01127 [0.00783, 0.01481] | 0.01021 [0.00670, 0.01366] |
| Repeat penalty at two leaves vs Short | 0.00398 [0.00116, 0.00679] | 0.00565 [0.00289, 0.00839] | 0.00198 [−0.00077, 0.00477] |
| Repeat savings at two leaves over Tree | 0.00120 [−0.00031, 0.00269] | 0.00297 [0.00144, 0.00454] | 0.00093 [−0.00056, 0.00233] |
| Half savings over Short | 0.01083 [0.00731, 0.01442] | 0.00876 [0.00532, 0.01234] | 0.00972 [0.00634, 0.01324] |
| Half savings over Broken | 0.01012 [0.00683, 0.01331] | 0.00669 [0.00356, 0.00995] | 0.00679 [0.00382, 0.00996] |
| Half penalty at two leaves vs Short | 0.00120 [−0.00147, 0.00378] | 0.00337 [0.00078, 0.00598] | 0.00016 [−0.00236, 0.00270] |
| Half savings at two leaves over Tree | 0.00397 [0.00212, 0.00581] | 0.00524 [0.00328, 0.00722] | 0.00276 [0.00087, 0.00452] |

## An unfamiliar tree with three leaves

Discard the oldest passage A. Preserve the order of B, C
and D and the 14 most recent literal IDs. The Left shape
first merges B and C, then combines that message with D.
Right first merges C and D, then combines B with that pair.
Each uses a 14-byte intermediate record and the same
28-byte final packet. All messages come from the same
parent, without additional updates.

The independent threshold required .005 overall and
.10 on Earlier against each of three controls, with
positive lower bounds. Earlier identifies repeats only
seen in B. Neither shape met all thresholds for **any**
of the eight models. The costs below give all three
panels per shape. The final three columns are Right cost
minus Left cost. Negative favors Right.

| Model | Left | Right | Difference F348 | Difference 44 | Difference 40 |
|---|---:|---:|---:|---:|---:|
| Frozen | 3.09775 / 3.08057 / 3.09372 | 3.09554 / 3.07663 / 3.08780 | −0.00221 [−0.00537, 0.00083] | −0.00394 [−0.00714, −0.00068] | −0.00592 [−0.00907, −0.00285] |
| Short | 3.09472 / 3.08016 / 3.09210 | 3.09074 / 3.07528 / 3.08694 | −0.00398 [−0.00724, −0.00082] | −0.00489 [−0.00804, −0.00172] | −0.00516 [−0.00843, −0.00193] |
| Tree | 3.08676 / 3.07495 / 3.08303 | 3.08188 / 3.06965 / 3.07668 | −0.00489 [−0.00826, −0.00177] | −0.00529 [−0.00849, −0.00194] | −0.00635 [−0.00963, −0.00295] |
| OmitTree | 3.08814 / 3.07440 / 3.08440 | 3.08360 / 3.06932 / 3.07850 | −0.00454 [−0.00795, −0.00127] | −0.00508 [−0.00834, −0.00171] | −0.00590 [−0.00932, −0.00244] |
| EighthTree | 3.08489 / 3.07312 / 3.08291 | 3.08193 / 3.06832 / 3.07704 | −0.00296 [−0.00628, 0.00026] | −0.00480 [−0.00792, −0.00154] | −0.00587 [−0.00916, −0.00250] |
| QuarterTree | 3.08610 / 3.07314 / 3.08271 | 3.08213 / 3.06813 / 3.07515 | −0.00396 [−0.00742, −0.00077] | −0.00501 [−0.00819, −0.00168] | −0.00756 [−0.01088, −0.00426] |
| RepeatTree | 3.08579 / 3.07324 / 3.08415 | 3.08148 / 3.06826 / 3.07670 | −0.00432 [−0.00754, −0.00121] | −0.00498 [−0.00812, −0.00164] | −0.00745 [−0.01066, −0.00419] |
| HalfTree | 3.08596 / 3.07294 / 3.08332 | 3.08185 / 3.06828 / 3.07610 | −0.00412 [−0.00736, −0.00101] | −0.00466 [−0.00778, −0.00142] | −0.00722 [−0.01034, −0.00412] |

For Quarter, Right helped overall against its own
short computation. It saved only .00335 against dedicated
Short on shard 44 and fell short of .10 on Earlier
against both short references across the panels. Left
passed the Earlier threshold but had no clear overall
advantage against dedicated Short. These tradeoffs
suggest checking whether presenting a single leaf and
a merged pair to the same parent misweights the evidence.

| Quarter savings over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Left vs own short | 0.00461 [0.00073, 0.00842] | 0.00338 [−0.00041, 0.00729] | −0.00030 [−0.00413, 0.00356] |
| Left vs Short | 0.00127 [−0.00256, 0.00498] | −0.00167 [−0.00541, 0.00209] | −0.00065 [−0.00444, 0.00319] |
| Left vs donor B | 0.07797 [0.07231, 0.08349] | 0.07875 [0.07315, 0.08438] | 0.08020 [0.07480, 0.08573] |
| Left vs own short on Earlier | 0.19403 [0.14755, 0.24128] | 0.18903 [0.13887, 0.23942] | 0.14695 [0.10006, 0.19437] |
| Left vs Short on Earlier | 0.19276 [0.14760, 0.23946] | 0.16162 [0.11479, 0.20939] | 0.12554 [0.07762, 0.17306] |
| Left vs donor B on Earlier | 0.31005 [0.24949, 0.37094] | 0.28598 [0.22727, 0.34581] | 0.28195 [0.21987, 0.34677] |
| Right vs own short | 0.00858 [0.00644, 0.01066] | 0.00840 [0.00631, 0.01052] | 0.00726 [0.00518, 0.00940] |
| Right vs Short | 0.00524 [0.00241, 0.00801] | 0.00335 [0.00063, 0.00613] | 0.00691 [0.00416, 0.00969] |
| Right vs donor B | 0.03565 [0.03196, 0.03925] | 0.03740 [0.03356, 0.04139] | 0.03811 [0.03438, 0.04186] |
| Right vs own short on Earlier | 0.06917 [0.04748, 0.09271] | 0.08161 [0.05598, 0.10849] | 0.09982 [0.07356, 0.12872] |
| Right vs Short on Earlier | 0.06790 [0.03717, 0.09945] | 0.05420 [0.02268, 0.08709] | 0.07842 [0.04375, 0.11440] |
| Right vs donor B on Earlier | 0.09770 [0.06346, 0.13431] | 0.13816 [0.10117, 0.17733] | 0.14161 [0.10020, 0.18440] |

## What changed

Start every arm at [F477 Soft28](../00477-subword-edgewidth/README.md).
Keep [F484's four-bit leaf messages](../00484-subword-edgepack/README.md)
frozen, along with the F440 writer and language models A and
B. In chronological order call the four 48-ID leaves A, B, C
and D. Let M be the shared parent operation. Each leaf sends
28 signed coordinates rounded to four bits. Each intermediate
merge repeats the same rounding. At the final merge send
only 28 hard signs to the receiver.

The all-deep [F487 tree](../00487-subword-edgelevel/README.md)
predicts from `M(M(A,B),M(C,D))`. Here selected training rows
send C and D directly into the last merge. On such rows both
internal merges are computed and receive no gradients.
Every intact schedule has the same three parent calls, one
forecast, eight scored subwords per row and a total of
**8,388,608 scored subwords** across 4,096 updates. The
trainable parent and receiver still have 322,076 parameters.
No actor sees a depth flag, bracket hint or future answers.

For every batch of 256, permute the first 128 row numbers,
select the first 32 and include their partners 128 rows away
to get 64 shallow rows. Eighth and Half select the first
16 and 64 pairs of that same permutation. Repeat changes
only the assignment seed. For Latest, the deep forecasts
duplicate C, D in place of A, B during training and testing.
Broken replaces A, B with the corresponding pair from halfway
around the training batch, then receives genuine pairs at
test. Mirroring assignments keeps donors at the same depth.

Omit removes the Quarter shallow rows from the objective
and normalizes the remaining loss by 192 deep rows. It keeps
the same operations and updates, with 6,291,456 scored
subwords. It helps check whether merely removing those
deep examples explains any improvement.

Use the identical 1,048,576 F487 training windows and the
same order. Use AdamW with gradient norm limit one. Warm
up for 128 updates to .0005 and decay by cosine to .00005.
Compare terminal checkpoints. A forecast always reads
back the intermediate bytes and the final 28-byte packet
at evaluation. The receiver consumes two decoded positions
and 14 literal IDs of 14 bits each. Two leaves plus their
packet take 56 bytes if retained, three leaves plus one
intermediate and the packet take 84 bytes, and four leaves
plus two intermediates and the packet take 112 bytes.

## Interpretation and checks

All comparisons use F487's three open panels, including its
eight original exact training matches on F348. One starting
model and one training order are shared. Repeat checks
sensitivity to assignment, with no independent initialization.
No new corpus or closed exam was used. Confidence intervals
resample 5,000 sets of whole donor pairs with PCG64 seed 4872.
Each partner is half a panel away. Secondary assignments and
three-leaf comparisons are exploratory.

Old targets occur in the first 96 source IDs, absent from
the remaining 110 and the donor's first 96. First targets
occur in A, absent from the remaining 158 and donor A.
Earlier targets in the three-leaf test occur in B, absent
from the latest 110 and donor B. A is ignored completely
there. Each of those three slices requires an ASCII letter
and at most 400,000 occurrences in training. New excludes
all 206 source IDs and the donor's first 96. All masks
exclude already supplied answers. Masks are used only
when scoring. For the original panels the counts follow.

| Targets | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Old | 1,791 | 1,912 | 1,889 |
| First | 821 | 840 | 858 |
| Earlier | 986 | 1,088 | 1,051 |
| New | 20,491 | 20,570 | 20,517 |

Before fitting, regenerate all 1,048,576 practice feature
records exactly. Replay F487's full forecasts and original
decision gates. Verify all 13 disposable updates, mirror
pairing, selected paths and zero gradients for omitted
examples. Check raw usefulness of B with at least 100
Earlier targets per panel. Over the last 110 raw IDs
require .005 overall and .20 on Earlier. Also require .20
on Earlier against replacing B. All lower paired bounds
had to exceed zero.

| Raw158 savings over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Raw110 | 0.06188 [0.05708, 0.06688] | 0.07046 [0.06518, 0.07586] | 0.06662 [0.06137, 0.07204] |
| Raw110 on Earlier | 1.71986 [1.55541, 1.89583] | 2.00073 [1.82243, 2.18538] | 1.84681 [1.68786, 2.01737] |
| Donor B on Earlier | 1.95098 [1.77673, 2.13780] | 2.21811 [2.03067, 2.41495] | 2.07728 [1.90289, 2.25986] |

Each fit also had to beat whole-root displacement by at
least .02 on both short and deep forecasts at 1,024 and
4,096 updates, using 512 separate pilots. The minimum
observed gain was .42682 bits. Update and pilot times
were 17.16 to 18.26 seconds per fit on a 4090, excluding
feature preparation, final evaluation and verification.
No speed claim follows.

For reproduction use source commit `8e28a3f3` with verified
F487 dependencies and a fresh `OUT` on a 4090. Run
`make test preflight` and inspect admission evidence.
Then run `make run verify`. Five local tests, both shared
suites, fresh replay and the independent CPU audit passed.

A useful next test would fill the missing fourth slot
with a second reference to an existing leaf. That would
give the same three passages to the familiar balanced
tree, with one additional merge and no new information.
