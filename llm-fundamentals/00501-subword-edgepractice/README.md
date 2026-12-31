# F501 · Practicing one grouping left the three-passage tradeoff intact

**Negative on the practiced and held-out groupings. Both older tasks retained.**
· [Plan](../tasks/00489-subword-edgepractice.md)
· [Gates](../tasks/00489-subword-edgepractice.json)
· [Study](../dev/subword_edgepractice.py)
· [Training](../dev/edgepractice_fit.py)
· [Messages](../dev/edgepractice_io.py)
· [Scoring](../dev/edgepractice_score.py)
· [Tests](../dev/test_subword_edgepractice.py)
· [CPU audit](../dev/audit501.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00501/001_edgepractice/verified.json)

We replaced **131,072 two-passage forecasts** with
three-passage forecasts, keeping the total number of
updates, scored examples and parent calls fixed. The
tree still used two and four passages well. Neither the
practiced nor the unpracticed three-passage arrangement
met both goals on any panel.

The order of the merges still mattered. Given consecutive
passages B, C and D, **Right** combines C and D first,
then combines B with that pair. **Left** combines B and
C first, then combines that pair with D. Under either
training schedule Right had lower average cost on every
panel. Left had lower cost on repeats unique to the
oldest passage on every panel.

The main test gave the model Right practice on one
eighth of its examples, then evaluated Right. Compared
with [F491 Quarter](../00491-subword-edgemix/README.md)
using the same grouping without three-passage practice,
the average improvement was **.00002 to .00118 bits per
subword**, with every interval including zero. Adding
that amount of practice alone gave little evidence of
a reliable improvement.

## Practiced and held-out tasks

Sequences of four numbers use **F348 / shard 44 /
shard 40 / shard 39**. Each panel has 8,192 stories,
eight next-subword targets per story. Savings are in
bits per predicted subword. Positive means lower cost.
Brackets show paired 95% intervals from 5,000 draws of
whole donor pairs using PCG64 seed 4872. Donors are half
a panel apart.

Read each arrow as training shape followed by test shape.
The first row is primary. The second tests transfer to
Left after Right practice. The last two repeat those
tests in reverse. Short is the dedicated model trained
on C and D alone. Earlier measures repeats exclusive to B.

| Train → test | Savings over Short | Savings over Short on Earlier | Panels passed |
| --- | ---: | ---: | ---: |
| Right → Right | 0.00530 / 0.00337 / 0.00704 / 0.00632 | 0.08098 / 0.04922 / 0.08544 / 0.06849 | 0 |
| Right → Left | 0.00227 / −0.00238 / −0.00074 / 0.00040 | 0.19029 / 0.15794 / 0.13613 / 0.17903 | 0 |
| Left → Left | 0.00370 / −0.00085 / 0.00018 / 0.00255 | 0.17891 / 0.15399 / 0.12753 / 0.17710 | 0 |
| Left → Right | 0.00639 / 0.00252 / 0.00609 / 0.00511 | 0.06242 / 0.03812 / 0.07594 / 0.05932 | 0 |

Each row needed at least .005 overall and .10 on Earlier
against each of dedicated Short, the same weights applied
only to C,D, and replacing B with its donor counterpart.
Require positive paired lower bounds throughout.

**Right after Right practice.** The savings over dedicated
Short were positive on every panel, but shard 44 missed
.005 and all four Earlier gains missed .10. Right beat
its own short computation by .00804 to .01007 overall.
Using that baseline alone would overstate the advantage.

| Right after Right practice saves over | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Dedicated Short | 0.00530 [0.00255, 0.00805] | 0.00337 [0.00052, 0.00615] | 0.00704 [0.00419, 0.00985] | 0.00632 [0.00342, 0.00916] |
| Own short | 0.00918 [0.00698, 0.01141] | 0.00877 [0.00661, 0.01095] | 0.00804 [0.00584, 0.01036] | 0.01007 [0.00787, 0.01228] |
| Donor B | 0.04212 [0.03819, 0.04624] | 0.04295 [0.03869, 0.04706] | 0.04561 [0.04141, 0.04965] | 0.04462 [0.04053, 0.04888] |
| Matched Latest | 0.00937 [0.00654, 0.01215] | 0.00667 [0.00384, 0.00947] | 0.01156 [0.00869, 0.01449] | 0.00990 [0.00702, 0.01278] |
| Matched Broken | 0.00890 [0.00574, 0.01198] | 0.00753 [0.00429, 0.01079] | 0.00941 [0.00629, 0.01259] | 0.00945 [0.00610, 0.01280] |
| Short on Earlier | 0.08098 [0.04827, 0.11496] | 0.04922 [0.01712, 0.08286] | 0.08544 [0.05073, 0.12138] | 0.06849 [0.03574, 0.10156] |
| Own short on Earlier | 0.08462 [0.05941, 0.11174] | 0.08016 [0.05351, 0.10685] | 0.10429 [0.07600, 0.13503] | 0.08308 [0.05881, 0.10899] |
| Donor B on Earlier | 0.13101 [0.09137, 0.17481] | 0.14075 [0.10019, 0.18196] | 0.15516 [0.11061, 0.20134] | 0.15865 [0.11249, 0.20515] |
| Latest on Earlier | 0.07260 [0.03714, 0.10810] | 0.03950 [0.00774, 0.07266] | 0.09870 [0.06058, 0.13903] | 0.07493 [0.04294, 0.10752] |
| Broken on Earlier | 0.05667 [0.01999, 0.09499] | 0.05645 [0.02142, 0.09190] | 0.05686 [0.02287, 0.09289] | 0.05168 [0.01330, 0.08998] |
| Quarter | 0.00006 [−0.00122, 0.00136] | 0.00002 [−0.00134, 0.00146] | 0.00012 [−0.00120, 0.00151] | 0.00118 [−0.00021, 0.00252] |
| Quarter on Earlier | 0.01307 [−0.00536, 0.03241] | −0.00498 [−0.02059, 0.01030] | 0.00702 [−0.00711, 0.02136] | 0.01337 [−0.00295, 0.02968] |

**Left held out after Right practice.** Earlier savings
over dedicated Short reached .136 to .190. Overall
savings ranged from −.00238 to .00227. In the other
direction, Right held out after Left practice again
helped on average with smaller Earlier gains. Left
itself remained below .005 overall after practicing it.

The matched controls use the same practice schedule.
Latest repeats recent evidence. Broken trains with
unrelated older evidence. The stronger test required
the same .005 and .10 margins over both of these as
well. None met that test. For both Left evaluations,
overall gains against Broken were small and inconsistent
despite the large apparent gain against Latest.

| Train → test | Latest | Broken | Earlier vs Latest | Earlier vs Broken |
| --- | ---: | ---: | ---: | ---: |
| Right → Right | 0.00937 / 0.00667 / 0.01156 / 0.00990 | 0.00890 / 0.00753 / 0.00941 / 0.00945 | 0.07260 / 0.03950 / 0.09870 / 0.07493 | 0.05667 / 0.05645 / 0.05686 / 0.05168 |
| Right → Left | 0.01945 / 0.01535 / 0.01757 / 0.01948 | 0.00274 / −0.00285 / −0.00306 / 0.00081 | 0.17222 / 0.14707 / 0.14421 / 0.19468 | 0.14295 / 0.12457 / 0.09335 / 0.13009 |
| Left → Left | 0.01715 / 0.01148 / 0.01267 / 0.01708 | 0.00368 / −0.00138 / −0.00057 / 0.00305 | 0.17123 / 0.14809 / 0.11726 / 0.17311 | 0.13517 / 0.11557 / 0.09161 / 0.13353 |
| Left → Right | 0.01121 / 0.00565 / 0.00963 / 0.00761 | 0.01019 / 0.00745 / 0.00954 / 0.00894 | 0.07244 / 0.02976 / 0.06393 / 0.05027 | 0.03776 / 0.04372 / 0.06781 / 0.05877 |

## Did practice itself help?

These savings compare each model with F491 Quarter on
**the same test grouping**. Quarter had exactly the same
four-leaf rows. It spent the additional eighth of the
budget on short practice. To claim improvement require
positive lower bounds on every panel, separately overall
and on Earlier. No comparison cleared that requirement.
Left after Left practice improved overall on F348 and
shard 39, with inconclusive changes on the other panels.

| Train → test | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Right → Right | 0.00006 [−0.00122, 0.00136] | 0.00002 [−0.00134, 0.00146] | 0.00012 [−0.00120, 0.00151] | 0.00118 [−0.00021, 0.00252] |
| Right → Right on Earlier | 0.01307 [−0.00536, 0.03241] | −0.00498 [−0.02059, 0.01030] | 0.00702 [−0.00711, 0.02136] | 0.01337 [−0.00295, 0.02968] |
| Right → Left | 0.00099 [−0.00048, 0.00244] | −0.00071 [−0.00212, 0.00066] | −0.00009 [−0.00153, 0.00141] | −0.00039 [−0.00183, 0.00103] |
| Right → Left on Earlier | −0.00247 [−0.01745, 0.01375] | −0.00367 [−0.02023, 0.01225] | 0.01059 [−0.00460, 0.02602] | −0.00754 [−0.02412, 0.00866] |
| Left → Left | 0.00243 [0.00094, 0.00388] | 0.00081 [−0.00067, 0.00222] | 0.00083 [−0.00067, 0.00230] | 0.00175 [0.00023, 0.00329] |
| Left → Left on Earlier | −0.01386 [−0.02835, 0.00051] | −0.00762 [−0.02367, 0.00907] | 0.00199 [−0.01691, 0.02142] | −0.00946 [−0.02694, 0.00775] |
| Left → Right | 0.00115 [−0.00018, 0.00248] | −0.00083 [−0.00233, 0.00062] | −0.00083 [−0.00229, 0.00061] | −0.00003 [−0.00149, 0.00142] |
| Left → Right on Earlier | −0.00548 [−0.02462, 0.01451] | −0.01608 [−0.03316, 0.00054] | −0.00248 [−0.01744, 0.01205] | 0.00419 [−0.00990, 0.01806] |

For diagnosis, these are point savings over Quarter
by target location. C-only and D-only isolate the middle
and latest passages. New contains subwords absent from
the available context. Intervals and full controls are
in the verified scores.

| Train → test | Earlier | C only | D only | New |
| --- | ---: | ---: | ---: | ---: |
| Right → Right | 0.01307 / −0.00498 / 0.00702 / 0.01337 | 0.00000 / −0.00760 / 0.00605 / 0.01289 | −0.00582 / −0.00522 / −0.01234 / −0.00797 | 0.00051 / −0.00053 / 0.00178 / 0.00163 |
| Right → Left | −0.00247 / −0.00367 / 0.01059 / −0.00754 | 0.00306 / 0.00113 / 0.00533 / −0.00309 | 0.00886 / −0.01108 / −0.00470 / −0.00821 | 0.00049 / 0.00113 / 0.00088 / 0.00042 |
| Left → Left | −0.01386 / −0.00762 / 0.00199 / −0.00946 | −0.00331 / −0.00085 / 0.00326 / −0.00346 | 0.00684 / 0.01186 / 0.00417 / 0.00063 | 0.00310 / 0.00349 / 0.00274 / 0.00437 |
| Left → Right | −0.00548 / −0.01608 / −0.00248 / 0.00419 | −0.01031 / −0.00952 / −0.01316 / −0.00804 | 0.00499 / −0.00380 / 0.01600 / 0.00631 | 0.00215 / 0.00063 / −0.00115 / 0.00049 |

Absolute costs below use bits per subword. Lower is better.

| Model | All | Earlier |
| --- | ---: | ---: |
| Dedicated Short | 3.08737 / 3.07148 / 3.08206 / 3.11377 | 6.02904 / 6.32163 / 6.26974 / 6.59949 |
| Quarter Right | 3.08213 / 3.06813 / 3.07515 / 3.10863 | 5.96114 / 6.26743 / 6.19132 / 6.54436 |
| Quarter Left | 3.08610 / 3.07314 / 3.08271 / 3.11297 | 5.83628 / 6.16001 / 6.14419 / 6.41292 |
| Right short | 3.09125 / 3.07687 / 3.08307 / 3.11752 | 6.03269 / 6.35257 / 6.28858 / 6.61407 |
| Left short | 3.09110 / 3.07693 / 3.08385 / 3.11862 | 6.04020 / 6.35962 / 6.28397 / 6.62770 |
| Right → Right | 3.08207 / 3.06811 / 3.07503 / 3.10745 | 5.94807 / 6.27241 / 6.18429 / 6.53099 |
| Right → Left | 3.08511 / 3.07385 / 3.08280 / 3.11337 | 5.83875 / 6.16368 / 6.13360 / 6.42046 |
| Left → Left | 3.08367 / 3.07233 / 3.08188 / 3.11122 | 5.85014 / 6.16764 / 6.14221 / 6.42238 |
| Left → Right | 3.08099 / 3.06896 / 3.07598 / 3.10866 | 5.96662 / 6.28351 / 6.19380 / 6.54017 |

## Did the original tasks survive?

Yes, for both schedules on the three original panels.
Four passages saved .01022 to .01242 bits over dedicated
Short. The worst upper penalty versus the dedicated
model at two passages was .00820. The four-passage upper
penalties reached .00233 versus the [all-deep Tree](../00487-subword-edgelevel/README.md)
and .00633 versus its Direct alternative. Both schedules
therefore cleared the original [retention tests](../tasks/00479-subword-edgemix.md).
The new practiced task missed its own gate, which prevents
a claim that one shared operation handles all three sizes.

The first nine rows in each table give **four-leaf savings**.
Require .01 overall against dedicated and frozen Short,
Latest, Broken and replacing the first two leaves. Require
.10 on Old against Short, Latest and the first-pair swap,
and .10 on First against replacing only the first leaf.
All required lower bounds must exceed zero. The final
four rows give **penalties**, positive when worse. Require
upper bounds below .01 at two leaves against both short
references and below .005 and .01 at four leaves against
Tree and Direct respectively. Shard 39 is outside these
original retention tests.

| Right practice | F348 | Shard 44 | Shard 40 |
| --- | ---: | ---: | ---: |
| Short | 0.01196 [0.00832, 0.01561] | 0.01026 [0.00671, 0.01393] | 0.01207 [0.00859, 0.01555] |
| Frozen Short | 0.02252 [0.01835, 0.02663] | 0.01745 [0.01334, 0.02151] | 0.01967 [0.01568, 0.02351] |
| Latest | 0.01412 [0.01043, 0.01782] | 0.01199 [0.00831, 0.01559] | 0.01287 [0.00935, 0.01636] |
| Broken | 0.01223 [0.00864, 0.01584] | 0.01185 [0.00814, 0.01546] | 0.01092 [0.00751, 0.01437] |
| PairSwap | 0.18042 [0.17300, 0.18788] | 0.18410 [0.17611, 0.19197] | 0.18139 [0.17360, 0.18890] |
| Short on Old | 0.15825 [0.12657, 0.19025] | 0.15558 [0.12429, 0.18795] | 0.16524 [0.13354, 0.19793] |
| Latest on Old | 0.17868 [0.14727, 0.21205] | 0.15381 [0.12056, 0.18843] | 0.17948 [0.14729, 0.21212] |
| PairSwap on Old | 0.42606 [0.37029, 0.48582] | 0.46031 [0.40272, 0.52128] | 0.41881 [0.36356, 0.47507] |
| FirstSwap on First | 0.14432 [0.09296, 0.19486] | 0.14215 [0.09062, 0.19418] | 0.13605 [0.08966, 0.18350] |
| Short penalty | 0.00388 [0.00111, 0.00665] | 0.00540 [0.00262, 0.00820] | 0.00101 [−0.00171, 0.00377] |
| Frozen short penalty | −0.00668 [−0.00992, −0.00350] | −0.00179 [−0.00491, 0.00147] | −0.00659 [−0.00979, −0.00338] |
| Tree penalty | −0.00052 [−0.00222, 0.00122] | 0.00044 [−0.00133, 0.00233] | 0.00007 [−0.00168, 0.00178] |
| Direct penalty | 0.00204 [−0.00075, 0.00477] | 0.00346 [0.00064, 0.00633] | 0.00318 [0.00043, 0.00602] |

| Left practice | F348 | Shard 44 | Shard 40 |
| --- | ---: | ---: | ---: |
| Short | 0.01242 [0.00889, 0.01601] | 0.01022 [0.00674, 0.01373] | 0.01213 [0.00869, 0.01554] |
| Frozen Short | 0.02298 [0.01882, 0.02701] | 0.01740 [0.01347, 0.02142] | 0.01973 [0.01578, 0.02355] |
| Latest | 0.01536 [0.01169, 0.01901] | 0.01168 [0.00821, 0.01522] | 0.01377 [0.01032, 0.01721] |
| Broken | 0.01364 [0.01006, 0.01718] | 0.01363 [0.01002, 0.01718] | 0.01269 [0.00929, 0.01616] |
| PairSwap | 0.15580 [0.14881, 0.16296] | 0.15776 [0.15041, 0.16504] | 0.15761 [0.15035, 0.16458] |
| Short on Old | 0.14090 [0.11156, 0.17166] | 0.14310 [0.11258, 0.17349] | 0.15428 [0.12423, 0.18482] |
| Latest on Old | 0.15453 [0.12351, 0.18624] | 0.14246 [0.11163, 0.17369] | 0.15657 [0.12506, 0.18728] |
| PairSwap on Old | 0.37563 [0.32277, 0.42983] | 0.39754 [0.34389, 0.45402] | 0.37417 [0.32452, 0.42574] |
| FirstSwap on First | 0.11255 [0.06606, 0.16053] | 0.11958 [0.07008, 0.16943] | 0.11887 [0.07474, 0.16359] |
| Short penalty | 0.00372 [0.00085, 0.00653] | 0.00545 [0.00268, 0.00820] | 0.00179 [−0.00095, 0.00462] |
| Frozen short penalty | −0.00684 [−0.01008, −0.00361] | −0.00173 [−0.00494, 0.00159] | −0.00581 [−0.00899, −0.00248] |
| Tree penalty | −0.00098 [−0.00268, 0.00072] | 0.00049 [−0.00130, 0.00231] | 0.00001 [−0.00181, 0.00179] |
| Direct penalty | 0.00157 [−0.00123, 0.00428] | 0.00350 [0.00076, 0.00629] | 0.00311 [0.00028, 0.00591] |

## What each fit practiced

Start all six fits from [F477 Soft28](../00477-subword-edgewidth/README.md).
Keep the frozen language models, joint writer and leaf
compressor used in [F487](../00487-subword-edgelevel/README.md).
Each 48-subword passage sends a fixed 14-byte Q4 record.
For a nonterminal merge send 28 four-bit coordinates in
another 14 bytes. At the root send 28 hard signs plus
14 literal IDs at 14 bits each. The reader always consumes
a 28-byte packet in 16 positions. Read every intermediate
and final packet back from storage at evaluation.

Use the exact 1,048,576 examples, order and training
settings of [F491 Quarter](../00491-subword-edgemix/README.md).
Use PCG64 seed 4911 at each schedule's start. In each batch
of 256 permute the first 128 rows, selecting each row
with its partner 128 positions away. Give the first 16
pairs a two-leaf forecast, the next 16 a three-leaf
forecast and the remaining 96 a four-leaf forecast.
The short rows are precisely F491 Eighth's short rows.
The deep rows are precisely Quarter's deep rows.

Each row computes three parent calls, routing only the
desired paths to the final merge. At three leaves one
intermediate call is unused. At two leaves both are
unused. Inactive paths receive no gradient. No hint
indicates how many leaves are active. The same weights
apply to every merge.

For each of Right and Left train a normal tree, a Latest
control and a Broken control. Latest substitutes C for B
in three-leaf practice and evaluation. For four leaves it
substitutes C,D for A,B. Broken uses B or A,B from halfway
around the batch during learning and correct inputs at
evaluation. The short rows always receive C,D.
Both mixed controls preserve the number of active inputs
and calls. All six fits complete before either three-leaf
shape is scored on the report panels.

Train 322,076 parameters in the parent and receiver for
4,096 AdamW updates. Warm up to .0005 over 128 updates,
then apply cosine decay to .00005. Clip gradient norm
at one. Each example supplies a single forecast and
eight teacher-forced subwords. Each fit scores 8,388,608
targets. The two-, three- and four-leaf cases retain
56, 84 and 112 bytes respectively, counting distinct
messages and the final packet. Training caches, weights
and transient activations are extra.

## Scope and verification

All cases are open development data. Three-leaf results
use the four [F497 panels](../00497-subword-edgefill/README.md)
in their original order. F348 retains eight known training
matches. Every panel and its earlier results were already
familiar. A held-out shape is absent from the specified
training objective. It is not a fresh corpus or a
closed-exam result. No weights or schedules were selected
on these panels.

Use [F497's exclusive repeat masks](../00497-subword-edgefill/README.md#cases-and-setup).
Earlier targets occur in B and are absent from C, D, the
suffix, prior answers and donor B. Require an ASCII letter
and no more than 400,000 training occurrences. Likewise
for C-only and D-only. New excludes the 158 available IDs,
donor B and prior answers. Ignore A entirely on this task.
For the four-leaf test Old covers repeats from A or B
unseen in the latest 110, prior answers and donor pair.
First isolates A, excluding later context, prior answers
and donor A. Both have the same frequency and letter checks.

Before fitting, replay the archived F487 reference forecasts
and old evidence checks. Reproduce F497's raw, dedicated
Short and Quarter predictions and packets. Require at least
100 targets in each three-leaf slice per panel. B-only
counts were 986 / 1,088 / 1,051 / 1,060. With all 158 raw
subwords require .005 over 110 overall, plus .20 on Earlier
over both 110 and donor replacement with positive lower
bounds. All panels passed.

The first setup stopped because the F497 verification
helper also requested its extra Repeat schedule. Here the
registered comparison uses only Quarter. The new check
requires exactly the nine reference forecasts and three
intermediate Quarter records. The original attempt is in
`blocked/extra-reference/` in the data folder. Requalifying
the unchanged design included regenerating the training
features and depth masks, both control conditions,
six isolated updates and checks that no gradient reaches
omitted passages.

| Raw158 savings over | F348 | Shard 44 | Shard 40 | Shard 39 |
| --- | ---: | ---: | ---: | ---: |
| Raw110 | 0.06188 [0.05708, 0.06688] | 0.07046 [0.06518, 0.07586] | 0.06662 [0.06137, 0.07204] | 0.07113 [0.06597, 0.07643] |
| Raw110 on Earlier | 1.71986 [1.55541, 1.89583] | 2.00073 [1.82243, 2.18538] | 1.84681 [1.68786, 2.01737] | 1.95553 [1.78451, 2.13941] |
| Donor B on Earlier | 1.95098 [1.77673, 2.13780] | 2.21811 [2.03067, 2.41495] | 2.07728 [1.90289, 2.25986] | 2.21774 [2.03248, 2.41561] |


At 1,024 and 4,096 updates require .02 savings over
displacing the entire root on the separate 512 pilots.
Each fit had to qualify on short, deep and the trained
three-leaf grouping. The minimum observed gain was
.42493. Update and pilot times on a 4090 ranged from
40.51 to 40.83 seconds per fit. These exclude feature
preparation, final evaluation and verification. No
speed comparison follows.

For reproduction use source commit `d2dac5d1` on a 4090
with verified F497 dependencies and a fresh `OUT`. Run
`make test preflight` and check admission evidence. Then
run `make run verify`. Five local tests, both shared
suites, fresh replay from terminal weights and the
independent CPU audit passed.

The remaining question is how the same merge should
treat a child representing one passage alongside one
representing two. A focused next test would supply
the number of passages represented by each child and
check the grouping withheld during learning. Keep the
message budget and both older tasks fixed.
