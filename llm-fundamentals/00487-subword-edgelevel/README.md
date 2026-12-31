# F487 · A practiced tree reuses the same merge twice

**Recursive prediction passed. Frozen transfer missed. Shallow retention remains inconclusive.**
· [Plan](../tasks/00475-subword-edgelevel.md)
· [Gates](../tasks/00475-subword-edgelevel.json)
· [Practice](../dev/edgelevel_panel.py)
· [Study](../dev/subword_edgelevel.py)
· [Training](../dev/edgelevel_fit.py)
· [Packets](../dev/edgelevel_io.py)
· [Scoring](../dev/edgelevel_score.py)
· [Tests](../dev/test_subword_edgelevel.py)
· [CPU audit](../dev/audit487.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00487/001_edgelevel/verified.json)

Four 48-ID passages can each send a **14-byte message**.
An identical parent network compresses two messages to one,
then does it again. With deeper practice this saved
**.01144 / .01071 / .01214 bits per next subword** over
equal practice on the newest two passages alone. The final
transmission stayed at **28 bytes and 16 reader positions**.

The oldest leaf still carried useful evidence after two
merges. Substituting a different story's first leaf cost
**.14378 / .14824 / .14361 bits** on target IDs that
occurred only there. Relative to practicing on the shorter
history, the tree saved .126 to .132 bits on those targets.

The improvements were selective. On targets absent from
the whole history the tree had no clear advantage. The
experiment provides evidence for carrying earlier story
details through two levels. General meaning, exact recall
and further recursion are open questions.

## Did each operation add useful history?

All triples give **F348 / shard 44 / shard 40**. Each panel
contains 8,192 stories. Positive savings favor the longer
history. Intervals use 5,000 paired bootstrap draws of whole
story pairs, each paired with its donor half a panel away.
The margins apply to point estimates. All required lower
bounds also had to exceed zero on every panel.

Require .01 overall against practiced Short, frozen Short,
Latest, Broken and PairSwap. Require .10 on Old versus
practiced Short, Latest and PairSwap, and .10 on First
versus FirstSwap. Latest duplicates the newer pair. Broken
practices on mismatched pairs. PairSwap exchanges the older
pair at inference. FirstSwap exchanges just its first leaf.
Reverse exchanges the first two leaves within the same
story. This last intervention produced little consistent
change.

| Savings from the practiced tree over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Short | 0.01144 [0.00778, 0.01499] | 0.01071 [0.00708, 0.01442] | 0.01214 [0.00848, 0.01571] |
| Frozen Short | 0.02200 [0.01782, 0.02615] | 0.01789 [0.01379, 0.02222] | 0.01974 [0.01567, 0.02358] |
| Latest | 0.01304 [0.00933, 0.01670] | 0.01392 [0.01023, 0.01773] | 0.01416 [0.01049, 0.01771] |
| Broken | 0.01271 [0.00901, 0.01643] | 0.01252 [0.00885, 0.01645] | 0.01277 [0.00899, 0.01648] |
| PairSwap | 0.16960 [0.16230, 0.17696] | 0.17490 [0.16740, 0.18252] | 0.17305 [0.16534, 0.18070] |
| FirstSwap | 0.03198 [0.02797, 0.03614] | 0.03423 [0.02996, 0.03840] | 0.03544 [0.03130, 0.03958] |
| Reverse | −0.00005 [−0.00203, 0.00200] | 0.00310 [0.00112, 0.00528] | 0.00013 [−0.00189, 0.00217] |
| Frozen recursion | 0.01794 [0.01418, 0.02179] | 0.01468 [0.01103, 0.01844] | 0.01643 [0.01275, 0.02011] |
| Direct | −0.00256 [−0.00523, 0.00017] | −0.00302 [−0.00579, −0.00021] | −0.00311 [−0.00602, −0.00024] |
| Short on Old | 0.15471 [0.12239, 0.18715] | 0.15359 [0.12172, 0.18674] | 0.16864 [0.13715, 0.20064] |
| Latest on Old | 0.16100 [0.12709, 0.19518] | 0.15451 [0.12177, 0.18794] | 0.18580 [0.15221, 0.21882] |
| PairSwap on Old | 0.40263 [0.34648, 0.46022] | 0.43575 [0.37890, 0.49726] | 0.40258 [0.34896, 0.45603] |
| FirstSwap on First | 0.14378 [0.09402, 0.19464] | 0.14824 [0.09456, 0.20204] | 0.14361 [0.09525, 0.19595] |
| Short on First | 0.12606 [0.07908, 0.17307] | 0.12627 [0.08384, 0.16846] | 0.13191 [0.08890, 0.17516] |
| Short on New | −0.00420 [−0.01060, 0.00220] | −0.00371 [−0.00973, 0.00241] | −0.00435 [−0.01049, 0.00182] |

## Did the intermediate merge lose evidence?

Direct took all four Q4 leaf records at once and passed the
same thresholds with its own Latest and Broken controls.
The input messages therefore retained usable older evidence.
Tree trailed Direct by **.00256 / .00302 / .00311** bits.
The largest upper penalty was .00602, inside the registered
.01 margin. Direct uses more weights and fewer intermediate
records. This comparison measures the cost of the full
designs, including their different optimization.

| Savings from Direct over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Short | 0.01399 [0.01055, 0.01746] | 0.01372 [0.01031, 0.01716] | 0.01524 [0.01183, 0.01884] |
| Frozen Short | 0.02455 [0.02037, 0.02878] | 0.02091 [0.01679, 0.02505] | 0.02284 [0.01895, 0.02679] |
| Latest | 0.01372 [0.01024, 0.01706] | 0.01543 [0.01197, 0.01886] | 0.01483 [0.01142, 0.01844] |
| Broken | 0.01318 [0.00962, 0.01661] | 0.01518 [0.01178, 0.01861] | 0.01483 [0.01135, 0.01833] |
| PairSwap | 0.10694 [0.10060, 0.11316] | 0.11573 [0.10936, 0.12211] | 0.11463 [0.10851, 0.12085] |
| FirstSwap | 0.02614 [0.02233, 0.02999] | 0.02977 [0.02575, 0.03359] | 0.03018 [0.02604, 0.03415] |
| Reverse | −0.00062 [−0.00241, 0.00112] | −0.00043 [−0.00199, 0.00116] | 0.00240 [0.00068, 0.00415] |
| Short on Old | 0.15388 [0.12302, 0.18558] | 0.13789 [0.10855, 0.16806] | 0.17356 [0.14431, 0.20452] |
| Latest on Old | 0.16114 [0.13021, 0.19303] | 0.14173 [0.11143, 0.17212] | 0.17522 [0.14561, 0.20668] |
| PairSwap on Old | 0.29054 [0.24411, 0.33954] | 0.31672 [0.26833, 0.36695] | 0.29986 [0.25239, 0.34630] |
| FirstSwap on First | 0.11613 [0.06785, 0.16605] | 0.13526 [0.08399, 0.18682] | 0.18039 [0.13456, 0.22733] |
| Short on First | 0.12466 [0.08224, 0.16933] | 0.13341 [0.08957, 0.17741] | 0.17076 [0.13202, 0.21210] |
| Short on New | −0.00315 [−0.00919, 0.00267] | −0.00038 [−0.00597, 0.00514] | −0.00190 [−0.00777, 0.00406] |

## What did deeper practice change?

The frozen model saved .00321 to .00406 overall against
its own short path, below the .01 transfer gate. It
already benefited on older repeats while predictions on
New targets became worse. Exchanging an older message
cost much more than the benefit of keeping it. This is
why a displacement check alone is insufficient.

Practicing at the new depth cleared .01 against the same
weights used at the original depth. Both tests also
required .01 over PairSwap and .10 on Old over the short
path and PairSwap, and on First over FirstSwap.

| Frozen recursion saved over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Own shallow path | 0.00406 [0.00067, 0.00746] | 0.00321 [0.00004, 0.00636] | 0.00331 [−0.00005, 0.00664] |
| PairSwap | 0.16265 [0.15571, 0.16957] | 0.16626 [0.15893, 0.17360] | 0.16849 [0.16154, 0.17571] |
| Own shallow path on Old | 0.16188 [0.12990, 0.19557] | 0.13438 [0.10244, 0.16580] | 0.15171 [0.12147, 0.18196] |
| PairSwap on Old | 0.38542 [0.33329, 0.44063] | 0.37567 [0.32427, 0.43116] | 0.40641 [0.35254, 0.46172] |
| FirstSwap on First | 0.10659 [0.06231, 0.15230] | 0.10412 [0.05553, 0.15209] | 0.13121 [0.08977, 0.17521] |
| Own shallow path on New | −0.01480 [−0.02062, −0.00870] | −0.01667 [−0.02212, −0.01114] | −0.01121 [−0.01683, −0.00567] |

| Practiced recursion saved over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Own shallow path | 0.01661 [0.01286, 0.02029] | 0.01932 [0.01576, 0.02297] | 0.01505 [0.01159, 0.01851] |
| PairSwap | 0.16960 [0.16230, 0.17696] | 0.17490 [0.16740, 0.18252] | 0.17305 [0.16534, 0.18070] |
| Own shallow path on Old | 0.18869 [0.15618, 0.22236] | 0.19544 [0.16116, 0.23139] | 0.17021 [0.13932, 0.20201] |
| PairSwap on Old | 0.40263 [0.34648, 0.46022] | 0.43575 [0.37890, 0.49726] | 0.40258 [0.34896, 0.45603] |
| FirstSwap on First | 0.14378 [0.09402, 0.19464] | 0.14824 [0.09456, 0.20204] | 0.14361 [0.09525, 0.19595] |
| Own shallow path on New | −0.00047 [−0.00687, 0.00578] | 0.00387 [−0.00252, 0.01033] | −0.00159 [−0.00764, 0.00452] |

## Did the two-leaf skill survive?

Positive numbers here mean **higher cost** after deeper
training on the original two-leaf test. To declare retention
we required the upper paired penalty below .01 against
both references. Tree passed against the frozen starting
point on all panels. Against a model given the same number
of updates at the short task, one upper bound was .01154.
Direct also missed against practiced Short on two panels.
Both retention verdicts are inconclusive. This distinction
matters because less improvement on a task can look like
forgetting if the reference model kept learning.

| Penalty at short depth | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Direct vs Frozen Short | −0.00135 [−0.00517, 0.00252] | −0.00054 [−0.00418, 0.00307] | 0.00021 [−0.00344, 0.00390] |
| Direct vs Practiced Short | 0.00921 [0.00617, 0.01224] | 0.00664 [0.00374, 0.00944] | 0.00781 [0.00496, 0.01076] |
| Tree vs Frozen Short | −0.00539 [−0.00874, −0.00209] | 0.00143 [−0.00189, 0.00484] | −0.00469 [−0.00799, −0.00138] |
| Tree vs Practiced Short | 0.00517 [0.00218, 0.00806] | 0.00862 [0.00570, 0.01154] | 0.00292 [0.00003, 0.00594] |

## Prediction costs

All eight target positions contribute to Mean. Initial
uses the first prediction only. Old and First are repeats
from the oldest 96 and 48 IDs respectively. New excludes
the entire source and older donor pair. A suffix of Short
uses that same model's weights on two leaves. Lower is better.

| Model | Mean | Initial | Old | First | New |
|---|---:|---:|---:|---:|---:|
| Raw16 | 3.29284 / 3.27847 / 3.28117 | 3.35788 / 3.29520 / 3.33514 | 6.35967 / 6.68167 / 6.47992 | 6.45286 / 6.79030 / 6.41812 | 4.42122 / 4.29110 / 4.33920 |
| Raw110 | 2.57393 / 2.57262 / 2.57271 | 2.49902 / 2.49567 / 2.49134 | 5.90149 / 6.29871 / 6.08815 | 6.17238 / 6.46499 / 6.25847 | 3.93516 / 3.81684 / 3.86327 |
| Raw158 | 2.51205 / 2.50217 / 2.50609 | 2.43253 / 2.42186 / 2.42273 | 4.93353 / 5.16685 / 5.03692 | 6.11382 / 6.46704 / 6.19083 | 3.90342 / 3.78788 / 3.83298 |
| Raw206 | 2.46730 / 2.44584 / 2.44706 | 2.39536 / 2.36946 / 2.36563 | 4.13090 / 4.22998 / 3.97998 | 4.57847 / 4.66977 / 4.16567 | 3.88412 / 3.76399 / 3.81039 |
| FrozenShort | 3.09793 / 3.07866 / 3.08966 | 3.12754 / 3.05990 / 3.09119 | 6.15968 / 6.46492 / 6.28525 | 6.30073 / 6.58965 / 6.25803 | 4.22196 / 4.09507 / 4.14458 |
| Frozen | 3.09388 / 3.07545 / 3.08635 | 3.12219 / 3.06185 / 3.09811 | 5.99780 / 6.33054 / 6.13354 | 6.18349 / 6.49994 / 6.14645 | 4.23676 / 4.11174 / 4.15578 |
| Short | 3.08737 / 3.07148 / 3.08206 | 3.11713 / 3.05467 / 3.08829 | 6.15476 / 6.46782 / 6.27692 | 6.26195 / 6.60475 / 6.23011 | 4.20791 / 4.08124 / 4.12761 |
| DirectShort | 3.09658 / 3.07812 / 3.08987 | 3.12674 / 3.05712 / 3.10228 | 6.21789 / 6.50810 / 6.30008 | 6.31364 / 6.63829 / 6.25493 | 4.20814 / 4.07440 / 4.12793 |
| Direct | 3.07338 / 3.05775 / 3.06682 | 3.10048 / 3.03448 / 3.07067 | 6.00088 / 6.32992 / 6.10336 | 6.13729 / 6.47134 / 6.05935 | 4.21106 / 4.08162 / 4.12950 |
| DirectLatest | 3.08710 / 3.07319 / 3.08165 | 3.11606 / 3.05653 / 3.08846 | 6.16202 / 6.47165 / 6.27858 | 6.27026 / 6.59328 / 6.23854 | 4.20857 / 4.08453 / 4.12885 |
| DirectBroken | 3.08656 / 3.07293 / 3.08165 | 3.11412 / 3.05778 / 3.08849 | 6.15860 / 6.46640 / 6.27928 | 6.26789 / 6.60261 / 6.23480 | 4.20716 / 4.08197 / 4.12602 |
| TreeShort | 3.09254 / 3.08009 / 3.08498 | 3.12519 / 3.06251 / 3.09043 | 6.18874 / 6.50966 / 6.27849 | 6.31233 / 6.64221 / 6.22532 | 4.21164 / 4.08882 / 4.13036 |
| Tree | 3.07594 / 3.06077 / 3.06993 | 3.10331 / 3.04003 / 3.07397 | 6.00005 / 6.31422 / 6.10828 | 6.13589 / 6.47848 / 6.09820 | 4.21211 / 4.08495 / 4.13196 |
| TreeLatest | 3.08897 / 3.07469 / 3.08408 | 3.11534 / 3.05819 / 3.09161 | 6.16105 / 6.46873 / 6.29408 | 6.28017 / 6.59033 / 6.26896 | 4.21038 / 4.08470 / 4.13093 |
| TreeBroken | 3.08865 / 3.07329 / 3.08270 | 3.11574 / 3.06050 / 3.08698 | 6.12393 / 6.45109 / 6.24835 | 6.26735 / 6.57642 / 6.21184 | 4.20841 / 4.08076 / 4.12566 |
| TreeLatestShort | 3.09233 / 3.07622 / 3.08545 | 3.12113 / 3.05769 / 3.09082 | 6.15695 / 6.47347 / 6.28773 | 6.26583 / 6.60168 / 6.24361 | 4.21315 / 4.08884 / 4.13292 |
| TreeBrokenShort | 3.09486 / 3.07914 / 3.08703 | 3.12219 / 3.06491 / 3.09058 | 6.16481 / 6.49608 / 6.28399 | 6.27736 / 6.62247 / 6.22108 | 4.20874 / 4.08082 / 4.12523 |
| DirectLatestShort | 3.08887 / 3.07291 / 3.08210 | 3.11776 / 3.05539 / 3.08817 | 6.16250 / 6.47730 / 6.28366 | 6.28210 / 6.60571 / 6.24489 | 4.20962 / 4.08351 / 4.12788 |
| DirectBrokenShort | 3.08764 / 3.07212 / 3.08130 | 3.11600 / 3.05797 / 3.08861 | 6.16427 / 6.46733 / 6.27540 | 6.27910 / 6.60278 / 6.22808 | 4.20882 / 4.08309 / 4.12718 |

## What each layer receives

Start from the [F477 Soft28](../00477-subword-edgewidth/README.md)
parent and recipient. Fix the original leaf compressor,
the F440 writer and both language models. The 192-ID history
becomes four 48-ID leaves. Each sends **14 bytes**, a sequence
of 28 four-bit values. The sign and three magnitude bits
give the same [Q4](../00484-subword-edgepack/README.md) code
as before. Each intermediate merge produces 28 tanh values,
also sent in 14 bytes. The root sends only 28 hard signs.
Combine them with 14 literal IDs of 14 bits each in the
final **28-byte** packet. After decoding the root into two
positions, the reader spends 16 positions total. Score eight
immediate predictions, revealing each answer only after
its prediction.

| Operation | Intermediate records | With final packet |
|---|---:|---:|
| Short | 28 B for two leaves | 56 B |
| Direct | 56 B for four leaves | 84 B |
| Tree | 56 B for four leaves and 28 B for two merged children | 112 B |

The table counts retaining all records at fixed stride with
no per-example tags or offsets. All paid intermediate and
final messages were read back before use at evaluation.
The receiver uses the same budget in all fitted methods.
Costs exclude source features, optimizer state and temporary
activations. The [shared model sizes](../00477-subword-edgewidth/README.md#costs-beyond-the-packet)
apply here. Short and Tree train 322,076 weights, including
the 277,504-parameter receiver. Direct adds 28,672 weights.

**Tree** reuses the exact same parent parameters for the
oldest pair, newest pair, and finally the pair of parents.
There is no depth flag. Each merge uses a hidden layer of
512 units with GELU and layer normalization. Add .25 times
the signs of its latest child before tanh. Round hidden
messages to Q4, even in training. Differentiate through
rounding and sign with straight-through derivatives.
The **Frozen** treatment uses that computation without
further updates.

**Direct** is a four-leaf control with direct access to
all four Q4 records. It adds a zero-initialized older-pair
projection to the original recent-pair preactivation before
GELU. For its shallow check, omit that added projection.
The earlier experiment called a different control Direct.
That one used uncompressed features from only two spans.

**Latest** duplicates the recent pair in place of the old
one during practice and evaluation. **Broken** takes the
old pair from a story halfway around each training batch
and sees correct stories during evaluation. **Short** gets
practice on the same targets but with only the recent pair.

## Cases and checks

Reuse F484's three open panels with 8,192 stories each and
512 separate F348 pilots. The first panel retains the eight
training hits reported in F469. The others exclude those
exact overlaps. These are development results with one seed.
The closed exam stayed sealed.

Old targets are present in the first 96 IDs and absent from
the last 110, previous answers and the donor's first 96.
First targets are present in the first 48 and absent from
the last 158, previous answers and donor's first 48. Both
require at least one ASCII letter and at most 400,000
training occurrences. New excludes the full 206-ID source,
previous answers and donor's first 96. Across F348, shard
44 and shard 40, counts were 1,791 / 1,912 / 1,889 for Old,
821 / 840 / 858 for First and 20,491 / 20,570 / 20,517 for
New. These masks have no effect on training or forecasts.

The 206 raw literals had to save at least .005 overall
against 110 and 158. On Old require .20 against 110 and
displacing the oldest pair. On First require .20 against
158 and displacing the first leaf. At least 200 Old and
100 First per panel and positive paired lower bounds were
required. All passed, as did replay of the original F484
Q4 leaf records, packets and costs.

| Raw206 savings over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Last 110 | 0.10663 [0.10034, 0.11307] | 0.12679 [0.12000, 0.13375] | 0.12565 [0.11864, 0.13287] |
| Last 158 | 0.04475 [0.04088, 0.04870] | 0.05633 [0.05204, 0.06085] | 0.05903 [0.05452, 0.06373] |
| Last 110 on Old | 1.77059 [1.64601, 1.90427] | 2.06873 [1.92821, 2.20665] | 2.10817 [1.97333, 2.24267] |
| PairSwap on Old | 2.14660 [2.00711, 2.29422] | 2.51938 [2.36573, 2.67206] | 2.48079 [2.32982, 2.62508] |
| Last 158 on First | 1.53535 [1.37760, 1.69718] | 1.79727 [1.62197, 1.97881] | 2.02516 [1.83082, 2.22591] |
| FirstSwap on First | 1.63767 [1.47629, 1.80298] | 1.99059 [1.80208, 2.18675] | 2.16918 [1.96907, 2.37369] |

Each fit used the same 1,048,576 distinct 214-ID windows
from F257 training starting at ID 212,000,000. Excluding
blank-line crossings and 476 held types left 1,461,754
windows. Excluding any eight-ID leaf prefix present at
a pilot or evaluation leaf start left 1,275,381. Draw
without replacement with PCG64 seed 4871. Windows can
overlap and may share material with earlier fits.

Before practice a CPU audit of the selected order found
a one-element discrepancy in the array shapes when checking
the last possible window. The audit now handles the missing
right neighbor at the end of the corpus. The independent
recount and full setup rerun passed. Selection, controls and
fingerprints other than the audit source were unchanged.
See `blocked/audit-range/` in the data folder.

Run 4,096 batches of 256 per fit using AdamW with gradient
norm limit one. Warm up for 128 steps to .0005 then apply
cosine decay to .00005. Minimize next-eight cross-entropy.
Use only terminal checkpoints. Check savings of at least
.02 over displacing the entire root at 1,024 and 4,096
updates on the pilots.
The smallest pilot saving was .43592. Update and pilot times
on a shared 4090 were 16.51 to 22.99 seconds per fit. This
excludes preparation and evaluation. No speed claim follows.

For replication use source commit `b0ab5a37` with verified
F484 dependencies and a fresh `OUT` on a 4090. Run `make
test preflight` here and inspect admission evidence before
`make run verify`. Five local checks, both shared suites,
fresh terminal replay and the independent CPU audit passed.

The result supports one further merge after practice at that
depth. Test whether keeping a shallow forecast loss during
deeper practice removes the remaining short-task gap without
sacrificing the older evidence.
