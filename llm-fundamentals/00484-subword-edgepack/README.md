# F484 · Four bits per coordinate preserve a useful merge

**Passed at four bits. Three bits remain inconclusive.**
· [Plan](../tasks/00472-subword-edgepack.md)
· [Gates](../tasks/00472-subword-edgepack.json)
· [Panel](../dev/edgepack_panel.py)
· [Study](../dev/subword_edgepack.py)
· [Wire format](../dev/edgepack_wire.py)
· [Scoring](../dev/edgepack_score.py)
· [Tests](../dev/test_subword_edgepack.py)
· [CPU audit](../dev/audit484.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00484/001_edgepack/verified.json)

**Each 48-ID span can send a 14-byte message to its parent.**
Four bits for each of 28 coordinates reduced storage for both
children from 112 to **28 bytes** without retraining. Prediction
cost rose by at most .00123 bits per next subword across the
three panels. The largest upper 95% bound was .00274, inside
the .005 allowance.

At the **same intermediate bytes**, these rounded values
outperformed a model trained to send 112 binary signs per
child. Savings were **.00846 / .00679 / .00881**. On the new
8,192-story panel the four-bit model saved .01989 against
matched recent-only practice and .01926 against mismatched
practice. Even targets absent from the source history were
easier by .01053 than with matched recent-only practice.

The parent still sends 28 hard bits and 14 literal IDs to the
reader. Keeping both children **and** that delivered packet
requires 56 bytes. This gives a compact candidate for the
next test. Can an internal parent produce the same kind of
28-coordinate message and support another merge?

## Where the evidence runs out

All triples give **F348 / shard 44 / shard 40** in that order.
Each panel contains 8,192 stories. Shard 40 provides new cases
for this comparison. Positive penalties below mean higher cost.
Brackets give paired 95% bounds. Widths are checked in descending
order. A pass requires all gates in every panel. The shortest
passing precision before a miss was four bits.

| Width | Two children | F348 penalty vs FP16 | Shard 44 | Shard 40 |
|---|---:|---:|---:|---:|
| Q8 | 56 B | −0.00002 [−0.00037, 0.00032] | −0.00022 [−0.00063, 0.00016] | 0.00011 [−0.00024, 0.00048] |
| Q6 | 42 B | −0.00013 [−0.00083, 0.00056] | −0.00056 [−0.00130, 0.00015] | −0.00031 [−0.00105, 0.00040] |
| Q4 | 28 B | 0.00101 [−0.00038, 0.00241] | −0.00011 [−0.00157, 0.00132] | 0.00123 [−0.00030, 0.00274] |
| Q3 | 21 B | 0.00238 [0.00043, 0.00436] | 0.00477 [0.00273, 0.00685] | 0.00361 [0.00153, 0.00563] |
| Q2 | 14 B | 0.01426 [0.01143, 0.01710] | 0.01238 [0.00955, 0.01525] | 0.01242 [0.00967, 0.01523] |
| Q1 | 7 B | 0.01937 [0.01618, 0.02248] | 0.01927 [0.01593, 0.02244] | 0.02165 [0.01841, 0.02491] |
| Signs | 7 B | 0.02014 [0.01686, 0.02338] | 0.01955 [0.01625, 0.02270] | 0.02239 [0.01915, 0.02567] |

Three bits passed on F348. Point estimates on shards 44 and
40 were also within tolerance, but their upper bounds of
.00685 and .00563 exceeded .005. Against Direct, shard 44
also missed the .01 upper limit with .01029. Additional
widths below three bits are exploratory. Both one-bit
versions and two bits missed on point estimates.

| Width | F348 penalty vs Direct | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Q8 | 0.00129 [−0.00172, 0.00426] | 0.00208 [−0.00085, 0.00505] | 0.00063 [−0.00230, 0.00345] |
| Q6 | 0.00118 [−0.00182, 0.00409] | 0.00175 [−0.00121, 0.00471] | 0.00020 [−0.00266, 0.00308] |
| Q4 | 0.00232 [−0.00074, 0.00530] | 0.00219 [−0.00079, 0.00518] | 0.00175 [−0.00121, 0.00465] |
| Q3 | 0.00368 [0.00049, 0.00688] | 0.00708 [0.00391, 0.01029] | 0.00413 [0.00099, 0.00720] |
| Q2 | 0.01556 [0.01185, 0.01920] | 0.01469 [0.01108, 0.01827] | 0.01294 [0.00943, 0.01650] |
| Q1 | 0.02068 [0.01681, 0.02448] | 0.02157 [0.01777, 0.02546] | 0.02216 [0.01831, 0.02610] |
| Signs | 0.02145 [0.01760, 0.02525] | 0.02186 [0.01794, 0.02581] | 0.02290 [0.01891, 0.02681] |

## How much information came through?

Here positive savings favor Q4. Require .02 against 16
literal IDs, .01 against Original, displacement and each
practice control at full and rounded precision, and .10 on
Old against displacement and both recent-only controls.
The equal-storage test against Bit112 required .005. Every
lower bound for those comparisons had to exceed zero.

| Savings over | F348 | Shard 44 | Shard 40 |
|---|---:|---:|---:|
| Raw16 | 0.19490 [0.18715, 0.20243] | 0.19981 [0.19198, 0.20788] | 0.19151 [0.18380, 0.19912] |
| Original | 0.05679 [0.05173, 0.06193] | 0.06206 [0.05685, 0.06716] | 0.05841 [0.05331, 0.06356] |
| Swap | 0.14169 [0.13521, 0.14822] | 0.14648 [0.13948, 0.15358] | 0.14876 [0.14189, 0.15559] |
| Q4 Latest | 0.01816 [0.01419, 0.02200] | 0.02107 [0.01718, 0.02507] | 0.01989 [0.01599, 0.02383] |
| Q4 Broken | 0.02122 [0.01724, 0.02513] | 0.02144 [0.01751, 0.02536] | 0.01926 [0.01551, 0.02309] |
| FP16 Latest | 0.01678 [0.01293, 0.02065] | 0.02087 [0.01702, 0.02483] | 0.01719 [0.01349, 0.02104] |
| FP16 Broken | 0.02023 [0.01631, 0.02408] | 0.01989 [0.01591, 0.02376] | 0.01877 [0.01492, 0.02257] |
| Swap on Old | 0.46405 [0.40431, 0.52702] | 0.45964 [0.40080, 0.51894] | 0.47724 [0.41480, 0.54014] |
| Q4 Latest on Old | 0.17458 [0.13622, 0.21383] | 0.22822 [0.18703, 0.27072] | 0.22224 [0.18037, 0.26523] |
| FP16 Latest on Old | 0.18684 [0.14733, 0.22776] | 0.21351 [0.17275, 0.25537] | 0.22453 [0.18338, 0.26735] |
| Q4 Latest on New | 0.01110 [0.00515, 0.01735] | 0.01195 [0.00611, 0.01798] | 0.01053 [0.00449, 0.01660] |
| FP16 Latest on New | 0.00951 [0.00354, 0.01563] | 0.01328 [0.00744, 0.01921] | 0.00606 [0.00023, 0.01213] |
| Bit112 | 0.00846 [0.00511, 0.01191] | 0.00679 [0.00347, 0.01011] | 0.00881 [0.00543, 0.01232] |
| Huffman | −0.00377 [−0.01329, 0.00563] | 0.00528 [−0.00439, 0.01463] | −0.00708 [−0.01640, 0.00241] |

All three comparisons against Huffman include zero. Huffman
used 24.60 / 24.63 / 24.60 positions on average. Q4 used 16.
Those intervals do not establish equivalence. Uncompressed
110-ID input was substantially better than either. The
equal-storage comparison changes both architecture and
training behavior, so it cannot establish that keeping
magnitudes always beats training with binary outputs.

## Absolute costs

Values are bits per subword. Lower is better. First scores
only the first target. Q1 restores magnitudes of .5. Signs
uses the same packed bits, restoring magnitudes of one.

| Method | All eight | First | Old | New |
|---|---:|---:|---:|---:|
| Raw16 | 3.29284 / 3.27847 / 3.28117 | 3.35788 / 3.29520 / 3.33514 | 6.67923 / 6.80941 / 6.94404 | 4.29250 / 4.21395 / 4.21229 |
| Raw62 | 2.71615 / 2.71794 / 2.71885 | 2.66430 / 2.63235 / 2.64113 | 6.15968 / 6.34402 / 6.43621 | 3.91189 / 3.85968 / 3.84978 |
| Raw110 | 2.57393 / 2.57262 / 2.57271 | 2.49902 / 2.49567 / 2.49134 | 3.51582 / 3.63315 / 3.72869 | 3.85059 / 3.79274 / 3.78228 |
| Original | 3.15472 / 3.14072 / 3.14807 | 3.19982 / 3.14468 / 3.16936 | 6.40405 / 6.56456 / 6.80227 | 4.14270 / 4.07060 / 4.06839 |
| Huffman | 3.09416 / 3.08394 / 3.08258 | 3.12774 / 3.05074 / 3.07420 | 6.50589 / 6.67703 / 6.78335 | 4.13608 / 4.06153 / 4.06293 |
| Direct | 3.09561 / 3.07647 / 3.08792 | 3.12616 / 3.05860 / 3.09311 | 6.15729 / 6.26335 / 6.49973 | 4.10780 / 4.03059 / 4.03155 |
| DirectLatest | 3.11386 / 3.09508 / 3.10807 | 3.14716 / 3.08376 / 3.11150 | 6.34763 / 6.51761 / 6.74578 | 4.11777 / 4.03609 / 4.04242 |
| DirectBroken | 3.11592 / 3.09953 / 3.10863 | 3.15463 / 3.08693 / 3.11030 | 6.37263 / 6.53395 / 6.74908 | 4.11771 / 4.04063 / 4.04282 |
| Bit112 | 3.10640 / 3.08545 / 3.09847 | 3.13834 / 3.06389 / 3.11457 | 6.17366 / 6.29280 / 6.50072 | 4.11735 / 4.03422 / 4.04072 |
| Soft28 | 3.09692 / 3.07877 / 3.08843 | 3.12885 / 3.06133 / 3.09011 | 6.17525 / 6.28602 / 6.50379 | 4.11000 / 4.03174 / 4.03227 |
| Soft28Latest | 3.11471 / 3.09953 / 3.10686 | 3.15181 / 3.08231 / 3.11095 | 6.36509 / 6.50666 / 6.73841 | 4.11918 / 4.04260 / 4.03997 |
| Soft28Broken | 3.11817 / 3.09855 / 3.10844 | 3.15283 / 3.08432 / 3.11632 | 6.35610 / 6.52229 / 6.76185 | 4.12493 / 4.04058 / 4.04280 |
| Q8 | 3.09691 / 3.07855 / 3.08855 | 3.12925 / 3.06191 / 3.09063 | 6.17508 / 6.28358 / 6.50614 | 4.11037 / 4.03177 / 4.03233 |
| Q6 | 3.09679 / 3.07821 / 3.08812 | 3.12813 / 3.05936 / 3.08989 | 6.17518 / 6.29031 / 6.50509 | 4.11003 / 4.03032 / 4.03150 |
| Q4 | 3.09793 / 3.07866 / 3.08966 | 3.12754 / 3.05990 / 3.09119 | 6.17826 / 6.29315 / 6.51388 | 4.10967 / 4.02932 / 4.03391 |
| Q3 | 3.09930 / 3.08354 / 3.09204 | 3.13006 / 3.06915 / 3.09634 | 6.19872 / 6.29676 / 6.50654 | 4.11060 / 4.03547 / 4.03601 |
| Q2 | 3.11118 / 3.09116 / 3.10086 | 3.14353 / 3.08022 / 3.11141 | 6.22718 / 6.36334 / 6.56757 | 4.12141 / 4.03966 / 4.04215 |
| Q1 | 3.11629 / 3.09804 / 3.11008 | 3.14893 / 3.08574 / 3.12966 | 6.25029 / 6.39552 / 6.62265 | 4.12232 / 4.04539 / 4.04591 |
| Signs | 3.11706 / 3.09832 / 3.11082 | 3.14966 / 3.08517 / 3.12801 | 6.23290 / 6.39095 / 6.61732 | 4.12403 / 4.04658 / 4.04806 |

These are mean numbers of changed bits in the final 28 signs
compared with each model's own full-precision child messages.
Q4 changed less than half a bit on average in the intact tree.

| Width | Intact | Latest | Broken |
|---|---:|---:|---:|
| Q8 | 0.03101 / 0.03101 / 0.03162 | 0.03931 / 0.03650 / 0.04004 | 0.03784 / 0.03674 / 0.03699 |
| Q6 | 0.12488 / 0.12134 / 0.12524 | 0.15466 / 0.15198 / 0.15442 | 0.13892 / 0.14160 / 0.14294 |
| Q4 | 0.48132 / 0.49487 / 0.48596 | 0.58948 / 0.59644 / 0.60730 | 0.53955 / 0.53857 / 0.54370 |
| Q3 | 0.94604 / 0.97461 / 0.95923 | 1.10327 / 1.14600 / 1.13831 | 1.00500 / 1.02368 / 1.03271 |
| Q2 | 1.81140 / 1.80847 / 1.78711 | 1.69336 / 1.70166 / 1.71545 | 1.37146 / 1.39160 / 1.41211 |
| Q1 | 2.29028 / 2.33447 / 2.29443 | 1.86194 / 1.86768 / 1.87927 | 1.44067 / 1.45068 / 1.46497 |
| Signs | 2.36938 / 2.41309 / 2.36353 | 1.86877 / 1.87744 / 1.88330 | 1.44165 / 1.45544 / 1.47168 |

## What each bit means

Use the frozen [Soft28 tree from F477](../00477-subword-edgewidth/README.md).
Each 48-ID child produces 28 tanh values. For every value, save
the sign, counting zero as nonnegative. The remaining bits
identify equal-width bins for its magnitude between zero
and one. Read back the midpoint of that bin with the
original sign. Q3 has three bits per coordinate. Its four
possible magnitudes are .125, .375, .625 and .875. Every
record in the file uses the same precision. There is no
calibration, learned codebook or per-record scale.

The parent reads the two serialized children in chronological
order, then emits 28 hard bits. On every forecast the reader
gets those bits plus 14 recent literal IDs, 14 bits per ID.
The entire delivered packet costs 28 bytes and 16 reader
positions, including the two learned positions. The two
intermediate records pack together without padding and need
7 bytes per bit of precision. Retaining the intermediates
and final packet together adds their two storage costs.
[Model and feature costs](../00477-subword-edgewidth/README.md#costs-beyond-the-packet)
are unchanged. This comparison covers one merge. It makes
no claim about deeper trees, training speed or deployed
working memory.

## Controls and setup

Latest uses a tree trained with the recent span twice.
Broken trained with another story's older span and receives
the correct pair here. Swap instead replaces just the
older child at inference with the story half a panel away.
All true recent literals and targets stay unchanged. The
full controls use FP16 intermediate messages. At each
tested width the rounded controls use the same coding
rule as the intact model.

Raw16 sends 16 literal IDs. Original uses the unmodified
[F463](../00463-subword-envelope/README.md) message for
just the most recent 48 IDs preceding the literal suffix.
Direct uses the features of both spans to predict one
hard message in a single compressor. Bit112 is a trained
binary model sending 112 signs per child. At Q4 the
intermediate byte counts are identical. Huffman includes
a six-bit count, uses 28 delivered bytes and needs more
reader positions.

Each gate uses the same 5,000 paired bootstrap draws on
whole donor pairs. Costs are in bits per predicted subword.
Each of the eight consecutive targets is scored before
its own correct value becomes visible. The Old slice
requires an ID present in the earlier 48 IDs alone,
containing an ASCII letter and seen at most 400,000 times
in training. New excludes the entire visible 110-ID history.
Both exclude the donor span and answers already supplied.
These rules identified 1,551 / 1,563 / 1,575 Old and
26,245 / 26,603 / 26,522 New targets.

Before evaluating rounded codes, replay all required
F469 and F477 reference packets and predictions on each
existing panel. The raw evidence check required at least
.02 saved overall by 110 versus 62 literals, and .20 on
at least 200 Old targets against both shorter input and
earlier displacement. Both intact full models had to
pass their original practice-matched gates. All required
lower bounds were positive. Selected setup contrasts follow.

| Model | Savings over | F348 | Shard 44 | Shard 40 |
|---|---|---:|---:|---:|
| Raw | Raw62 | 0.14221 [0.13438, 0.15004] | 0.14531 [0.13764, 0.15335] | 0.14614 [0.13774, 0.15434] |
| Raw | Raw62 on Old | 2.64386 [2.47158, 2.81554] | 2.71087 [2.54137, 2.88218] | 2.70752 [2.53530, 2.87878] |
| Raw | Swap on Old | 3.31409 [3.11180, 3.51877] | 3.34878 [3.15480, 3.54160] | 3.31295 [3.11797, 3.50595] |
| Soft28 | Latest | 0.01779 [0.01390, 0.02166] | 0.02076 [0.01686, 0.02464] | 0.01843 [0.01459, 0.02229] |
| Soft28 | Broken | 0.02125 [0.01730, 0.02517] | 0.01978 [0.01589, 0.02360] | 0.02001 [0.01607, 0.02390] |
| Soft28 | Latest on Old | 0.18984 [0.15189, 0.23068] | 0.22063 [0.17974, 0.26250] | 0.23462 [0.19332, 0.27710] |
| Soft28 | Latest on New | 0.00918 [0.00329, 0.01517] | 0.01086 [0.00492, 0.01677] | 0.00770 [0.00165, 0.01377] |
| Soft28 | Huffman | −0.00276 [−0.01220, 0.00672] | 0.00516 [−0.00448, 0.01457] | −0.00585 [−0.01521, 0.00378] |
| Direct | Latest | 0.01825 [0.01445, 0.02207] | 0.01862 [0.01486, 0.02229] | 0.02016 [0.01623, 0.02398] |
| Direct | Broken | 0.02030 [0.01649, 0.02410] | 0.02307 [0.01930, 0.02676] | 0.02071 [0.01681, 0.02456] |
| Direct | Latest on Old | 0.19033 [0.15398, 0.22809] | 0.25426 [0.21176, 0.29691] | 0.24605 [0.20536, 0.28947] |
| Direct | Latest on New | 0.00997 [0.00430, 0.01590] | 0.00550 [−0.00014, 0.01118] | 0.01087 [0.00492, 0.01682] |
| Direct | Huffman | −0.00145 [−0.01072, 0.00775] | 0.00747 [−0.00218, 0.01688] | −0.00534 [−0.01474, 0.00395] |

## Exposure and replication

Reuse the two [F469 panels](../00469-subword-bitmerge/README.md)
in full, including eight cases with a training match on the
first panel. On open shard 40, exclude canonical document
matches against F257 source shards and shards 42 to 44.
Of 100,000 stories, 83,773 were too short, four were
duplicates and 52 sampled windows crossed blank lines.
This left 16,171 interior windows. In the shuffled reserve
of 9,216, seven had exact training matches on a 48-ID
leaf and five on the last 24 IDs. Exclude all twelve.
Keep 8,192 survivor stories, one window each. Use only
the last 118 IDs of the 214-ID windows. Shard 40 supplies
new stories for this comparison, though other open studies
may have sampled them. The closed exam stayed sealed.

For replication use source commit `1fc48947`, F477 and
its verified dependencies, the open JSON shards, F146
cache and a 4090. With a fresh `OUT`, run `make test
preflight` in this directory. Check admission evidence
before `make run verify`. Four local tests, both shared
suites, a fresh terminal replay and the independent CPU
audit passed. The audit checked exposure, fields, costs,
intervals and decisions. All trained models remained
frozen. These are open results from one family of
checkpoints.
