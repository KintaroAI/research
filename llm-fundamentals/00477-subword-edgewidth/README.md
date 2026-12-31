# F477 · Magnitudes let a small tree approach direct compression

**Primary negative. Both FP16 alternatives passed.**
· [Plan](../tasks/00465-subword-edgewidth.md)
· [Gates](../tasks/00465-subword-edgewidth.json)
· [Study](../dev/subword_edgewidth.py)
· [Training](../dev/edgewidth_fit.py)
· [Packets](../dev/edgewidth_io.py)
· [Scoring](../dev/edgewidth_score.py)
· [Tests](../dev/test_subword_edgewidth.py)
· [CPU audit](../dev/audit477.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00477/001_edgewidth/verified.json)

A parent combining **two 28-coordinate FP16 messages** matched
the required prediction tolerance against Direct, which reads
all 96 source IDs through the original features. The parent
paid **0.00131 / 0.00231** extra bits per predicted subword.
The upper paired 95% bounds were **0.00427 / 0.00524**, below
the .01 allowance. Both methods finally sent **28 hard bits**
plus 14 literal IDs, occupying **28 bytes and 16 positions**.

Giving each child **112 binary coordinates** helped. This
wider tree passed all tests of older evidence against
matched recent-only and mismatched training. It missed the
stricter goal of approaching Direct. Its penalty was .01078
on the first panel and .00898 on the second. Even the
second panel's upper bound of .01239 exceeded the allowance.

The result gives us a useful small tree with an expensive
intermediate channel. Two Soft28 child messages take **112
bytes**, four times the space of the pair in Bit112. Removing
magnitudes from these trained messages at evaluation raised
prediction cost by **.02014 / .01955**. Testing two to four
bits per coordinate is a natural next step.

## What added value?

All pairs of results refer to **F348 / shard 44**, the same
two panels of 8,192 passages as [F469](../00469-subword-bitmerge/README.md).
Scores use the next eight true subwords. Lower absolute cost
is better. Positive savings favor the method on the left.
Confidence intervals use 5,000 draws of whole story pairs
matched for displacement. No correction for multiple
secondary comparisons was applied.

Direct now has its **own** recent-only and mismatched controls.
Its gain over its own recent-only model was **.01825 / .01862**,
compared with .03546 / .03869 against F469's smaller recent-only
tree. The larger model had an advantage even without earlier
text. The gain from earlier text remains clear.

| Method | Intact cost | Latest training | Broken training | Swap at test |
|---|---:|---:|---:|---:|
| Bit28 | 3.12420 / 3.10428 | 3.13108 / 3.11515 | 3.12727 / 3.10768 | 3.29351 / 3.27897 |
| Bit112 | 3.10640 / 3.08545 | 3.12177 / 3.10814 | 3.12577 / 3.10685 | 3.23196 / 3.21158 |
| Soft28 | 3.09692 / 3.07877 | 3.11471 / 3.09953 | 3.11817 / 3.09855 | 3.23939 / 3.22462 |
| Soft112 | 3.09649 / 3.07717 | 3.11395 / 3.09744 | 3.11715 / 3.09769 | 3.23893 / 3.22410 |
| Direct | 3.09561 / 3.07647 | 3.11386 / 3.09508 | 3.11592 / 3.09953 | 3.20418 / 3.18889 |

Latest sees the same recent span twice, including in training.
Broken gets an unrelated earlier span in training, then correct
spans here. Swap replaces the earlier span with a donor from
half a panel away only at test. The later span and suffix
stay correct.

Raw16 sends 16 literal IDs. Original uses F463 on only the
recent 48-ID span plus its literal suffix. Huffman sends as
many literal IDs as fit the same 28 bytes. Old and New refer
to subsets of the same eight forecast targets. Old targets
occur only in the earlier 48 IDs and contain an ASCII letter
with training frequency at most 400,000 per ID. New targets
are absent from all 110 context IDs. Both exclude the donor
span and earlier answers. The panels had 1,551 / 1,563 Old
and 26,245 / 26,603 New targets.

| Input | Mean cost | First subword | Old | New |
|---|---:|---:|---:|---:|
| Raw16 | 3.29284 / 3.27847 | 3.35788 / 3.29520 | 6.67923 / 6.80941 | 4.29250 / 4.21395 |
| Raw62 | 2.71615 / 2.71794 | 2.66430 / 2.63235 | 6.15968 / 6.34402 | 3.91189 / 3.85968 |
| Raw110 | 2.57393 / 2.57262 | 2.49902 / 2.49567 | 3.51582 / 3.63315 | 3.85059 / 3.79274 |
| Huffman | 3.09416 / 3.08394 | 3.12774 / 3.05074 | 6.50589 / 6.67703 | 4.13608 / 4.06153 |
| Original | 3.15472 / 3.14072 | 3.19982 / 3.14468 | 6.40405 / 6.56456 | 4.14270 / 4.07060 |
| Bit28 | 3.12420 / 3.10428 | 3.15600 / 3.09154 | 6.19994 / 6.33330 | 4.13481 / 4.05581 |
| Bit112 | 3.10640 / 3.08545 | 3.13834 / 3.06389 | 6.17366 / 6.29280 | 4.11735 / 4.03422 |
| Soft28 | 3.09692 / 3.07877 | 3.12885 / 3.06133 | 6.17525 / 6.28602 | 4.11000 / 4.03174 |
| Soft112 | 3.09649 / 3.07717 | 3.12865 / 3.06438 | 6.14736 / 6.29094 | 4.10971 / 4.02673 |
| Direct | 3.09561 / 3.07647 | 3.12616 / 3.05860 | 6.15729 / 6.26335 | 4.10780 / 4.03059 |

Direct and both FP16 models used 16 positions versus about
24.6 for Huffman. Their differences against Huffman all
included zero. These comparisons do not prove equivalence.
With the full 110 literal IDs the reader was still much
better than with any short packet.

## Width and precision

The Cost rows give average savings from the change. Latest
and Broken rows show how much the change increased the
benefit of genuine pairing over training on duplicates or
unrelated earlier spans. Each interval uses the same stories
in both conditions and both controls.

| Change | Savings | F348 | Shard 44 |
|---|---|---:|---:|
| Bit28 to Bit112 | Cost | 0.01780 [0.01352, 0.02179] | 0.01883 [0.01475, 0.02295] |
| Bit28 to Bit112 | Latest | 0.00850 [0.00291, 0.01402] | 0.01182 [0.00606, 0.01745] |
| Bit28 to Bit112 | Broken | 0.01631 [0.01087, 0.02177] | 0.01801 [0.01271, 0.02354] |
| Soft28 to Soft112 | Cost | 0.00043 [−0.00209, 0.00300] | 0.00160 [−0.00085, 0.00412] |
| Soft28 to Soft112 | Latest | −0.00033 [−0.00385, 0.00324] | −0.00050 [−0.00398, 0.00291] |
| Soft28 to Soft112 | Broken | −0.00058 [−0.00416, 0.00292] | 0.00074 [−0.00280, 0.00438] |
| Bit28 to Soft28 | Cost | 0.02728 [0.02321, 0.03111] | 0.02551 [0.02154, 0.02944] |
| Bit28 to Soft28 | Latest | 0.01091 [0.00572, 0.01607] | 0.00989 [0.00465, 0.01519] |
| Bit28 to Soft28 | Broken | 0.01818 [0.01298, 0.02332] | 0.01638 [0.01124, 0.02140] |
| Bit112 to Soft112 | Cost | 0.00991 [0.00656, 0.01336] | 0.00828 [0.00498, 0.01167] |
| Bit112 to Soft112 | Latest | 0.00208 [−0.00251, 0.00677] | −0.00243 [−0.00691, 0.00202] |
| Bit112 to Soft112 | Broken | 0.00128 [−0.00322, 0.00580] | −0.00089 [−0.00546, 0.00371] |

The binary model benefited from more coordinates. The FP16
model had little measured gain from additional width.
Switching from binary to FP16 at width 28 helped with
exactly the same parameters and initialization. Changing
width also added 129,108 parameters. These results combine
the effects of precision during training and at inference.

## Registered comparisons

Using earlier evidence required saving at least .02 against
Raw16, .01 each against Original, Latest, Broken and Swap,
and .10 each on Old against Latest and Swap. All lower
95% bounds had to exceed zero on both panels. Direct,
Soft28, Soft112 and Bit112 passed. Bit28 missed Latest on
F348 and Broken on both panels.

To approach Direct we further required at least .01 over
Bit28 with positive lower bounds, plus a loss relative to
Direct of less than .01 even at the upper bound. Bit112
missed the point requirement on F348 and the uncertainty
requirement on shard 44. Both FP16 trees passed. Signs
replaces both FP16 children with their signs at inference
to measure dependence on magnitudes without retraining. Negative savings mean higher cost.

| Bit28 savings over | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.03052 [0.02541, 0.03573] | 0.03644 [0.03106, 0.04164] |
| Raw16 | 0.16863 [0.16130, 0.17603] | 0.17418 [0.16675, 0.18188] |
| Latest | 0.00688 [0.00233, 0.01156] | 0.01087 [0.00633, 0.01557] |
| Broken | 0.00307 [−0.00147, 0.00755] | 0.00339 [−0.00114, 0.00802] |
| Swap | 0.16930 [0.16244, 0.17664] | 0.17469 [0.16769, 0.18196] |
| Latest on Old | 0.19139 [0.14386, 0.23821] | 0.18370 [0.13903, 0.22847] |
| Swap on Old | 0.53745 [0.47308, 0.60534] | 0.54729 [0.48175, 0.61565] |
| Latest on New | −0.00239 [−0.00971, 0.00510] | −0.00157 [−0.00877, 0.00542] |
| Direct | −0.02859 [−0.03256, −0.02443] | −0.02782 [−0.03184, −0.02382] |
| Huffman | −0.03004 [−0.03955, −0.02071] | −0.02035 [−0.02995, −0.01089] |

| Bit112 savings over | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.04833 [0.04322, 0.05362] | 0.05527 [0.04992, 0.06049] |
| Raw16 | 0.18644 [0.17886, 0.19401] | 0.19302 [0.18529, 0.20076] |
| Latest | 0.01538 [0.01131, 0.01954] | 0.02269 [0.01849, 0.02693] |
| Broken | 0.01938 [0.01517, 0.02360] | 0.02140 [0.01702, 0.02567] |
| Swap | 0.12556 [0.11917, 0.13219] | 0.12613 [0.11950, 0.13290] |
| Latest on Old | 0.18828 [0.14576, 0.23131] | 0.24209 [0.19826, 0.28702] |
| Swap on Old | 0.46340 [0.40434, 0.52586] | 0.45910 [0.39718, 0.52201] |
| Latest on New | 0.00633 [−0.00001, 0.01286] | 0.01293 [0.00651, 0.01917] |
| Bit28 | 0.01780 [0.01352, 0.02179] | 0.01883 [0.01475, 0.02295] |
| Direct | −0.01078 [−0.01415, −0.00734] | −0.00898 [−0.01239, −0.00562] |
| Huffman | −0.01224 [−0.02154, −0.00300] | −0.00151 [−0.01113, 0.00779] |

| Soft28 savings over | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.05780 [0.05270, 0.06299] | 0.06195 [0.05682, 0.06702] |
| Raw16 | 0.19591 [0.18803, 0.20336] | 0.19969 [0.19186, 0.20775] |
| Latest | 0.01779 [0.01390, 0.02166] | 0.02076 [0.01686, 0.02464] |
| Broken | 0.02125 [0.01730, 0.02517] | 0.01978 [0.01589, 0.02360] |
| Swap | 0.14247 [0.13575, 0.14903] | 0.14584 [0.13889, 0.15283] |
| Latest on Old | 0.18984 [0.15189, 0.23068] | 0.22063 [0.17974, 0.26250] |
| Swap on Old | 0.46034 [0.40025, 0.52100] | 0.46925 [0.41005, 0.52963] |
| Latest on New | 0.00918 [0.00329, 0.01517] | 0.01086 [0.00492, 0.01677] |
| Bit28 | 0.02728 [0.02321, 0.03111] | 0.02551 [0.02154, 0.02944] |
| Direct | −0.00131 [−0.00427, 0.00170] | −0.00231 [−0.00524, 0.00065] |
| Huffman | −0.00276 [−0.01220, 0.00672] | 0.00516 [−0.00448, 0.01457] |
| Signs | 0.02014 [0.01686, 0.02338] | 0.01955 [0.01625, 0.02270] |

| Soft112 savings over | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.05823 [0.05315, 0.06350] | 0.06355 [0.05841, 0.06855] |
| Raw16 | 0.19635 [0.18857, 0.20381] | 0.20129 [0.19342, 0.20919] |
| Latest | 0.01746 [0.01348, 0.02148] | 0.02026 [0.01647, 0.02402] |
| Broken | 0.02066 [0.01677, 0.02461] | 0.02051 [0.01648, 0.02440] |
| Swap | 0.14244 [0.13581, 0.14907] | 0.14692 [0.13999, 0.15399] |
| Latest on Old | 0.21609 [0.17383, 0.25893] | 0.21634 [0.17771, 0.25742] |
| Swap on Old | 0.50509 [0.43958, 0.57086] | 0.48618 [0.42425, 0.54990] |
| Latest on New | 0.00655 [0.00047, 0.01270] | 0.01190 [0.00610, 0.01757] |
| Bit28 | 0.02771 [0.02369, 0.03179] | 0.02711 [0.02325, 0.03101] |
| Direct | −0.00088 [−0.00368, 0.00208] | −0.00071 [−0.00358, 0.00222] |
| Huffman | −0.00233 [−0.01175, 0.00692] | 0.00676 [−0.00296, 0.01628] |
| Signs | 0.01440 [0.01146, 0.01727] | 0.01488 [0.01191, 0.01781] |

| Direct savings over | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.05911 [0.05406, 0.06421] | 0.06426 [0.05908, 0.06928] |
| Raw16 | 0.19722 [0.18935, 0.20470] | 0.20200 [0.19428, 0.20967] |
| Latest | 0.01825 [0.01445, 0.02207] | 0.01862 [0.01486, 0.02229] |
| Broken | 0.02030 [0.01649, 0.02410] | 0.02307 [0.01930, 0.02676] |
| Swap | 0.10857 [0.10257, 0.11449] | 0.11242 [0.10595, 0.11898] |
| Latest on Old | 0.19033 [0.15398, 0.22809] | 0.25426 [0.21176, 0.29691] |
| Swap on Old | 0.41694 [0.35840, 0.47423] | 0.43677 [0.37832, 0.49697] |
| Latest on New | 0.00997 [0.00430, 0.01590] | 0.00550 [−0.00014, 0.01118] |
| Bit28 | 0.02859 [0.02443, 0.03256] | 0.02782 [0.02382, 0.03184] |
| Huffman | −0.00145 [−0.01072, 0.00775] | 0.00747 [−0.00218, 0.01688] |

## How the delivered bits changed

The following counts give mean changes in the 28-bit root.
Absolute values of .99 or more count as saturated. Bit112
always transmits signs. Near-zero saturation in the FP16
messages and the penalty from using just their signs both
support testing coarse quantization. The penalty could
reflect the reader receiving an unfamiliar distribution
of magnitudes as well as lost information.

| Method | Saturated fraction | Distinct roots | Swap changes | Signs changes |
|---|---:|---:|---:|---:|
| Bit112 | 1.00000 / 1.00000 | 8171 / 8179 | 6.36877 / 6.36194 | — |
| Bit112Latest | 1.00000 / 1.00000 | 8159 / 8167 | 0.00000 / 0.00000 | — |
| Bit112Broken | 1.00000 / 1.00000 | 8164 / 8164 | 0.77673 / 0.79065 | — |
| Soft28 | 0.00000 / 0.00000 | 8168 / 8172 | 6.00415 / 5.99707 | 2.36938 / 2.41309 |
| Soft28Latest | 0.00000 / 0.00000 | 8153 / 8160 | 0.00000 / 0.00000 | 1.86877 / 1.87744 |
| Soft28Broken | 0.00000 / 0.00000 | 8164 / 8174 | 0.39221 / 0.39429 | 1.44165 / 1.45544 |
| Soft112 | 0.00000 / 0.00001 | 8169 / 8172 | 6.16602 / 6.17871 | 2.00793 / 1.98181 |
| Soft112Latest | 0.00007 / 0.00005 | 8156 / 8162 | 0.00000 / 0.00000 | 1.77563 / 1.76086 |
| Soft112Broken | 0.00036 / 0.00028 | 8165 / 8168 | 0.46521 / 0.46167 | 1.98230 / 1.99023 |

## Huffman against the practice controls

Positive savings favor the fitted control over Huffman.

| Control | F348 | Shard 44 |
|---|---:|---:|
| Bit28 Latest | −0.03692 [−0.04608, −0.02768] | −0.03122 [−0.04058, −0.02211] |
| Bit28 Broken | −0.03311 [−0.04216, −0.02401] | −0.02374 [−0.03316, −0.01451] |
| Bit112 Latest | −0.02761 [−0.03689, −0.01849] | −0.02420 [−0.03348, −0.01508] |
| Bit112 Broken | −0.03161 [−0.04079, −0.02236] | −0.02292 [−0.03232, −0.01362] |
| Soft28 Latest | −0.02055 [−0.02972, −0.01126] | −0.01560 [−0.02491, −0.00638] |
| Soft28 Broken | −0.02401 [−0.03341, −0.01478] | −0.01461 [−0.02396, −0.00559] |
| Soft112 Latest | −0.01979 [−0.02933, −0.01046] | −0.01350 [−0.02302, −0.00444] |
| Soft112 Broken | −0.02299 [−0.03251, −0.01379] | −0.01375 [−0.02315, −0.00451] |
| Direct Latest | −0.01970 [−0.02906, −0.01062] | −0.01115 [−0.02011, −0.00208] |
| Direct Broken | −0.02176 [−0.03108, −0.01259] | −0.01560 [−0.02490, −0.00651] |

## What changed inside the compressor

Each child sees a different 48-ID span through the same
frozen Transformer A and [F440](../00440-subword-courier/README.md)
writer. For each block of 16 IDs it gets a representation
of the first 15 and the last ID's embedding. This gives six
256-dimensional vectors per child. Direct projects the
features from both spans into a shared hidden layer and
makes one 28-bit output, skipping the two child codes.

Each tree starts from the [F463](../00463-subword-envelope/README.md)
compressor and receiver and the initial F469 merge. In the
wide trees an extra projection of the same hidden vector
produces 84 more coordinates. Corresponding new parent
weights start at zero. Both wide designs start with the
same parameters, as do both narrow designs. At the start
all trees send the latest F463 signs exactly.

Each child applies tanh and transmits either its signs or
FP16 values. The latter go through the same BF16 matrix
operations as the binary messages. The final merge adds a
residual of .25 times the **signs** of the latest child's
first 28 coordinates before taking the 28 output signs.
All signs use a straight-through gradient. After decoding
these hard bits to two vectors, the frozen Transformer B
reads the 14 recent literal IDs. Score eight predictions
in order, each before revealing that answer.

Estimate the benefit of older evidence relative to **Latest**
trained and tested on a duplicate of the recent span and
**Broken** trained on the older span from halfway around the
batch and tested on intact stories. **Swap** tests a trained
model with its own older message replaced by the message
from half a panel away. The recent span, literals and targets
stay fixed.

## Costs beyond the packet

| Method | Two child records together | With delivered packet | Added FP32 parameters including receiver |
|---|---:|---:|---:|
| Bit28 | 7 B | 35 B | 1,124,408 |
| Bit112 | 28 B | 56 B | 1,253,516 |
| Soft28 | 112 B | 140 B | 1,124,408 |
| Soft112 | 448 B | 476 B | 1,253,516 |
| Direct | 0 B | 28 B | 1,866,268 |

A fixed-stride record for both children has no delimiters.
Each merge reads back the serialized record. Each final
forecast reads back the 28-bit output and 14 literal IDs
of 14 bits each, including the interventions. Direct still
needs the 12 source features as inputs, 6,144 bytes in
FP16, shared with all trees. The table counts intermediate
storage if retained. It excludes transient inputs,
activations, optimizer state and the frozen systems.

Each model has a 277,504-parameter receiver. The two frozen
language models use 6,764,544 parameters each. The frozen
F440 writer has 2,626,048 parameters plus a four-byte scale.
Huffman relies on the training-based codebook and a six-bit
length field inside its 28 bytes. Huffman uses a variable
number of receiver positions, averaging 24.60 / 24.63 here.

## Setup and limits

The original F469 panel from F348 and the second panel from
open shard 44 have 8,192 rows each. Eight F348 rows have
exact training matches on a 48-ID leaf or the last 24 IDs.
The second panel was screened for those matches in F469.
These are both reused development panels. The closed exam
stayed sealed.

Before any new fitting, all required F469 packets and costs
replayed from the terminal checkpoints, including the
existing 28-bit tree, its controls, Direct and Huffman.
Adding the earlier 48 literal IDs to the newest 62 saved
.14221 / .14531 overall. On 1,551 / 1,563 Old targets
it saved 2.64386 / 2.71087 over the short suffix and
3.31409 / 3.34878 over displacement. These exceeded floors
of .02 overall and .20 on at least 200 Old targets, with
positive lower confidence limits. Each new fit passed its
initial identity, causal prediction, wire, isolation and
disposable update checks.

Each new fit used the same 2,097,152 windows from F469, in the
same order. Windows can overlap. The 11 fits took 8,192
AdamW updates each, with 256 examples per update. Warm up
to .0005 for 256 steps then use cosine decay to .00005,
clipping the gradient norm to one. Minimize next-eight
cross-entropy. Keep terminal weights. Compare one seed only.

The training feature cache matched F469 exactly. Swapping
the full root on 512 pilot stories had to raise prediction
cost by .02 at both 2,048 and 8,192 updates. The smallest
observed increase across the 22 checks was .36921. Logged
update and pilot times on a shared 4090 ranged from 35.3
to 52.9 seconds per fit, excluding input preparation and
reporting. They do not measure relative speed.

To reproduce, use source commit `7993d72d` with verified
F469 and its dependencies on a 4090. Set a fresh `OUT`
and run `make test preflight` in this directory. Inspect
admission evidence before `make run verify` for an authorized
replication. Four local tests, both shared suites, a fresh
replay of all outputs and an independent CPU audit of costs,
packets, logs, intervals and decisions passed.

The preserved messages here represent a single pair of
adjacent spans. This test does not establish recursive
reuse at greater depth, stability as the writer evolves,
or a general vocabulary. Additional training seeds and
unseen stories remain important for confirmation.
