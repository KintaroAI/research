# F469 · Merging two 28-bit summaries trails direct compression

**Negative for the tree. Direct compression passed the secondary test.**
· [Plan](../tasks/00457-subword-bitmerge.md)
· [Gates](../tasks/00457-subword-bitmerge.json)
· [Panel](../dev/bitmerge_panel.py)
· [Study](../dev/subword_bitmerge.py)
· [Training](../dev/bitmerge_fit.py)
· [Wire format](../dev/bitmerge_io.py)
· [Scoring](../dev/bitmerge_score.py)
· [Tests](../dev/test_subword_bitmerge.py)
· [CPU audit](../dev/audit469.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00469/001_bitmerge/verified.json)

Two 48-ID spans contain useful information for the next subwords.
**Direct** access to the features of both spans before
compressing to 28 bits saved **0.03546 / 0.03869 bits per
subword** over retraining on just the newer span. A tree
with two 28-bit children saved only **0.00688 / 0.01087**.
The secondary control with a frozen child also fell short.

The older child affected the prediction. Replacing it with
another story's message cost **0.16930 / 0.17469**. Yet the
intact tree gained only **0.00307 / 0.00339** over a tree
trained on mismatched pairs. Both intervals include zero.
Damaging an input can greatly overstate how much it helps
compared with giving the model practice without it.

Reusing the operation on four leaves **increased** prediction
cost by 0.00528 / 0.00494 over two leaves. Repeats found only
in the oldest 96 IDs became easier to predict. Targets absent
from the 206-ID context and the displaced older span became
harder. The pair-trained merge did not transfer on average.

## How much did the older child help?

Each result gives F348 then the fresh open panel from shard 44.
Scores compare 8,192 passages per panel. The target is the next
eight subwords, each scored before revealing that answer. Savings
are positive for an improvement. Brackets give paired 95%
intervals from 5,000 bootstrap draws of whole story pairs. A
pair consists of a story and the donor half a panel away.

All fitted arms deliver a 28-bit summary and 14 literal IDs as **28
bytes in 16 reader positions**. Raw16 uses that entire budget
for literals. Original uses [F463](../00463-subword-envelope/README.md)
on the most recent 48 IDs preceding the literal suffix. Latest
duplicates that span, Broken substitutes a donor for the older
span in training only, and Fixed keeps the original child
compressor frozen. Direct lacks separate child messages and
has more parameters. Huffman fits 24.60 / 24.63 literal IDs
on average into the same bytes.

At two leaves the tree had to save at least .02 against Raw16,
.01 each against Original, Latest, Broken and displacement,
and .10 each on Old targets against Latest and displacement.
Every lower bound had to exceed zero on each panel.

| Savings from Tree on two leaves | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.03052 [0.02541, 0.03573] | 0.03644 [0.03106, 0.04164] |
| Raw16 | 0.16863 [0.16130, 0.17603] | 0.17418 [0.16675, 0.18188] |
| Latest | 0.00688 [0.00233, 0.01156] | 0.01087 [0.00633, 0.01557] |
| Broken | 0.00307 [−0.00147, 0.00755] | 0.00339 [−0.00114, 0.00802] |
| Displaced | 0.16930 [0.16244, 0.17664] | 0.17469 [0.16769, 0.18196] |
| Reverse | 0.02000 [0.01646, 0.02365] | 0.02123 [0.01770, 0.02477] |
| Direct | −0.02859 [−0.03256, −0.02443] | −0.02782 [−0.03184, −0.02382] |
| Old vs Latest | 0.19139 [0.14386, 0.23821] | 0.18370 [0.13903, 0.22847] |
| Old vs displacement | 0.53745 [0.47308, 0.60534] | 0.54729 [0.48175, 0.61565] |
| New | −0.00239 [−0.00971, 0.00510] | −0.00157 [−0.00877, 0.00542] |
| Single | 0.02918 [0.02464, 0.03372] | 0.03278 [0.02809, 0.03737] |
| Huffman | −0.03004 [−0.03955, −0.02071] | −0.02035 [−0.02995, −0.01089] |

Displacement substitutes the donor's older message for the
real one at inference. Reverse exchanges the input order.
Single compares the tree's latest leaf alone to Original,
with each using its own receiver. This single-leaf retuning
already accounts for most of the apparent gain over Original.
The tree exceeded the allowed .02 penalty against Direct on
both panels, even at the favorable interval endpoints.

| Savings from Fixed on two leaves | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.02476 [0.02025, 0.02948] | 0.02785 [0.02329, 0.03231] |
| Raw16 | 0.16287 [0.15538, 0.17021] | 0.16560 [0.15828, 0.17309] |
| Latest | 0.00111 [−0.00338, 0.00559] | 0.00228 [−0.00216, 0.00668] |
| Broken | −0.00270 [−0.00716, 0.00171] | −0.00519 [−0.00968, −0.00067] |
| Displaced | 0.16728 [0.16014, 0.17432] | 0.16695 [0.16007, 0.17401] |
| Reverse | 0.02230 [0.01836, 0.02621] | 0.02295 [0.01924, 0.02670] |
| Direct | −0.03435 [−0.03852, −0.03024] | −0.03640 [−0.04042, −0.03225] |
| Old vs Latest | 0.12900 [0.08631, 0.17181] | 0.12826 [0.08498, 0.17224] |
| Old vs displacement | 0.47900 [0.41472, 0.54308] | 0.47930 [0.41390, 0.54274] |
| New | −0.00147 [−0.00828, 0.00555] | −0.00300 [−0.00963, 0.00363] |
| Single | 0.03188 [0.02880, 0.03491] | 0.03132 [0.02824, 0.03432] |
| Huffman | −0.03581 [−0.04523, −0.02625] | −0.02893 [−0.03845, −0.01962] |

Fixed also missed the Latest and Broken margins. Direct passed
every secondary threshold. It improved over Latest even on
targets absent from the history. Against Huffman both its
intervals span zero. This does not establish equivalence.

| Savings from Direct on two spans | F348 | Shard 44 |
|---|---:|---:|
| Original | 0.05911 [0.05406, 0.06421] | 0.06426 [0.05908, 0.06928] |
| Raw16 | 0.19722 [0.18935, 0.20470] | 0.20200 [0.19428, 0.20967] |
| Latest | 0.03546 [0.03100, 0.03997] | 0.03869 [0.03412, 0.04316] |
| Broken | 0.03166 [0.02735, 0.03588] | 0.03121 [0.02686, 0.03571] |
| Displaced | 0.10857 [0.10257, 0.11449] | 0.11242 [0.10595, 0.11898] |
| Old vs Latest | 0.23404 [0.19186, 0.27729] | 0.25365 [0.20675, 0.30002] |
| Old vs displacement | 0.41694 [0.35840, 0.47423] | 0.43677 [0.37832, 0.49697] |
| New | 0.02461 [0.01764, 0.03169] | 0.02365 [0.01698, 0.03020] |
| Huffman | −0.00145 [−0.01072, 0.00775] | 0.00747 [−0.00218, 0.01688] |

## Does recursion give more context?

Here Previous means the same fitted model acting on two leaves.
The four-leaf gate required savings of .01 overall and .10 on Old
against both Previous and displacement, with positive lower bounds.
All four recursive variants missed. The largest improvements
occurred on repeats of subwords from the oldest span.

| Savings from Tree on four leaves | F348 | Shard 44 |
|---|---:|---:|
| Previous | −0.00528 [−0.00860, −0.00205] | −0.00494 [−0.00826, −0.00175] |
| Displaced | 0.17397 [0.16686, 0.18102] | 0.17429 [0.16718, 0.18153] |
| Reverse | 0.01855 [0.01495, 0.02214] | 0.02111 [0.01751, 0.02477] |
| Old vs Previous | 0.11812 [0.08644, 0.14959] | 0.11960 [0.09134, 0.14773] |
| Old vs displacement | 0.34643 [0.29368, 0.40001] | 0.39297 [0.34073, 0.44871] |
| New | −0.01712 [−0.02268, −0.01152] | −0.01529 [−0.02053, −0.00990] |

New compares with Latest on two leaves and with Previous on
four. It excludes IDs visible anywhere in the source, the
older donor span and earlier answers. Old requires the target
in the older 48 or 96 IDs, absent from all more recent IDs,
the donor span and earlier answers. It must contain an ASCII
letter and appear at most 400,000 times in training. These
slices are evaluation only. There were 1,551 / 1,563 Old and
26,245 / 26,603 New targets at two leaves, then 1,791 / 1,912
Old and 20,491 / 20,570 New at four.

## Absolute costs and messages

Numbers following a method give the number of 48-ID leaves,
except Raw where they give literal ID counts. The first
column averages all eight targets, the second scores just
the first. Old2 and Old4 refer to the two target slices
defined above. Lower is better throughout.

| Input | Mean | First | Old2 | Old4 |
|---|---:|---:|---:|---:|
| Raw14 | 3.35711 / 3.34027 | 3.43183 / 3.37373 | 6.75808 / 6.83660 | 6.42384 / 6.70866 |
| Raw16 | 3.29284 / 3.27847 | 3.35788 / 3.29520 | 6.67923 / 6.80941 | 6.35967 / 6.68167 |
| Raw62 | 2.71615 / 2.71794 | 2.66430 / 2.63235 | 6.15968 / 6.34402 | 5.97029 / 6.34041 |
| Raw110 | 2.57393 / 2.57262 | 2.49902 / 2.49567 | 3.51582 / 3.63315 | 5.90149 / 6.29871 |
| Raw206 | 2.46730 / 2.44584 | 2.39536 / 2.36946 | 3.30691 / 3.36541 | 4.13090 / 4.22998 |
| Huffman | 3.09416 / 3.08394 | 3.12774 / 3.05074 | 6.50589 / 6.67703 | 6.22107 / 6.53236 |
| Original | 3.15472 / 3.14072 | 3.19982 / 3.14468 | 6.40405 / 6.56456 | 6.18731 / 6.51173 |
| Latest1 | 3.13089 / 3.11468 | 3.16759 / 3.10352 | 6.39011 / 6.51571 | 6.18695 / 6.49704 |
| Latest2 | 3.13108 / 3.11515 | 3.16715 / 3.10326 | 6.39133 / 6.51700 | 6.18900 / 6.49853 |
| Latest4 | 3.13110 / 3.11518 | 3.16703 / 3.10336 | 6.39103 / 6.51700 | 6.18900 / 6.49853 |
| Broken1 | 3.12698 / 3.10729 | 3.16967 / 3.09456 | 6.38840 / 6.51136 | 6.16806 / 6.49621 |
| Broken2 | 3.12727 / 3.10768 | 3.16985 / 3.09459 | 6.38965 / 6.51474 | 6.16920 / 6.49697 |
| Broken4 | 3.12754 / 3.10784 | 3.17036 / 3.09497 | 6.39102 / 6.51507 | 6.17058 / 6.49800 |
| Direct2 | 3.09561 / 3.07647 | 3.12616 / 3.05860 | 6.15729 / 6.26335 | 6.16442 / 6.46404 |
| Fixed1 | 3.12284 / 3.10941 | 3.16043 / 3.10094 | 6.38278 / 6.54659 | 6.17935 / 6.51572 |
| Fixed2 | 3.12997 / 3.11287 | 3.16753 / 3.10420 | 6.26234 / 6.38873 | 6.18837 / 6.48690 |
| Fixed4 | 3.14415 / 3.12616 | 3.17683 / 3.12033 | 6.25563 / 6.36020 | 6.09575 / 6.39180 |
| Tree1 | 3.12554 / 3.10794 | 3.16354 / 3.09413 | 6.37013 / 6.51905 | 6.17577 / 6.47712 |
| Tree2 | 3.12420 / 3.10428 | 3.15600 / 3.09154 | 6.19994 / 6.33330 | 6.19827 / 6.49893 |
| Tree4 | 3.12948 / 3.10922 | 3.16173 / 3.09375 | 6.22047 / 6.33665 | 6.08015 / 6.37934 |

The table below counts changed bits out of 28. Two and Four
compare intact outputs against the same receiver with half
the source. Swap and Reverse compare each intervention with
the corresponding intact result. Broken learned to almost
completely ignore the older child.

| Method | Two | Two swap | Two reverse | Four | Four swap | Four reverse |
|---|---:|---:|---:|---:|---:|---:|
| Tree | 2.75793 / 2.77026 | 7.66003 / 7.65698 | 3.33044 / 3.37354 | 2.70312 / 2.69739 | 7.62842 / 7.64185 | 3.58850 / 3.60681 |
| Fixed | 2.77734 / 2.79187 | 7.55322 / 7.66431 | 3.90344 / 3.92529 | 2.99036 / 3.02258 | 7.79529 / 7.94287 | 4.29285 / 4.40991 |
| Latest | 0.02759 / 0.02783 | 0.00000 / 0.00000 | 7.53699 / 7.59656 | 0.00037 / 0.00049 | 0.00000 / 0.00000 | 8.25171 / 8.25635 |
| Broken | 0.01562 / 0.01624 | 0.02893 / 0.02954 | 7.41528 / 7.55554 | 0.01050 / 0.01062 | 0.02185 / 0.02136 | 8.13635 / 8.18726 |

Displacing the older span for Direct changed 5.81409 /
5.79700 bits.

Distinct 28-bit messages out of 8,192 and seconds spent
on updates and pilots with a shared 4090 follow. Times
exclude feature preparation and evaluation. The number of
distinct messages alone says little about their utility.

| Method | One | Two | Four | Trainable parameters | Seconds |
|---|---:|---:|---:|---:|---:|
| Tree | 8,141 / 8,139 | 8,155 / 8,164 | 8,138 / 8,155 | 1,124,408 | 46.4 |
| Fixed | 8,108 / 8,130 | 8,147 / 8,155 | 8,141 / 8,157 | 322,076 | 63.1 |
| Latest | 8,108 / 8,139 | 8,107 / 8,138 | 8,107 / 8,137 | 1,124,408 | 68.6 |
| Broken | 8,110 / 8,130 | 8,108 / 8,129 | 8,112 / 8,127 | 1,124,408 | 48.4 |
| Direct | — | 8,161 / 8,177 | — | 1,866,268 | 53.8 |

Fixed retains 802,332 frozen parameters beyond those trained.
Direct adds 741,860 trainable parameters over Tree. Its
advantage could reflect additional capacity, the absence
of a hard child bottleneck, or optimization. A useful next
test would vary the intermediate width and precision alone
at fixed delivered bytes, against recency and mismatched
training for each design.

## What the parent could use

[JointBit](../00463-subword-envelope/README.md) represents 48
consecutive IDs by 28 signs. A child uses three 16-ID blocks.
Each contributes a normalized [F440](../00440-subword-courier/README.md)
representation of 15 IDs and a final embedding from A. A shared
compressor makes the 28 signs. Freeze A, B and F440 throughout.

The parent receives the two consecutive sign arrays, concatenates
them in order and applies an MLP with a 512-unit hidden layer,
GELU and layer normalization. Add 0.25 times the latest signs,
apply tanh and take 28 hard signs. Initialize the final linear
layer to zero to copy the newer child exactly. The derivative
passes through tanh during training. The parent cannot access
the source IDs or child logits. The receiver maps the hard root
to two positions. The latest 14 IDs follow literally.

* **Tree** updates the child compressor, parent and receiver.
* **Latest** duplicates the newer child at each merge.
* **Broken** uses the older signs from half a batch away in
  training and correct inputs at test.
* **Fixed** freezes each child at F463.
* **Direct** expands the F463 input to the 12 normalized
  vectors from all 96 source IDs. Its added weights on the
  older six start at zero. It produces one hard message
  without an intermediate pair of sign arrays.

Each fit uses identical 8,192 batches of 256 examples and
the same objective. Minimize next-eight cross-entropy with
AdamW, clipping gradient norm to one, 256 updates of warmup
to 0.0005 and cosine decay to 0.00005. Keep a single seed
and terminal weights. Train on two children only. To test
four, merge the earliest pair, then the latest pair, then
merge those results using the very same weights.

## Byte accounting

Every parent operation on two children reads a real seven-byte
record at evaluation. Two leaves need seven intermediate bytes.
Four need 14 bytes for leaves and seven for the two parents.
The delivered packet always uses 28 bytes. These are 28 signs
and 14 literal IDs at 14 bits each. Read the serialized packet
into 16 receiver positions. Count fixed-stride bytes without
per-record tags or offsets. Storing all edges plus the final
packet therefore takes 35 or 49 bytes per passage. Direct
and the original recent leaf can deliver the 28-byte packet
without storing intermediate messages.

A 28-byte Huffman suffix uses the same F463 training counts,
six bits for length and zero padding. Its shortest code uses
four bits. No 62-ID truncation is active. It can spend more
reader positions at the same bytes. Charge the shared language
models and the F440 writer separately. Any deployment needs
the shared tokenizer, plus 6,764,544 FP32 parameters for B.
A adds another 6,764,544, and F440 adds 2,626,048 with a
four-byte calibration value. These counts exclude optimizer
state and working memory.

## Cases and training exposures

The F348 panel uses the final 214 IDs of its original 224-ID
windows. Keep the existing 512 pilots and 8,192 report rows.
Two cases had an exact 48-ID leaf in the training stream and
six had a matching final 24 IDs. All eight were report cases.
Keep them in the registered panel and report a second panel
with these exact overlaps removed during selection.

The fresh panel uses open shard 44. Exclude canonical
document matches to the F257 source shards and shards 42
and 43. Of 100,000 stories, 83,958 were short, 51 windows
crossed blank lines and five documents were duplicates.
Randomly choose a single interior 214-ID window per eligible
story and shuffle. Of 9,216 reserve rows, five had a training
match on an entire leaf and eight on the last 24 IDs. Take
the first 8,192 survivors. The two panels remain open
development evidence. The closed exam stayed sealed.

From the F257 training region starting at ID 212,000,000,
take 118-ID windows on offsets divisible by four. Exclude
blank-line crossings and the 476 held types. This left
5,696,815 offsets. Exclude offsets with an eight-ID prefix
of either leaf found at the start of any pilot or evaluation
leaf. Draw 2,097,152 of the remaining 5,155,090 offsets without
replacement. Different examples can overlap.

## Setup and verification

Two setup attempts stopped before fitting. The first exposed
a method name collision in the new encoder. The second caught
a numerical issue in the identity control. Flattening the
batch and leaf axes changed 28 of 57,344 pilot signs versus
processing each leaf in its original batch of 256. Eight of
those changes affected the newest child. The corrected code
keeps the original matrix dimensions for every child. The
identity test at both depths and disposable updates for all
five interventions passed after requalification. Failed logs
are under `blocked/`. The original F463 packet bytes and
forecasts replayed exactly.

Before training, adding the older 48 raw IDs saved 0.1422
and 0.1453 bits over the last 62. Adding the next 96 saved
0.1066 and 0.1268 over the last 110. On Old targets the
corresponding raw gains were 2.6439 / 2.7109 and
1.7706 / 2.0687. Swapping only those older spans cost
3.3141 / 3.3488 and 2.1466 / 2.5194 respectively. Every
required lower bound was positive.

The raw gates required at least .02 and .005 overall at the
two depths, at least .20 on Old both against shorter context
and displacement, positive lower bounds and at least 200 Old
targets at each depth per panel. At 2,048 and 8,192 training
updates all five fits exceeded the .02 pilot floor over
displacing the entire root, by at least .389 in total savings.

Reproduce from source commit `c37d39e3` with the open TinyStories
shards, F146 cache, F466 dependencies and a fresh `OUT` using
the 4090. Run `make test preflight` here, inspect admission
evidence, then `make run verify` for an authorized replication.
Five local tests and both shared suites passed. A fresh process
reproduced packets, weights' fingerprints and predictions.
An independent CPU audit checked exposure, serialization, costs,
intervals and gates. These comparisons use one training seed,
two open panels and a frozen reader. They test short-term
prediction. They cannot establish vocabulary emergence,
general-purpose memory or efficient online search.
