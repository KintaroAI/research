# F552 · Regularly spaced positions retained the value of earlier text

**Retention, safety and comparison budget passed.**
[Plan](../tasks/00540-recsa-grid.md) · [Checks](../tasks/00540-recsa-grid.json)
· [Placement and retrieval](../dev/recsa_gridindex.py) · [Pilot](../dev/recsa_gridpilot.py)
· [Reader](../dev/recsa_gridread.py) · [Scores](../dev/recsa_gridscore.py)
· [Runner](../dev/recsa_grid.py) · [Tests](../dev/test_recsa_grid.py)
· [CPU audit](../dev/audit552.py) · Source `3b5572a2` · Tag `exp/00552`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00552/001_grid/verified.json)

**The locator could use a fixed set of 1,024 earlier positions
without a candidate dictionary at inference.** Protected Fixed
saved .01660 bits per subword after an interruption. Removing
the relevant passage still left .00570 savings. The difference,
.01090, retained 100.3% of the benefit associated with having
the earlier text. Intact stories cost .00055 bits extra per
subword. This is within the allowance and a measurable loss.

| Savings vs Age4, bits per subword | Interrupted | Earlier text removed | Intact |
|---|---:|---:|---:|
| Word from F543 | .01818 | −.00219 | −.00824 |
| Grid | .01962 | −.00006 | −.00775 |
| Visible | .02272 | .00212 | −.00759 |
| Fixed | .02163 | .00201 | −.00728 |
| Protected Word | .01548 | .00461 | −.00065 |
| Protected Grid | .01567 | .00485 | −.00067 |
| Protected Visible | .01714 | .00564 | −.00072 |
| **Protected Fixed** | **.01660** | **.00570** | **−.00055** |
| Protected Fixed, 95% interval | [.01582, .01741] | [.00532, .00610] | [−.00075, −.00034] |

All columns use the same 262,144 next subwords. Each layout has
its own baseline. Positive savings indicate lower log loss.
All intervals use 5,000 draws of whole story triplets, seed 5521.
Reusing the [F543](../00543-recsa-continuous/README.md) panel
controls for histories. It gives no independent confirmation on
new stories or evidence about other training seeds.

## What changes when the dictionary goes away?

First replace candidate occurrences with regularly spaced centers,
matching the number per bank. Then remove word and name masks
from both inputs. Finally remove the dependence on the number
of occurrences by fixing the bank size. All three variations
passed the registered comparisons. Fixed was the primary test.

| Protected method | Interrupted saving vs preceding method [95%] | Interrupted minus Removed [95%] | Retained vs Word, gain / difference |
|---|---:|---:|---:|
| Word | — | .01087 | 100% / 100% |
| Grid | .00019 [−.00078, .00118] | .01082 [.00996, .01168] | 101.3% / 99.5% |
| Visible | .00147 [.00070, .00227] | .01150 [.01065, .01238] | 110.7% / 105.8% |
| Fixed | −.00054 [−.00140, .00034] | .01090 [.01014, .01170] | 107.3% / 100.3% |

Both Fixed point estimates exceeded the 80% retention thresholds.
The paired margins above 70% of Word were .00577 [.00497, .00657]
for the Interrupted saving and .00329 [.00246, .00413] for its
difference from Removed. Extra cost on either control stayed
below .001 bits per ID including the upper bound. The increase in
savings relative to Word was almost as large after removing the
source. These data support retention. They give little reason
to claim Fixed made better use of the distant passage.

## Different passages gave similar gains

Mark a selected group when any part of its eight positions falls
in the original prefix. For comparison, average the fraction
of all centers with such a group in each bank. Separately count
the 3,702 earlier word repetitions defined by F543. A repeat
is reachable if at least one center's group contains an eligible
earlier occurrence. A hit requires choosing such a group.

| Interrupted | Overlap, selected / uniform center | Reachable repeats | Hits | Saved per repeat / other ID, protected |
|---|---:|---:|---:|---:|
| Word | 53.12% / .79% | 3,702 | 1,096 | .16777 / .01330 |
| Grid | 57.77% / .89% | 2,266 | 336 | .05809 / .01507 |
| Visible | 67.09% / .89% | 2,266 | 429 | .06580 / .01644 |
| Fixed | 67.25% / .88% | 2,358 | 488 | .06993 / .01584 |

Fixed selected the same group as Word on just 21,072 of
262,144 queries (8.04%). It reached the original passage more
often but located fewer than half as many of the measured
repeated words. It gained on the other 98.59% of positions.
Those include repetitions outside the dictionary. This comparison
cannot establish which earlier words caused the improvement.

## Individual losses and first choices

| Protected method | Interrupted | Removed | Intact |
|---|---:|---:|---:|
| Word, first choices fixed / lost | 795 / 673 | 678 / 626 | 643 / 688 |
| Grid | 785 / 673 | 696 / 626 | 671 / 692 |
| Visible | 791 / 670 | 721 / 631 | 621 / 678 |
| Fixed | 838 / 663 | 731 / 616 | 676 / 727 |
| Fixed, worse IDs of 262,144 | 145,083 | 147,982 | 153,389 |
| Fixed, worse stories of 2,048 | 211 | 513 | 1,166 |

First choices are the highest probability among 10,000 IDs.
Unprotected Fixed gained 641 correct first choices on Interrupted
but lost more than .05 bits on 43,943 IDs with a worst loss
of 13.31 bits. Protection limited every single loss to .05 bits
in every condition. It reduced the net gain in correct first
choices on Interrupted to 175. The mean gain came from improvements
large enough to outweigh many small losses.

## Work per 2,048 banks

| Method | Centers | Distinct groups | Node vectors built | Comparisons, Interrupted | Comparisons, each control |
|---|---:|---:|---:|---:|---:|
| Word | 2,042,475 | 1,657,166 | 4,708,971 | 33,490,233 | 33,509,550 |
| Grid | 2,042,475 | 2,042,475 | 4,708,971 | 33,491,567 | 33,506,340 |
| Visible | 2,042,475 | 2,042,475 | 4,708,971 | 33,490,431 | 33,509,055 |
| Fixed | 2,097,152 | 2,097,152 | 4,190,208 | 33,030,144 | 33,030,144 |

The first three columns describe Interrupted. Each control used
2,045,005 centers and 4,733,005 node vectors for Word, Grid and
Visible. Fixed used the same counts across layouts. Its 126
locator dot products per question took at most 98.63% of Word's
comparisons in any layout, below the 105% cap. The other two
variations stayed within .01% of Word.

The controls share identical locator inputs, including their
old banks, so they select identical groups. Charge them separately.
A rule using only those lookup scores could not tell these two
placements apart. Reader state still differs. The count excludes
embedding, construction, reader passes and full output projection.
No speedup, incremental index or free-running generation was tested.

## How the positions change

Reuse the open [F543](../00543-recsa-continuous/README.md) histories.
Every condition scores all 128 final subwords in each of 2,048
documents, including punctuation and stories without any repeat.
Questions see their true preceding IDs. The original prefix moves
away by 3,072 to 15,360 IDs in Interrupted, disappears in Removed
and stays beside the ending in Intact. Both controls have unrelated
text in the older bank. The F534 locator and the F435 reader
remain frozen.

At the beginning of each query block index the first 15,744
completed IDs. A key consists of 24 IDs on each side of its
center, omitting that center. A question contains its last 32
visible IDs. The search never receives the true earlier source
or an indication of whether the next word will repeat.

| Method | Choose the key centers | Mask candidate words and names |
|---|---|---|
| Word | Eligible occurrences of 192 words, as in F543 | Yes |
| Grid | Regular spacing, same number as Word per bank | Yes |
| Visible | Same as Grid | No |
| Fixed | Regular spacing, 1,024 centers in every bank | No |

For m regular positions split the 15,696 possible centers into
m equal bins and take the floor of each midpoint. Fixed needs
no candidate list, word detector or vocabulary-dependent count
at inference. Its spacings are 15 and 16 subwords. All methods
still use the same tokenizer and learned weights. The locator
learned with candidate lists and masks. Even without masking,
each key still omits its own midpoint.

Rank keys by the F444 content tree with beam width eight. At
the current question only, each read opens the winning group
of eight at virtual ages 128–121, retaining its original values
and combined prior weight. Earlier reader activations are shared
without carrying interventions forward. Floor reserves at least
2^(−.05) times Age4's original probability on each of the 10,000
IDs. All methods use the same [projection](../00541-recsa-floor/README.md).

## Qualification and replay

Before comparing on the reporting panel, verify all source texts,
the input models, original forecast archives and the same 3,702
repeat events on 1,371 documents. Every relevant prefix had
available regular anchors. Restoring the supplied address on 64
separate pilot questions saved .571 bits over Age4 and .559
over the address displaced by 64. This tests whether a useful
read was possible, separately from the coverage of each bank.

Test the visible slices literally, replay the F444 walk and
change unseen suffixes at four points in each layout. All earlier
outputs stayed identical. Compare the three new interventions and
baseline at every offset of a pilot triplet with separate reader
calls. All 1,536 original BF16 logit vectors matched exactly.
Original Age4 target scores, strongest scores and first choices
remained identical on the reporting set. Projected target costs
matched the full-vocabulary calculations to 2 × 10⁻¹¹ bits.

Reuse F543 by reference. Retain positions, comparison counts,
winner scores, actual target and maximum logits in original
BF16 precision, log normalizers, scales and first choices.
Hashes cover all key and query embeddings and live reader outputs.
Full samples support independent checks. Verify the compact
record by exact replay in a fresh process. The CPU audit checks
all bank positions, sample traversals, source coverage, outcomes
and paired decisions. Reproduce with the [Makefile](Makefile),
the F146 cache and F543 archives and prerequisites, with a fresh
OUT. Use `make test preflight`, inspect and admit, then
`make run verify`. No training or closed exam.

Fresh replay matched all arrays and digests. Independent CPU
verification and both development suites passed.
