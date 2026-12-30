# F334 · Can a few shared IDs give a more selective signal?

**Complete · Passed transfer and deletion, no added gain from the consistency rule**
· [Plan](../tasks/00322-subword-signatures.md) · [Study](../dev/subword_signatures.py)
· [Probes](../dev/signature_probe.py) · [Tests](../dev/test_subword_signatures.py)
· [Audit](../dev/audit334.py) · Code `d7b6954a` · `exp/00334`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00334/001_signatures/verified.json)

**Four IDs per group classified new words in natural stories at 38.16%,
up from 26.15% with one ID.** Almost all of the increase came from
using more IDs. Removing each group's four IDs hurt retrieval in that
group 2.88 percentage points more than elsewhere. Weather and instruments
accounted for most of the damage. Responses to unrelated words remain
common, even with the best full-vector readout.

## Read several IDs from the same address

Freeze [F326](../00326-subword-lexicon/README.md)'s encoder and keep its
16 active IDs per excerpt, stored in 18 bytes. Use the human group labels
on [F313](../00313-subword-filtered/README.md)'s 768 excerpts only to
choose detectors. For every ID estimate how often it appears with each
of four familiar words per group, 24 excerpts per word.

* **P** ranks by the mean of the four rates minus the ID's rate outside
  the group. P1 is [F330](../00330-subword-referent/README.md)'s
  single-ID detector.
* **C** gives half the positive weight to the minimum rate and half
  to the mean, then subtracts the same outside rate. It favors IDs that
  respond to several different members. C4 keeps the top four.

Classify by the largest count of matching IDs among eight detectors.
Give tied choices equal credit. Chance is 12.50%. We reuse the **already
examined** F330 panel of 768 other stories. The 32 new marker words were
held out from choosing the detectors. The encoder may have seen the words
during training. This is a labeled probe on an unlabeled representation.

## Vary the number of IDs

“Natural” uses the original F330 text. Replace the marker with “thing”
to test context alone. “New” and “Familiar” insert each of 32 markers
from the indicated panel into all 768 contexts. Some edits violate
grammar. The last accuracy column compares **pairs** in the identical
context. Does the intended detector score a new member above an
unrelated word? Compare all four members with all 28 unrelated words
and give ties half credit. Chance is 50%.

| Adjacent readout | Natural | “thing” | New | Familiar | Pairs | Groups passing / 8 |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 26.15% | 17.43% | 20.57% | 42.41% | 55.15% | 3 |
| P2 | 33.41% | 19.38% | 25.97% | 50.79% | 60.13% | 3 |
| P4 | 38.07% | 20.87% | 30.18% | 59.48% | 64.11% | 4 |
| P8 | 43.64% | 22.23% | 33.79% | 67.66% | 68.83% | 7 |
| C1 | 26.31% | 17.83% | 20.43% | 42.07% | 55.00% | 2 |
| C2 | 33.41% | 19.38% | 25.97% | 50.79% | 60.13% | 3 |
| **C4, primary** | **38.16%** | **21.67%** | **29.78%** | **58.21%** | **63.82%** | **7** |
| C8 | 43.55% | 22.21% | 33.30% | 66.60% | 68.28% | 6 |

C4 reached 38.16% [35.87, 40.29] on the natural panel. It led its own
neutral version by 16.49 points [13.67, 19.17]. Applying C4 to Initial
gave 13.69%, and to the encoder trained with shifted continuation pairs
13.32%. Adjacent led by 24.46 [22.04, 26.93] and 24.84 [21.65, 27.92]
points, respectively.

| Paired change in points | Natural | New insertions | Pairs |
|---|---:|---:|---:|
| C4 minus P1 | +12.01 [10.02, 13.98] | +9.20 [8.88, 9.53] | +8.66 [8.47, 8.86] |
| P4 minus P1 | +11.92 [9.95, 13.83] | +9.61 [9.32, 9.90] | +8.96 [8.73, 9.19] |
| C4 minus P4 | +0.09 [−1.36, 1.50] | −0.41 [−0.65, −0.16] | −0.29 [−0.45, −0.14] |

C4 and P4 shared 25 of 32 assignments. More groups crossed the breadth
threshold with C4. The extra weight on consistency provided no clear
natural advantage and slightly reduced the two controlled scores.
P8 had the best point estimates among the small detectors on all three
tasks. It was a diagnostic comparison.

## A useful ID can respond most strongly to something else

As in F330, a group passes when it activates more on its own natural
examples than on other groups, and three of four inserted members
beat both “thing” and the **average** unrelated word. Seven passed,
above the required four. Only **nine of 32 words** beat their detector's
**strongest** unrelated word. The table gives mean activation as the
fraction of the four selected IDs present across contexts.

| Group | C4 IDs | Natural classification | Pair accuracy | Members above both controls | Strongest unrelated | Members beating it |
|---|---|---:|---:|---:|---|---:|
| Vehicles | 248, 431, 120, 51 | 24.48% | 51.97% | 3 | sofa 19.11% | 0 |
| Clothing | 321, 510, 118, 319 | 46.61% | 68.54% | 3 | uncle 10.84% | 2 |
| Instruments | 304, 116, 80, 191 | 70.96% | 81.87% | 3 | desk 18.78% | 3 |
| Furniture | 330, 350, 367, 166 | 36.02% | 61.73% | 3 | aunt 21.48% | 1 |
| Food | 195, 103, 182, 198 | 14.28% | 52.43% | 3 | napkin 38.51% | 0 |
| Weather | 101, 369, 451, 413 | 73.13% | 81.23% | 4 | scarf 10.42% | 3 |
| Family | 87, 180, 458, 140 | 12.15% | 47.09% | 1 | desk 21.68% | 0 |
| Tableware | 268, 73, 20, 477 | 27.60% | 65.70% | 4 | pie 47.07% | 0 |

The tableware detector responded to “pie” more than to “plate” (12.04%),
“cup” (8.50%), “mug” (28.16%) or “napkin” (7.98%). Ordinary associations
between food and dishes could explain this. A concept label would
overstate what we can infer about these detectors.

## Delete only the IDs of one group

Return to blind retrieval with the 16-ID addresses and eight candidates.
The intact score is F330's 27.41%. Remove a single detector's selected
IDs from **every** query and candidate, without replacements. Measure
how much this costs its intended queries and the other seven groups'
queries. Repeat separately for each detector. Controls erase the same
number of IDs matched on occurrence counts, excluding all selected IDs.
The means below are losses in percentage points. A negative loss is
an improvement.

| Deletion | Intended group | Other groups | Intended minus others | Excess over matched |
|---|---:|---:|---:|---:|
| P1 | 1.25 | 0.06 | 1.19 | 1.15 |
| P4 | 3.60 | 0.17 | 3.43 | 3.21 |
| P8 | 5.33 | 0.14 | 5.19 | 5.20 |
| C4 | 3.09 | 0.21 | 2.88 | 2.67 |
| C4 matched controls | 0.19 | −0.03 | 0.22 | — |
| C8 | 4.92 | 0.14 | 4.78 | 4.58 |

For C4, the own-group loss was 3.09 points [2.00, 4.26], the difference
from other groups 2.88 [1.78, 4.07] and its excess over matched controls
2.67 [1.52, 3.83]. Mean absolute frequency mismatch was 0.01 points,
under the two-point limit. 31 of 32 assignments matched exactly.

The effect is uneven. Erasing the four instrument IDs cost 8.55 points
on instruments. In F330 erasing 304 alone already cost 8.46. The four
weather IDs together cost 10.85 points on weather, while 101 alone had
no effect. Erasing the four vehicles or family IDs yielded zero mean
loss on their respective queries. F330's joint deletion of **all**
single-ID detectors is a different intervention from these comparisons.

## Use the full representation as a reference

Average all 96 familiar support vectors per group. Compare each excerpt
to these eight means by cosine. Binary uses every one of the 512 possible
ID presences, with 16 active. Continuous uses the 512 scores just before
selection. The encoder and contexts are identical in both cases.

| Encoder and prototype | Natural | “thing” | New | Familiar | Pairs |
|---|---:|---:|---:|---:|---:|
| Adjacent binary | 50.26% | 28.12% | 37.76% | 78.02% | 78.43% |
| Adjacent continuous | 53.52% | 29.95% | 36.33% | 73.52% | 81.21% |
| Initial binary | 18.10% | 16.93% | 13.22% | 39.30% | 52.05% |
| Initial continuous | 18.75% | 19.92% | 12.99% | 58.16% | 51.56% |
| Rotated binary | 15.23% | 13.15% | 11.92% | 43.09% | 50.01% |
| Rotated continuous | 10.29% | 13.02% | 10.68% | 15.71% | 49.22% |

Continuous led binary by 3.26 points [0.39, 6.25] on natural examples
and 2.79 [2.56, 3.01] on pairs. Binary led by 1.43 [0.80, 2.03] on new
insertions. For each full readout, ten of 32 group members beat the
strongest unrelated word. The high neutral scores show how much
information the story can supply without the noun.

Binary and the small detectors can read the same 18-byte packet. An
FP32 continuous vector takes 2,048 bytes. The eight C4 detectors would
take 36 bytes total as packed nine-bit IDs, separate from the excerpt
packets. The eight full reference vectors take 32 KiB in FP64. These
sizes exclude shared encoder weights. The next useful comparison would
test how few weighted IDs can approach full binary prototypes on
different groups.

## Verification and limits

The 95% intervals use 5,000 paired bootstrap draws of whole galleries
stratified by orientation. Keep all edits and erasures of each gallery together.
Intervals condition on one encoder seed, fixed detectors, deletion
matches and these particular words. They do not cover selection among
the diagnostic comparisons. This reused open test motivates another
panel before generalizing. No training. The closed exam stayed sealed.

All 2,304 support packets and 152,064 F330 packets across three encoders
reproduced exactly. All prior one-ID measurements, oracle, neutral,
unrelated-response and erasure controls passed. Seven tests passed.
Scores replayed byte for byte. An independent CPU implementation
unpacked the messages and recomputed the rankings, effects and intervals.
It reconstructed full similarities in FP64 and checked the continuous
scores within 0.00002, preserving original FP32 encoder decisions.

Use this directory and the [archived inputs](Makefile) with the F326
CPU environment and F257 tokenizer.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00322-subword-signatures.json) and
admit before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
