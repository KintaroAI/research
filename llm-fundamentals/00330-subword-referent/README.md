# F330 · Does a symbol follow new words, and does retrieval need it?

**Complete · Missed the breadth requirement**
· [Plan](../tasks/00318-subword-referent.md)
· [Study](../dev/subword_referent.py) · [Probes](../dev/referent_probe.py)
· [Tests](../dev/test_subword_referent.py) · [Audit](../dev/audit330.py)
· Code `e773f7df` · `exp/00330`
· [Results](/home/user/data/research/llm-fundamentals/exp_00330/001_referent/verified.json)
· [Excerpts](/home/user/data/research/llm-fundamentals/exp_00330/001_referent/review.txt)

**Symbol 304 followed trumpet and flute into new contexts. Removing it
reduced retrieval for instruments from 26.21% to 17.74%.** But this
behavior varied widely. Only **three of eight** groups met the planned
transfer rule, below the required four. Some IDs activated more often
on unrelated words than on any member of their assigned group.

## One symbol per group

[F326](../00326-subword-lexicon/README.md) learned to predict neighboring
text without these labels. Each excerpt gets 16 integers out of 512.
Freeze the model. Use [F313](../00313-subword-filtered/README.md)'s
768 excerpts to pick one integer per group by the largest excess in its
frequency there over its frequency elsewhere. This step uses labels.
Repeat separately for F326's Initial and Rotated controls.

In **768 new excerpts**, classify each by the presence of those eight IDs.
Give equal credit to tied groups. Chance is 12.50%. Each excerpt has one
of 32 new marker words in the same eight groups, four per group. None
served as a probe marker in the earlier panel. F326 could already know
these words from ordinary TinyStories training. All weights stayed fixed.

| Encoder | Natural | Replace with “thing” | Insert new words | Insert familiar words |
|---|---:|---:|---:|---:|
| Initial | 15.45% | 14.64% | 12.58% | 16.34% |
| Rotated | 12.67% | 11.51% | 12.26% | 16.46% |
| Adjacent | 26.15% | 17.43% | 20.57% | 42.41% |

Adjacent reached 26.15% [24.21, 28.11] on natural excerpts, 29.00%
and 23.30% by direction. The paired margins in points were +8.72
[6.65, 10.82] over replacing each noun with “thing”, +10.70 [8.53,
12.89] over Initial and +13.48 [11.52, 15.49] over Rotated. In 424
of 768 excerpts none of the eight IDs appeared, yielding a full tie.

## Change only the word

Put each of the 32 new and 32 familiar markers into each of the same
768 contexts. This breaks the link between the marker and its original
story. Edits can be ungrammatical. Classifying these insertions gave
20.57% [20.33, 20.83] for new words and 42.41% [41.80, 42.98] for
familiar words. The probe had learned which IDs to read on the familiar
words. This gives them an advantage even in the new contexts.

Each row below counts how often a selected Adjacent ID fired among
768 contexts for each inserted word. Compare its activation on the new
words in its group with both “thing” and the mean for the other 28 new
words. A group needs three of four words above **both** reference rates,
plus higher natural activation inside its group than outside.

| Group · ID | Words inserted in order | Activation rates (%) | “thing” | Other 28 | Words above both |
|---|---|---|---:|---:|---:|
| Vehicles · 248 | bus, ship, bike, airplane | 1.17, 2.08, 1.30, 0.52 | 1.95% | 3.60% | 0 |
| Clothing · 321 | jacket, sweater, scarf, shoe | 67.06, 2.08, 1.30, 3.12 | 2.21% | 2.14% | 2 |
| Instruments · 304 | trumpet, flute, bell, whistle | 96.35, 82.68, 17.32, 2.34 | 4.82% | 4.64% | **3** |
| Furniture · 330 | sofa, desk, bench, shelf | 38.93, 1.69, 0.65, 24.48 | 1.95% | 1.99% | 2 |
| Food · 103 | cookie, muffin, pie, pastry | 7.81, 0.52, 7.42, 23.83 | 2.73% | 6.81% | **3** |
| Weather · 101 | thunder, lightning, breeze, cloud | 36.72, 9.24, 9.11, 25.91 | 3.52% | 6.19% | **4** |
| Family · 87 | father, mother, aunt, uncle | 4.30, 9.77, 0.00, 1.56 | 2.86% | 6.65% | 1 |
| Tableware · 268 | plate, cup, mug, napkin | 4.69, 1.95, 2.47, 1.82 | 2.99% | 8.06% | 0 |

In the unedited stories 304 fired with trumpet 24/24, flute 23/24,
bell 8/24 and whistle 1/24. Bell and whistle can signal an alarm.
Even 304 also fired on 29.56% of “uncle” insertions. Among the other
IDs, 103 fired on 84.51% of “napkin” insertions, 101 on 39.45% of
“scarf”, and 268 on 87.89% of “pie”. These examples were picked after
inspection. Associated words can share evidence without belonging to
the same human category. One group each passed for Initial and Rotated.

## Does retrieval actually use those IDs?

For each natural excerpt search the eight opposite-side candidates,
including a **different** word from the same group. Score by the
size of the 16-ID intersection. Remove the eight selected IDs from
both sides, globally, with no replacements. Compare with deletion of
eight other IDs, chosen without labels by nearest marginal frequency
in these addresses. This selection of controls uses the test sample.

| Encoder | Intact | “thing” | Delete selected | Delete controls |
|---|---:|---:|---:|---:|
| Initial | 14.34% | 12.92% | 14.85% | 14.65% |
| Rotated | 13.86% | 13.98% | 14.26% | 13.91% |
| Adjacent | 27.41% | 13.21% | 25.72% | 27.63% |

Adjacent scored 27.41% [23.62, 31.38]. Deleting all eight selected
IDs cost 1.69 points [0.83, 2.58] relative to intact retrieval and
1.92 [0.78, 3.05] relative to matched deletion. The remaining IDs
still retrieved well above chance. Frequency mismatch averaged
0.03 points, within the planned two-point limit.

The next table erases **one ID at a time**, measured on that group's
96 queries. The natural rates count activations of the selected ID in
its 96 excerpts and the other 672. Classification uses the eight IDs.
Retrieval uses the entire address before the indicated deletion.

| Group | In / 96 | Out / 672 | Classify | Retrieve | Erase one | Erase its control |
|---|---:|---:|---:|---:|---:|---:|
| Vehicles | 4 | 19 | 15.49% | 11.74% | 11.74% | 11.74% |
| Clothing | 24 | 11 | 29.17% | 31.01% | 31.06% | 31.01% |
| Instruments | 56 | 23 | 62.76% | 26.21% | 17.74% | 26.21% |
| Furniture | 25 | 11 | 27.56% | 17.64% | 16.08% | 17.73% |
| Food | 15 | 43 | 12.76% | 40.13% | 40.13% | 40.13% |
| Weather | 30 | 31 | 37.50% | 52.00% | 52.00% | 52.00% |
| Family | 8 | 45 | 14.58% | 19.57% | 19.57% | 19.57% |
| Tableware | 2 | 52 | 9.38% | 20.95% | 20.95% | 20.95% |

In gallery 6, side A's trumpet and side B's flute shared 36, 59 and
304. Their three matches beat the nearest distractor's two. Erasing
304 turned this win into a tie. The strongest individual example
helps explain the aggregate effect. Per-group results are descriptive.

<details>
<summary>Deletion pairs and marginal counts</summary>

Each cell gives the selected ID (count) and control ID (count) among
768 natural addresses. Each arm used its own support panel outputs.

| Group | Adjacent | Initial | Rotated |
|---|---|---|---|
| Vehicles | 248 (23) → 119 (23) | 389 (36) → 48 (36) | 100 (21) → 2 (21) |
| Clothing | 321 (35) → 242 (35) | 510 (43) → 153 (43) | 305 (27) → 7 (27) |
| Instruments | 304 (79) → 217 (81) | 238 (56) → 169 (56) | 174 (31) → 22 (31) |
| Furniture | 330 (36) → 28 (36) | 478 (29) → 1 (29) | 500 (48) → 17 (48) |
| Food | 103 (58) → 6 (58) | 140 (27) → 52 (27) | 354 (25) → 28 (25) |
| Weather | 101 (61) → 184 (61) | 369 (20) → 14 (20) | 150 (25) → 12 (25) |
| Family | 87 (53) → 125 (53) | 434 (29) → 0 (29) | 365 (66) → 188 (71) |
| Tableware | 268 (54) → 219 (54) | 30 (46) → 74 (46) | 429 (36) → 14 (36) |

</details>

## Limits, checks and reproduction

[F331](../00331-subword-neighborhood/README.md) found strong full-set
retrieval on different groups. Here we see why reading individual IDs as
labels can fail even when the whole set works. A useful next test is to
ask whether two to four IDs jointly carry a more selective signal on words
held out from the choice of those IDs.

All intervals use 5,000 paired bootstrap draws over whole galleries
within orientation. All edits of one context stay together. Intervals
condition on the same 32 new words, one training seed and fixed deletion
matches. The intervention tests how the present scoring rule uses these
IDs. It does not test retraining or recovery after damage.

From open shards 46–48, exclude canonical documents in 00–45 and 49.
The first panel had 19 exact training matches. Removing every occurrence
of these sequences from the candidate pool removed 32 windows. The next
selection had no matches among 414,241,126 starts in F257 and F281.
All 768 documents and neutral windows differ. The scan covers original
excerpts. Inserted variants may occur in training. The closed exam
stayed sealed.

All 2,304 original F326 addresses reproduced. All 49,920 edits passed
round trips. The oracle scored 100% with intact and control-deleted
addresses, 12.50% after neutralization or evidence deletion. Six tests
passed. Fresh replay matched scores byte for byte. A separate CPU audit
checked the sources and training exclusions, reconstructed activations,
unpacked packets and recounted classifications, matches, interventions
and intervals. At score gaps below 0.00004 the audit checked stored
FP32 scores against FP64 recomputation before using the exact original
ordering. This affected 53/50,688 Adjacent addresses, 74 Initial and
32,507 Rotated. Only Rotated had any exact boundary ties, four in total.

Use this directory, [archived inputs](Makefile), PyTorch 2.10.0,
NumPy 2.4.2 and the F257 tokenizer library.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00318-subword-referent.json) and
admit the study before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
