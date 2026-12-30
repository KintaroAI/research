# F288 · Can an edit to a stored packet change just one word?

Freeze every weight. A reusable direction should work on new sentences without access to the evaluation target. A stronger test requires the same direction to work on a second pair of concepts. Distinguish literal word edits, moving the position of an edit, and analogies. This is an open synthetic probe. Keep the closed exam sealed.

## What the reader receives

Start with [F263 Mean](../00263-subword-recursion/README.md) at the **eight-ID leaf**, the primary reader. Also test F263 Vector, [F259 Mean and Vector](../00259-subword-slots/README.md) and [F264 G4](../00264-subword-rate/README.md). Each continuous packet has two FP16 vectors of 256 components, 1,024 bytes. G4 has eight actual 12-bit symbols in 12 bytes. No packet may carry the text, requested edit, target IDs, a decoder prompt change or a scale factor. The reference direction is computed outside the frozen model. Count it as extra shared state.

Use the following five groups, each with two pairs. All four words within a group serve as starting nouns. The requested final noun is the other member of the same pair. Both orientations get equal weight. The first analogy is between species. The other four pairings use gendered words within specified categories. They can share a cue and do not represent four independent kinds of relation.

| Group | Pair one | Pair two |
|---|---|---|
| Pets | dog ↔ cat | puppy ↔ kitten |
| People | boy ↔ girl | man ↔ woman |
| Royalty | king ↔ queen | prince ↔ princess |
| Family | father ↔ mother | son ↔ daughter |
| Relatives | brother ↔ sister | dad ↔ mom |

Use the exact leading space and final period. Examples for positions four and five are “ Tim saw a dog by the river.” and “ Tim saw a little dog near home.” Evaluation uses “ Kate found a dog in the woods.” and “ Kate found a small dog in school.” For Family and Relatives replace “a” by “his” or “her” in both splits, and “little” and “small” by “own” and “dear” respectively. This keeps the wording natural for terms such as “her dear mother”. Differences across these groups may reflect wording.

Cross eight names and eight endings at each position and split. Keep every combination. Strings are new relative to the edit references. Familiar tokens and even complete strings could appear in original model training. Count exact eight-ID hits in the F257 training stream separately for both splits.

| Position | Reference endings | Evaluation endings |
|---|---|---|
| 4 | by the river, in the garden, at the park, near the tree, near the house, at the zoo, in the street, on the road | in the woods, at the beach, near the store, on the hill, in the forest, in the yard, on the farm, by the lake |
| 5 | near home, at school, one day, last night, this morning, near town, in town, at noon | in school, outside today, yesterday morning, at home, that day, inside today, last week, near school |

Use Tim, Tom, Ben, Sam, Lily, Sue, Lucy, Mia for reference and Max, Bob, Joe, Alex, Kate, Jane, Emma, Kim for evaluation. For family terms the first four in each list take “his” and the last four “her”. Balance every relationship under both forms. Each split has 2,560 distinct eight-ID strings. Positions four and five cross the boundary between [the two sets of four words](../00259-subword-slots/README.md). Use all 64 references per direction, even when decoding a reference would make an error.

## Operations

Compute delta as the FP64 mean over the 64 paired **target minus source** vectors from stored reference packets at one position. Preserve both slots in their native order. For each evaluation source, add one delta. For continuous packets independently normalize the resulting two vectors to unit length and round each to FP16. Use unchanged bytes for no edit. Measure norm and alignment with the actual evaluation shift for diagnosis after editing.

For G4 use FP64 normalized 64-wide chunks of the terminal F264 dictionary and divide by two when assembling each slot, as in F264. Reconstitute the two vectors from the eight stored codes only. After addition select the nearest normalized dictionary direction by FP64 cosine for each group separately. Ties go to the lowest row. Require unchanged codes when projecting an unedited packet, including all dictionary rows as a control. Verify alignment to the actual FP32 values received by the reader. Serialize the eight choices before calling the original reader. The high-precision edit arithmetic is external. The decoder still sees only a 12-byte packet. Report code turnover. Near-duplicate rows can make nearest choices fragile.

Test these fixed interventions. No fitting or selection of edit strength.

* **Direct** uses the same noun pair and position.
* **Inverse** subtracts that same direction. **Unrelated** uses the mean shift between the corresponding pair index of the next two groups in table order, wrapping around, from their respective first members. Reverse it for a reverse request. Match its whole-vector norm to Direct. These two controls never consult an evaluation target.
* **Position** applies the same edit estimated at the other noun position. **Swap** exchanges the two slots of that direction before adding it. Measure collateral damage at the other position too.
* **Analogy** applies the other pair's reference delta from the same group, position and orientation. For puppy → kitten it uses dog → cat. **Anti** subtracts that other-pair direction. Count cases that copy the other pair's destination instead.
* **Plain** is the unedited evaluation packet. **Target** is the actual encoding of the desired evaluation sentence, an upper reference supplied only as a control. Keep evaluation targets out of any direction estimation.
* For F263 Mean save a **trace** for Direct at multipliers 0, 1/8, …, 1. Reuse Plain at zero and Direct at one. Keep every decoded sentence. Intermediate steps are descriptive. No checkpoint or strength is chosen from this curve.

## Decision

A reader qualifies for interpretation only with at least 90% full recovery and 95% noun recovery before editing in **each** split × noun position. Count all rows and show the per-group reference and evaluation rates. This guards against attributing ordinary read errors to the edit. [F259](../00259-subword-slots/README.md) reached about 98% full recovery on ordinary spans, whereas [G4](../00264-subword-rate/README.md) managed 67.59% and struggled on short transfer clauses. Keep the same controls for all arms and mark failures of that gate as descriptive only. If the primary reader misses this floor, report the comparison as inconclusive.

Primary success requires a qualified F263 Mean reader, **75% complete eight-ID target recovery** on Direct, and at least a 25 percentage point gain over Plain, Inverse and Unrelated individually. For the stronger analogy claim also require at least 25% exact recovery by Analogy and a 15 point gain over Anti. Both tests must have positive lower sensitivity bounds for each required gain. A result limited to one position, group or orientation cannot establish general transfer. These are practical, fixed first screens. Separate partial success for each position and individual relation from the primary conclusion.

Show exact sentence, requested word, unchanged seven other positions, per-position agreement, unchanged source noun, any noun change and the direction's destination word, even on failed examples. Check whether reference names or the reference verb were copied into the output. Tabulate by group, orientation and noun position. Resample the **five whole groups**, eight evaluation names and eight ending indices independently with replacement, keeping each crossed combination, both positions and all orientations together. Report 2.5 and 97.5 percentiles of 5,000 paired draws with seed 2881 as a sensitivity check on this fixed panel. Five handpicked groups are too few to infer open-ended semantic transfer.

## Checks

Bind tokenizer, upstream verified files, raw packet archives and checkpoints. Use an RTX 3090 with the original BF16 Flash evaluation in 256-row batches. Compare the first 256 report leaves per reader against its stored packet, original prediction and true IDs. Require at least 99% token agreement with stored choices and 95% correct IDs for continuous readers. For G4 require 98% agreement and 85% correct IDs, given its earlier 93.88%. Record all packet and prediction differences across cards. Require exact repeatability on the current card. Verify source erasure, row swaps, untouched control, dictionary self-projection, directional reversal, changed-word and damaged-neighbor controls.

Require deterministic regeneration, identical serialized intervention packets and predictions in a fresh process, independent CPU verification of panel, delta construction, packet choices, scores and decision. Stop on any failed integrity check, discrepancy, nonfinite value or command over 40 minutes. This study addresses edits at one height, without reopening the full tree.
