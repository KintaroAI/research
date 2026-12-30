# F288 · Can an edit to a stored packet change just one word?

**Complete · Primary inconclusive** · [Plan](../tasks/00276-subword-edits.md)
· [Reader](../dev/subword_edits.py) · [Panel](../dev/edit_panel.py)
· [Measures](../dev/edit_scores.py) · [Tests](../dev/test_subword_edits.py)
· [Audit](../dev/audit288.py) · Source `51624676` · `exp/00288`
· [Results](/home/user/data/research/llm-fundamentals/exp_00288/001_edits/verified.json)

**Both F259 readers changed exactly one requested noun in all 2,560
sentences. Neither transferred even one analogy.** Moving the noun
a single position also erased almost all of the effect. The recursive
readers failed a prerequisite. They lost the name Kate before editing.

## What an edit looks like

Take the mean difference between 64 pairs of reference packets that
differ only in dog versus cat. Add that vector to the packet for a new
sentence and renormalize the two slots. Here is the first F263 Mean
example decoded at different fractions of that addition. All nine
steps for every example are saved.

| Fraction | Text restored from the new bytes |
|---:|---|
| 0 | Max found a dog in the woods. |
| ¼ | Max found a dog in the woods. |
| ½ | Max found a girl in the woods. |
| ¾ | Max found a cat in the woods. |
| 1 | Max found a cat in the woods. |

The halfway text illustrates how a small step in the representation
can change the meaning abruptly. On the same example, a direction
from puppy to kitten produced “Max found a house in the woods.”
These directions are external knowledge. Each FP64 512-number edit
costs 4,096 bytes if kept verbatim.

## Results

Direct uses the same pair at the same position. Moved estimates it
at the other position. Analogy substitutes the paired relation, for
example dog to cat applied to puppy. Intact measures all eight IDs
before the edit. Noun scores the requested word after Direct. All
other columns require all eight IDs in the desired sentence.

| Reader | Intact | Noun | Direct | Unrelated | Moved | Analogy |
|---|---:|---:|---:|---:|---:|---:|
| F259 Mean | 100% | 100% | 100% | 0 | 0.35% | 0 |
| F259 Vector | 100% | 100% | 100% | 0 | 0 | 0 |
| F263 Mean | 87.50% | 99.69% | 87.07% | 3.83% | 0 | 0 |
| F263 Vector | 87.50% | 99.57% | 86.52% | 10.47% | 0 | 0 |
| F264 G4 | 18.52% | 21.88% | 4.69% | 0.08% | 0.08% | 0 |

Only F259 Mean and Vector met the intact-reader thresholds at every
position on both splits. Both beat Plain, Inverse and Unrelated by
100 points on every group. Both preserved all seven other IDs even
during the failed analogies. For the primary F263 Mean the direct
gain over Unrelated was 83.24 points, with a crossed resampling
range of 57.19 to 100. Its intact score was below 90%. Both F263
models failed exactly the same 320 unedited rows, all and only the
sentences beginning with Kate. The first word was wrong every time.
We kept those rows. Interpretation of the primary arm stays open.

The continuous packets were 1,024 bytes per eight subwords. G4
requantized to the original 12 bytes. Just 7.42% of its fields changed
under Direct. In 47.27% of cases the whole packet was unchanged.
Low baseline readback already limits the conclusion there.

## Limits and verification

Each comparison spans five deliberately chosen groups of two pairs
with both orientations, two positions, eight names and eight endings.
The two positions cross a four-word slot boundary. Reference and
evaluation contexts differ in names, verbs and endings. Of 2,560
reference strings, 21 appeared in F257 training. None of the evaluation
strings appeared there. Individual words can be familiar. This is an
eight-ID leaf experiment. It does not establish editing a longer tree
or spontaneous discovery of the desired edit.

The 3090 replay of 256 F263 leaves differed from the archived 4090
at one of 2,048 output IDs for Mean and two for Vector. All 256
packets differed at the byte level for both. F259 and G4 replayed
exactly. Current-device regeneration, all eight tests, both shared
suites, the [checks](../tasks/00276-subword-edits.json) and the
independent CPU recount passed. The closed exam stayed sealed.

## Reproduce

Use the [Makefile](Makefile) with F257, F259, F263 and F264,
PyTorch 2.10.0+cu128, tokenizers 0.22.2 and NumPy 2.4.2.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check setup before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
