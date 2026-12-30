# F267 · Do cat summaries retrieve kittens across contexts?

**Start with a four-way animal search where the agent, syntax, action, animal word and token position all change.** Leave confirmation on untouched stories to an independent study. Score frozen F259 Vector first, with F259 Mean and F262 Spread as comparisons. No training, learned retrieval key or label-based tuning. The labels belong only to the evaluator. No model scores have been computed for this proposal.

## 1. Two independent axes in the same gallery

Cross all four animal groups with all four actions. The labels denote broad categories. A kitten is a young cat and a pony is a type of horse. Identity of a particular person or event is outside this test.

- A → B animals are cat → kitten, dog → puppy, rabbit → bunny, horse → pony.
- A → B actions are saw → spotted, hugged → cuddled, saved → rescued, scared → frightened.
- Pair these names by index. Keep the same new name across all candidates. Start every sentence with one ASCII space.

| A names | B names |
|---|---|
| Joe Jim Billy Mark Ted Peter Alex Frank | Leo Jake Danny Mike James Paul Andy Carl |
| Jill Molly Liz Kim Emily Ella Kate Grace | Daisy Sara Rose Zoe Alice Nina Ann Bella |

| Frame | Example | Noun / verb positions |
|---|---|---|
| A1 | Joe saw the cat in the garden. | 4 / 2 |
| A2 | In the park Joe saw the cat. | 7 / 5 |
| B1 | Leo spotted a kitten near home today. | 4 / 2 |
| B2 | Before lunch Leo spotted a kitten outside. | 6 / 4 |
| B3 | A kitten was spotted by Leo outside. | 2 / 4 |
| B4 | Yesterday a kitten was spotted by Leo. | 3 / 5 |

Every A frame faces every B frame, both ways. This makes 4,096 query–gallery combinations from 1,536 distinct sentences. A gallery holds the 16 animal × action variants of one frame.

1. **Animal across actions.** For each of the three wrong actions, compare the four animals. For A2 against B3, one gallery contains a kitten, puppy, bunny or pony rescued by Leo. Only the noun varies. Average the three searches.
2. **Action across animals.** Fix a wrong animal and vary the verb. Average over the three alternatives.
3. **Joint meaning.** Search all 16. Count both matches, animal only, action only and neither.

Break out same versus opposite four-token halves for the tested word, active versus passive, and both search directions. The primary synthetic contrast changes voice and moves the target across halves.

## 2. themes with entirely different words

Use paired names as subjects, the leading space and final period. Cross both clauses on each side, searching both ways among the four topics at fixed name and clause index. These are associated scenes, beyond the single-word substitutions.

| Theme | A clauses after subject | B clauses after subject |
|---|---|---|
| Food | ate the soup in the kitchen / cut the apple on the plate | packed snacks for a long picnic / ordered noodles at a busy restaurant |
| Sleep | hugged the pillow on the bed / fixed the blanket on the mattress | wore pajamas before a short nap / needed rest after a long day |
| Art | brushed the paint on the wall / made the picture on the paper | drew shapes with a blue pencil / used crayons for a colorful card |
| Gardening | watered the flowers in the yard / pulled the weeds from the soil | planted seeds near a tall fence / dug holes with a green shovel |

Prior checks verified all 1,536 main and 256 theme strings round-trip as eight ordinary F257 IDs each. Within each bank the two sides share no case-folded words, even articles. An ASCII case-insensitive literal scan found zero complete clauses in F146 training. Recheck the counts and disjoint stems at implementation. Individual words are familiar and may co-occur in training.

## Scoring and decisions

Use only serialized slot pairs, with the actual selected rows for Spread. Center each slot on F259's fixed 2,048 validation spans. Use FP64 cosine of concatenated slots. Divide one vote equally among tied best candidates within 1e−9. Treat zero-norm queries as full ties. Report strict wins, ties and collisions. Check 100% label-oracle retrieval, 25% for a constant vector, deranged labels and source-erased replay. Show slot-swapped similarity separately to diagnose ordering effects.

Compare surface overlap, aligned IDs, character trigrams, training-frequency distance, isolated target embeddings with oracle positions, input means and uncompressed contextual half-means from the same writer. A gain over spelling can reflect existing lexical knowledge. Require paired gains over isolated-word and contextual features before claiming additional organization from packing.

Preselect **40% four-way accuracy**, recovering one fifth of errors left by guessing, analogous to F260's two-way 60%. Require this and a 95% lower bound above 25% for the synthetic animal voice-and-half change. Require both directions above chance. Use 5,000 paired resamples of whole name pairs in this test. Show every class, leave-one-family-out sensitivity and the true mapping's rank among all 24 assignments.

Score direct label recovery and joint correct retrieval plus free decoding of the correct family. Parse exactly one marker from the relevant eight-word list. Missing, invalid or ambiguous outputs fail. Compare joint hits with uniform choice in the identical gallery. Require a positive lower bound on that gain for a decoded-recovery claim. Geometry can succeed independently. Actions, joint search and themes are separate diagnostics. Conclusions concern these four categories on one initialization.

## Frozen comparisons and primary endpoint

Before fitting anything new compare [F259](../00259-subword-slots/README.md)
Vector with its own encoder controls. Also show F259 Mean and
[F261](../00261-subword-prior/README.md) Vector, plus
[F262](../00262-subword-bits/README.md) Spread. Use the original
[F258](../00258-subword-dense/README.md) language reader's unordered
input vectors, isolated words and contextual half-means for comparison.
Expose only the completed message at ranking and decoding time.
Use BF16 forward passes on the 3090 with the original 256-row padded
batches. Leave checkpoints unchanged. This comparison measures raw
neighborhood quality. It does not use the F265 trained retrieval key.

Primary success is the stated four-way animal geometry threshold for
F259 Vector on A2 vs B3 and B4 (passive, different four-ID halves)
in both directions, with the positive decoded-gain condition. For
action diagnostics define the equivalent primary slice as A2 vs B3.
Report the changed voice and changed half factors independently.
Compare means with paired 95% bootstrap intervals over the 16 whole
name pairs, 5,000 repetitions, seed 2671. These are a small vocabulary
reused under multiple conditions. The assignment rank and per-class
results matter. Pretraining comparisons are secondary and any claim
about natural stories requires separate confirmation.

Require known oracle, tied, derangement and label-readout controls,
exact source erasure and frozen message replays, same scores in a
fresh process and independent recount of the primary result. Stop on
nonfinite values, reference failure or a command exceeding 30 minutes.
