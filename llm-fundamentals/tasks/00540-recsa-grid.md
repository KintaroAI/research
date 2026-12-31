# F552 · Can fixed positions replace a word dictionary at inference?

In [F543](../00543-recsa-continuous/README.md) the protected tree
saved .01548 bits per ID after interruptions. Repetition of the
192 candidate words accounted for only 15.3% of that saving.
Test whether the earlier passage can be found without checking
which words occur where.

## Hold histories and models fixed

Replay the same 128 pilot and 2,048 reporting triplets. Retain
all 128 predictions per story, true preceding text, Age4, the
F534 locator, F444 binary content tree with width eight and
the query-only opening at virtual ages 128 through 121. Keep
the F541 floor of .05 bits. No changes to training or weights.
This is transfer at inference on a reused open panel. No closed
data. Never supply upcoming IDs, source location or a repeat flag.

Use exactly the F543 bank of the first 15,744 visible IDs and
its last-32 query. Each key still uses the 24 visible IDs on
each side and omits the midpoint. In a regular bank of size m
put centers at 24 + floor((j + .5) × 15,696 / m), j from 0 to
m−1. This bounds all key contexts inside the original bank.
One center leads to one earlier aligned group of eight.

| Method | Centers | Input masking |
|---|---|---|
| Word | Original F543 complete occurrences | All 192 words and detected names |
| Grid | Regular, count matched to Word in each bank | Same as Word |
| Visible | Exactly the Grid positions | Leave all IDs visible apart from omitted midpoints |
| Fixed | Regular, 1,024 centers for every bank | Same as Visible |

Compare adjacent methods to separate changing positions,
unmasking and removing the dependence on the earlier count.
Only **Fixed** can form this index and query it with no
candidate dictionary at all. Neither the query IDs nor the
kinds of words determine its positions. The frozen models
still use the tokenizer and were trained with the dictionary.
Use the verified Word results and replay controls on those
exact histories. The previous masked center rule stays in
place for all words in Grid views. No new selection on
reported outcomes.

## Qualification and costs

Check F543, F541 and F534 archive hashes, histories and
forecast identities, including checks on the frozen locator.
Require the same 3,702 earlier repetitions on 1,371 reporting
stories. For each grid verify that every relevant source prefix
can contribute an aligned group, and report how many exact
repeat groups even have an anchor. Count repeat-group hits
for diagnostic purposes. Spacing changes this ceiling.

Reproduce the positive F543 control on the same 64 pilot
questions with supplied exact address, against both Age4 and
Wrong. Require at least .10 bits average saving against each.
This establishes reader capability independently of index
coverage. Check regular positions and visible views from
literal slices. Check that Fixed works without a lexicon and
changing a hidden suffix changes none of its earlier choices.
Require agreement with the literal tree and counted work on
a pilot for each bank type. Check every offset of the final
block with independent reader interventions in all three
placements and methods. As in F543 allow at most .25 absolute
logit error, .002 mean absolute target cost error and at least
99.5% first choice agreement per arm and placement. Report any
BF16 differences. Verify .05-bit protection and normalization
to 2e−11 throughout. Stop on failed qualification.

Report actual dot products, nodes built, first choices lost and
recovered, group alignment and per-ID and per-story losses.
Charge identical searches separately by layout. No wall time
claims. Keep original F543 inputs by reference. Save choices,
work, scores and digests sufficient for exact replay with
representative full embeddings and logits for independent
checks. In a fresh process verify all outputs and hashes.
Use CPU to check source and bank construction, sample rankings,
all saved cost calculations, protections and paired decisions.

## Primary test

Evaluate **Fixed with Floor** against Word with Floor. Report
the same decisions for Grid and Visible as diagnostics. Use
per-ID savings relative to unmodified Age4 on each placement.
Let gain be the Interrupted saving and source advantage be
that saving minus the Removed saving.

1. Require at least 80% of Word's gain and at least 80% of
   Word's source advantage. For each require a positive lower
   confidence bound on the paired margin above 70% of Word.
2. Require extra cost on Intact and Removed no more than
   .001 bits per ID, including upper bounds, as in F543.
3. Require at most 105% of Word's actual tree comparisons on
   each placement.

Use 5,000 paired percentile draws of whole story triplets, seed
5521, keeping all 128 tokens together. Point misses are
negative and uncertainty alone inconclusive. Give separate
outcomes for retention, safety and work. Show unprotected
results alongside protected ones. Compare against chance
overlap by calculating the expected prefix overlap of a
uniformly sampled anchor in each actual bank. A gain from
opening a nearby group does not establish which words caused
that improvement. Do not claim generalization to other texts,
training seeds or online generation.
