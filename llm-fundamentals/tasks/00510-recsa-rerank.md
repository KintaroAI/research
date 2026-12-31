# F522 · Reread the eight proposed addresses jointly with the query

[F520](../00520-recsa-mining/README.md) found the correct group
in 126 of 384 interrupted stories with Hard and the content tree.
The eight proposals included it in 199. Test whether allowing
attention between both masked contexts improves the final choice.

## Training

Freeze the F520 Hard locator. Use the same name lexicon, masks,
pair extraction and 48-key and 32-query views as F441. Use 65,536
new training pairs and the next 4,096 pairs for validation, from
10M chunks beginning at F257 training offset 135M and ending
before 285M. For each batch of 32 queries sample 512 distinct
eligible other mentions. Use training offsets [310M,328M) for the
train distractors and [328M,330M) for validation distractors.
Require all views inside the designated regions. Take the seven
highest by Hard cosine and put the true key in a random slot.
Keep all lists fixed for training. No filtering on spelling.

Copy Hard's frozen word table and initialize a trainable projection,
position vectors and two attention blocks from it. Concatenate the
two views into one 80-position input. Average each view after
joint attention, concatenate these two vectors and use a small
hidden GELU layer with zero-initialized final projection. Add its
scalar to the original cosine divided by .07. Train by eight-way
cross entropy, AdamW at peak .0001, weight decay .01, 128 steps
of warmup, cosine decay to one tenth, clip norm one, seed 5221.
Use 32 lists per step. Validate after 512, 2,048 and 4,096 updates
to allow a second epoch if early improvements develop slowly.
Choose the lowest validation cross entropy among those three,
earliest on ties, before scoring the open stories. Stop on
nonfinite training or validation top-one below 10% at 512.

## Actual lists and controls

Use the exact eight remote proposals from each of the F520 Hard
and Base (F441) Group and Scan searches. Freeze lists and
cosines, including all lists missing the true group. No answer,
cue, position or intrusion offset enters scoring. Use the learned
correction on each proposal. If tied, retain proposal order.

* Original keeps the previous first choice.
* Joint uses actual masked views of the key and question.
* Displaced leaves the key and original score untouched. Only
  for the correction, exchange questions by half-rotation within
  the three original strata (96, 96, 192). Each swap is two-way.

Bind archived inputs and exact winners. Check held-out disjointness,
all masked views on both edits and hidden-answer changes, random
positive slots, top-seven selection, zero correction, frozen
embeddings, a matched optimization step and decision fixtures.
Require held-out original top-one above 20% on forced-present lists,
at least 180 actual Hard Group lists with a hit and at least 150
without one. Stop downstream testing on any failed prerequisite.

## Decision

The primary test counts Hard Group hits among all 384 open stories
at 16K after inserting unrelated text. Require Joint to add 10
or more top-one hits over Original and at least five over
Displaced. Require positive lower 95% paired percentile limits
against both. Resample 192 whole exchange pairs 5,000 times with
seed 5222. Point shortfall is negative, uncertainty alone
inconclusive. Keep all other list comparisons diagnostic.

Also report exact token accuracy, missing-group counts,
recoveries, losses, overlap with F514 successes and extra
attention work. This study cannot establish safe refusal on
absent sources or actual reader gains. Save lists, model states,
logs, scores and rankings. Verify in a fresh process and
independently recount sources, choices and outcomes on CPU.
