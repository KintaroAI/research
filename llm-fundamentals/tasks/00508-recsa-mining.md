# F520 · Train the locator against plausible but unrelated mentions

At 16K the [F441](../00441-recsa-locate/README.md) locator found
132 of the 384 interrupted groups in [F452](../00452-recsa-unseen/README.md)
with an exhaustive scan. The content tree found 112. By comparison,
[F514](../00514-recsa-confirmage/README.md)'s reader solved 297 of
these stories when given the right address. Test a change to the
locator's training while keeping its architecture and search fixed.

## One extra competing key per query

Start from F441's exact 8,192-step locator. Keep its training-only
lexicon, central-word omission, 24 IDs on either side of the earlier
word and 32 just before the later mention. Mask all detected names
in both views. Keep the 131,072 training and 4,096 validation pairs
fixed. Use the same 128 positives per update and two extra epochs
in both arms. Use fresh AdamW, peak .0001, 64-step linear warmup,
cosine decay to one tenth, clip norm one, seed 5201 and terminal
weights after 2,048 steps. Keep the text embedding frozen.

Select 512 distinct eligible mentions per batch uniformly from
F257 training offsets [300M,310M), keeping the full key inside.
Both continuations see the same candidate sets. Compute cosines
once with the unchanged locator, using only training inputs.

* **Random** takes a uniform candidate independently per query.
* **Hard** takes the candidate scoring highest with that query.
* **Base** is the original F441 locator without continuation.

Pass each selected key through the live locator. In the query-to-key
half of F441's symmetric cross entropy append that single extra
competitor to the 128 batch keys. Keep the reverse half unchanged,
with temperature .07 both ways. Both training arms compute the
same number of embeddings and scores. Report mining cost separately.
Do not filter by spelling. Count same-spelling negatives as a
possible source of false negatives. Use no probe text to mine keys.

## Qualification

Bind F257, F441, F452 and F514. Verify corpus offsets and source
shards for positives, negatives, open stories and inserted material.
Rebuild F452 candidate lists from the visible prefix. Require
identical masked views on both edits and after changing hidden
answers, and availability of every cue. Neither answer nor cue
position nor location of the interruption can enter search.
Bind the F441 validation score. Reproduce its 132 scan and 112
tree hits, including individual winners. Check actual mining,
masked inputs, scoring and one matched training step with the
same frozen table. Stop for a broken control, nonfinite values,
or validation below 5% after 512 steps. No closed exam.

## Decisions

Rank the identical 245,130 eligible mentions over all 384 open
Gap16K questions. Count success when the top mention belongs
to the same aligned group of eight as the cue. Require Hard
to gain at least 12 such wins over **each** of Random and Base,
with positive lower 95% bounds over both. A point miss is negative.
An uncertainty miss alone is inconclusive. Use 5,000 paired
percentile resamples of whole stories, seed 5202. One seed and
reused open data.

Also report exact positions, top-eight group coverage, whether
errors came from the inserted material or original prefix, and
the F444 content tree with beam eight and actual comparisons.
Count hits overlapping F514's successful oracle reads. That
intersection is an access diagnostic. No live reader answers
are measured and no speed claim is made.

Save checkpoints, schedules, mined indices, embeddings, rankings
and outcomes. Recreate mining and ranking from saved checkpoints
in a fresh process. Independently audit data support, decisions,
search and training logs on CPU. No bitwise retraining claim.
