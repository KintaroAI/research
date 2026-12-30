# F261 · Does next-word training change what a summary keeps?

Repeat the three [F259](../00259-subword-slots/README.md) arms by loading
the verified [F258](../00258-subword-dense/README.md) language weights
instead of a fresh text network. Leave the learned queries and codes at
their F259 start, along with the same eight reader queries. This keeps
every parameter outside the language model unchanged. Use no language
loss during reconstruction. This comparison estimates the effect of
extra pretraining, including its cost.

## Design

Require a verified F258 that beat unigram text loss. Carry any paired
recall failures as a limitation. Both scratch and pretrained codecs
use the 3090. Require independent F259 results and the F260 event
panel to compare. Reuse F259 data, initialization seed for new rows,
batch order, optimizer, checkpoints and early stopping. The writer
and reader share one model as before. Record the initial scale of
the two kinds of embeddings. No hyperparameter search. Check a fresh
optimizer, same starts, gradients, serialized payloads, distinct
weights and isolated decodes before training.

Use the unchanged [F260](../00260-subword-events/README.md) novel
clauses and controls. Compute event similarity after validation
centering and decoding only the message. Record strict directional
recognition, mention-order strata and paired effects. Reuse the
same 5,000 draws of name pairs to estimate changes in balanced
accuracy. The same report data are intentionally reused here.

## Decision

The primary comparison is Vector against its F259 version.
Require at most one point loss in exact eight-ID recovery on report
text, at least 60% balanced retrieval in **both** mention orders
with lower confidence bounds over 50%, and positive lower bounds
on both nearer-minus-farther decoded advantages. Also require at
least five points improvement in opposite-order retrieval and a
positive lower confidence bound on that difference. Test Mean and
Hard as secondary outcomes. Record any collapse and every negative
result, including if the pretrained model reads worse.

Block on nonfinite loss, setup disagreement, any command exceeding
30 minutes, replay or recount failure. Reuse F259 and F260 checks,
including source-free replays, numerical tolerances and audits.
