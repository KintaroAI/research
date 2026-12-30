# F370 · Train a search key across a 96-subword interruption

In [F365](../00365-subword-prekeys/README.md) a key learned
on sibling excerpts found the older story only 33 times out
of 1,536 even with exhaustive search. Rare found 387 using
literal subwords and pairs. Does training directly for the
same gap let a 128-coordinate key retrieve more useful text?

## Training and development

Use [F257](../00257-subword-corpus/README.md)'s **training**
material only for fitting and screening. Use the pinned source
documents from training shards 02–15 for fit and 16–19 for
development. Exclude canonical duplicates within and between
roles and with F360, including pilot and distractor documents.
Check every complete training and development window for
exact membership in F257 train. Use the confirmed original
document boundaries. Keep the closed exam sealed.

For active stories of at least 290 IDs draw one uniform interior
288-ID window. Use the first 64 IDs for the stored record and
IDs 160 through 255 for the observed query. Neither hidden text
nor later targets enter the learner. For development distractors
draw one interior 64-ID record from other stories of at least
194 IDs. Drop blank lines inside windows, duplicate records
and duplicate queries. Take the first 32,768 qualifying
training stories and 2,048 development questions plus 14,336
development distractors in shard order, giving active stories
priority. Stop if insufficient. Use seed 3701 for training,
3702 for development cuts and 3703 for independent shuffling.
Use one shuffled set of 2,048 development questions for all
bank sizes. The 2,048-record bank holds just their older
passages. At 12,288 and 16,384 include shuffled distractors.
Reorder addresses and questions independently. No identity,
address or target is an input to either tower. Labels belong
only to training supervision and the evaluator.

## One matched negative intervention

Fit two copies with identical random initialization and training
schedule. Use shared 128-dimensional subword embeddings. Include
single IDs and ordered adjacent ID pairs containing an ASCII
letter, as in F360. Use a product of the two embeddings after
rotating one by one coordinate as the pair feature. Pool
embeddings with learned weights and a rarity prior computed
only from the 32,768 training records. Use separate residual
projections and weighting for record and query. Normalize each
128-coordinate result for cosine scoring and store in FP16.
Compare with the untrained model as a control for direct matches.

For every query score all 128 records in its batch and two
additional wrong records for that query. Use cross entropy
on the matching record at temperature 0.07. **Hard** takes
the two highest wrong choices from F360's Rare search on the
training bank. **Random** chooses two distinct wrong training
records uniformly. The other batch records are in both
denominators. A dedicated wrong record may also appear in
the rest of a batch. Keep the extra pair fixed across epochs.
No mining on development or report. No access to the reader
during key training.

Use one seed, 3704 for the two extra random addresses, 3705 for
initial parameters and 3706 for the 16 shuffled training passes.
Use AdamW at 0.003 with weight decay 0.01, 128 steps of warmup
and cosine decay to 0.0003. Clip gradient norm at 1. Evaluate
at step 0, 256, 1,024 and 4,096 on both smaller and larger
exhaustive development banks. Match training positions and
optimizer settings. No checkpoint selection. Run sequentially
on the shared 4090, cap memory and measure observed time.

## Spend reader calls only on a competitive key

1. Authenticate sources, original F360 scoring and F365 code,
   training-only counts and negatives, exact seen text and
   independence of documents. Require correct self-matches and
   sensitivity to shifted keys. Check that training differentiates
   both towers and embeddings, that wrong addresses are distinct
   from the true one, and that the same initial parameters give
   identical keys. Reproduce pilot utility of at least 0.02 bits
   for Full and Located at gap 96 over Suffix. Reproduce 32 F360
   Rare choices and costs without changing the frozen reader.
2. **Early floor.** Stop both arms after 1,024 updates if neither
   reaches half of Rare's top-four hits in the 16,384-record
   development bank by exhaustive search. Otherwise run both
   to 4,096. Stop on any nonfinite score, setup failure or a
   stage over 30 minutes.
3. **Development screen.** At the terminal checkpoint, also
   search the 12,288-record development bank with the balanced
   width-16 cosine tree from F365. Require Hard to reach 90% of
   Rare's top-four hits at 16,384 by exhaustive scan **and**
   90% at 12,288 by tree, each relative to Rare at that size.
   This tolerates a 10% development shortfall but rejects a
   repeat of F365's large deficit. If either floor misses,
   record the negative screen and **skip F360 report search
   and all report reader calls**. Hard is the primary candidate
   regardless of Random's result.
4. On passing, compare both keys to Rare on the unchanged F360
   gap-96 pair of 24,576-record banks. Measure top-four coverage
   for the trees and exhaustive scans separately. **Skip new
   reader calls** if the Hard tree fails to beat Rare's 387
   source hits out of 1,536. The primary coverage point is then
   already lost. Include the random control's search result.
5. If still competitive, price only the tree's four finalists
   per question. Keep F360's observed ranking and refusal rule,
   F258 reader, missing-source trials, 96-suffix fallback and 32
   new targets. Bind the decisions before scoring. Reuse F360's
   verified Rare and reference outputs. Report time, storage,
   searched nodes, reader positions and training exposure.

These screens are spending rules. Passing them is insufficient
for a positive result. Failure at a screen is negative for the
tested procedure, with later comparisons explicitly unmeasured.

## Primary test

Require all four [F365](../tasks/00353-subword-prekeys.md)
criteria replacing Mean+Rare with Hard alone. Require increased
top-four coverage and lower present Guard cost over Rare with
positive paired 95% lower bounds on improvements. Also require
present savings over Suffix at least 0.005 bits with positive
lower bound and absent excess below 0.005 including the upper
bound. A point miss is negative. An interval miss alone is
inconclusive. Resample 1,536 paired report stories 5,000 times
with seed 3606 holding banks fixed. Describe differences from
Random and the untrained model separately. Replay each saved
model, independently recount ranks, decisions and screens on CPU,
and verify any reported predictions. Reuse of F360 limits any
generalization claim. A fresh confirmation needs a separate plan.
