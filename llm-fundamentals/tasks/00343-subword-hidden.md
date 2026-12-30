# F355 · Use the reader's own predictive state to look up continuations

[F349](../00349-subword-votes/README.md)'s ten nearest continuous
Synopsis keys offered a correct next-ID vote only 12.41% of the time.
The pilot chose zero memory share. Does changing just the key help?
Then test whether the number and weighting of neighbors make this
memory useful for the frozen language model.

## Same store, stories and answers

Use the exact F349 positions, 98,304 consecutive 16-ID records from
F257's report stream, stored next IDs, 512 pilot and 8,192 evaluation
stories, and original source positions to break exact score ties.
Keep the same four predictions per story. Query only the immediately
preceding 16 IDs, always teacher-forced. Reuse F349's 96–120 ID
reader probabilities, full-scan Float and literal controls from its
verified archive. Reproduce the reader and recheck controls. This is
a comparison on reused open stories. No training, updating the store,
prompt insertion, approximate search or closed exam.

Replace the Synopsis projection by the [F258](../00258-subword-dense/README.md)
reader's final 256-coordinate state at position 15 after the last
LayerNorm, just before the tied vocabulary projection. Encode every
16-ID row independently with the frozen reader's usual BF16 mixed
precision. Retain the resulting FP32 vectors and normalize in FP64
for exact CPU cosine search. No learned centering or whitening. Pass
neither the target ID nor stored answers to neighbor selection.

## Separate the key from the vote rule

1. **Hidden 10** averages the ten closest neighbors' next-ID votes.
   Compare directly to F349 Float under the same 1% mix. This
   diagnostic isolates the predictive key. Report the probability
   assigned to the true ID, any correct vote, top-ten overlap and
   paired change in bits per ID. Also choose a mix on the pilot with
   ten uniform votes, keeping F349's grid.
2. **Tuned**, the primary practical test, uses only the same exact
   rank list. Pool the first 10, 64 or 256 neighbors. Weight their
   next-ID votes by softmax of β times cosine, with β in 0, 20 or
   80. Zero gives uniform votes. Interpolate the memory distribution
   with the reader at λ in 0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10
   or 0.20. Minimize mean pilot loss on 2,048 targets. Break ties
   by lower λ, then fewer neighbors, then lower β. Lock all choices
   before evaluation. Report the pilot grid. Zero rejects deployment.
3. Keep selections and weights fixed but permute the continuation
   labels with F349's seed 3491. Report this control at selected
   settings and at 1% for every vote rule. Publish the prespecified
   1% diagnostics for every candidate even when the pilot rejects
   mixing. These comparisons cannot override a negative deployment
   result. Compare directly to F349 Float and Literal at matched 1%.
   Also compare to the F349 pilot-selected reader without memory.
   Report results for F349's suffix-length strata. With just two
   exact matches, make no claim about verbatim repetition.

## Decide and check

Require Tuned to select a positive λ, save at least 0.005 bits per
target relative to F258, and beat its permuted values. Require positive
paired 95% lower bounds on both improvements. Point failure is
negative and an interval miss alone is inconclusive. Otherwise pass.
These are F349's margins. Reuse 5,000 paired draws of the original
2,048 evaluation quartets and seed 3492. Keep all four positions and
methods together. No claim of improvement over literal matching without
a positive paired lower bound. Compression is a separate future test
conditional on a positive deployment result.

Bind all input archives and model hashes. Recheck F349 windows,
chronology, suffixes, stored continuations, permutations, pilot and
evaluation separation. Before evaluation, match pilot reader costs,
unchanged first predictions and keys after perturbation of later IDs
at identical batch shape, direct 16-ID logits from the stored state
via the existing output head, a known nearest record and a damaged
value, ordering under ties, the uniform and sharp limits, zero-mix
rejection and decision thresholds. Replay F349 pilot scores and verify
the archived reader predictions again on evaluation. Block on failed
qualification. A timeout, nonfinite score or disagreement is
inconclusive. Require byte-identical replay and an independent CPU
recount of full-bank ranks, votes, tuning, losses and intervals.

Use the original F258 scoring GPU (4090, device 1) briefly, capped
at 10% of device memory. Reuse the archived GPU 0 Synopsis results,
so no new 3090 allocation is needed. Limit CPU search to eight threads
and host RAM to 12 GB. Cap each command at 2,400 seconds and this
experiment at 90 minutes. Report index storage and search costs.
