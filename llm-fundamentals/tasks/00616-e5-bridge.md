# F628 · Can one explicit intermediate answer make an old event useful?

[F627](../00627-e5-reader/README.md) failed to qualify the city
question even on original text. The reader had to recover ownership
and look up another fact in a single next-token prediction. Test a
different protocol with no fitting or prompt search. Continue in the
same context. The intermediate name is a free model prediction.
No correct answer may be inserted for the deployed comparisons.

## One recalled event and one later turn

Reuse F627's entire owner question and answer, including its single
Qwen context and all eight event positions if present. Use each
saved unrestricted winning token exactly once, then a chat turn
boundary. At the new turn, append the two visit statements in F627
order and ask “Which city did that person visit? Reply with just
the city name.” This time the old owner question and prediction
precede the visits. The language model can attend to all of them.
No task-specific choice list, second context, learning, parser or
name copied from the visits enters the deployable path. Score the
unrestricted next token. A tie at either step is a failure. Record
both the final score and whether both intermediate and final answers
are right. Reject any fixed prompt whose tokenization fails.

Hold visits constant while independently flipping transfer direction,
verb and before/after. For each transfer, swap the city assignments,
then reverse the display order. The correct answer must change on
each of the first four flips and remain identical on the last. The
32 combinations form one panel. Reuse F627's original pilot and
unopened test city assignments, one shared seed. F627 never queried
the main city benchmark.

## Comparisons

* **Text** starts with the original transfer.
* **Soft** uses the F627 event embedding and its frozen continuous
  transcription. Same archive, adapter and reader.
* **Reverse** reads the opposite transfer, including its recorded
  model response. With all other tokens identical it must be an
  exact permutation of Soft. Use this permutation for scoring.
* **Empty** is the F627 empty event and predicted token.
* **Opposite** leaves the Soft context intact and supplies the
  generated token from the swapped event in place of its own.
  This intervention tests whether the reader uses the intermediate
  answer. Keep both events out of the later turn.
* **TextOpposite** applies the same intervention to Text.
Use F627’s direct city prompt with original text as a pilot reference
only. It failed the text gate. Never test it on main.

The two-step protocol changes timing, prompt, number of forward
passes and which answer can be attended to. Only the intermediate
token intervention isolates the effect of what was said. It can
still fail because of conflict between two genuine sources. Count
the additional work, including the first input and the new full
prefill, without KV caching. Do not infer general long-range recall
or autonomous reasoning. Explicit task decomposition is supplied.

## Before the main pass

Replay the saved owner readout for Text, Empty and Soft on the main
split and Text, Empty on pilot. Check archive and original hashes.
Use the original-text pilot to qualify composition. Require 85% city
accuracy, 75% per role and verb, four of 16 full panels, and 70%
actor-reversal pairs correct on both sides. Require empty memory at
most 50% with no correct panel. Verify original embeddings match
token-ID logits exactly and that exchanging the model's two names
reduces the original score by at least 25 percentage points. Check
that every transfer address, intermediate token, visit and answer
matches its intended origin and that the true visit mapping scores
perfectly in an independent grammar control. Stop on prior drift,
failed gates, time exhaustion or nonfinite output.

Repeat original qualification on main, with at least 32 complete
panels. If it fails, stop at the positive and damage controls. To
claim successful reuse require Soft to reach 70% correct two-answer
chains, retain half the city panels solved by Text, and beat
Empty, Reverse and Opposite with positive lower bounds on final
complete panels. Report per-row accuracy, complete panels and
paired gains and losses. Use 20,000 paired resamples by the 24
unordered name pairs with seed 628. Verify main ranks with a fresh
reload and a separate tally. One GPU, 45 minute cap, no closed exam.

Use explicit ChatML boundaries between turns, no system message.
Emit the original top ID even on a tie for computational coverage,
and count a tied first answer as a failure in the final score as
well. Report unrestricted second-token correctness alone separately.
Evaluate the wrong-intermediate control on both original and
recalled records against the unaltered gold. Reversal changes both
record and answer. Materialize reversal results by exact permutation
only when all other inputs coincide. Archive a score for every row.
