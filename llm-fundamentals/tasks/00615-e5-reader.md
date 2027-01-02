# F627 · Can a frozen reader use a stored event vector after a new observation?

[The transfer study](../00602-memory-transfer-roles/README.md) saved two
role answers in advance. Here the record is an E5-base-v2 passage
embedding. No role labels, queries, visits or language model outputs
supervise this interface. Join it to later facts in one Qwen2.5-3B-Instruct
context. A positive result would show continuous transcription using a
known grammar. It would leave compact opaque prefixes and general
reasoning for separate tests.

## Data and isolation

Train on F590's 84 training name pairs, two orders, gave or received,
and eight colors. All 2,688 distinct transfer strings get the same
syntactic treatment. The pilot and main tasks reuse the familiar
F602 panels, 16 and 128. Exclude the old item observation and
question. Require 60/64 and 384/512 unique events respectively
and zero shared name pairs between training, pilot and main. Report
all occurrences and distinct panels. Verbs and people are familiar.
Repeated strings have one address each. Store 768 normalized float32
values for each distinct event, in an archive written before creating
new questions and visits. Freeze both models and save the arrays.
Keep strings out of the read path for all recalled arms.

### One event, then a question

Use the same raw Qwen chat prefix and suffix as F602. The original
record is the event plus a newline. The exact question is
“Who had the box before the transfer? Reply with just the person's name.”
Cross before and after, subject order and verb. A panel requires
all eight free next-token predictions. Give no choices.

### One event, then a new city mapping

Pick two cities from F595 per panel with seed 1627 for pilot and 2627
for test. Cross assignment to the two people and display order. These
four variants share the same role queries as above. Hold the two new
lines fixed under both verb and subject swaps. Example following the
event, with a newline between lines

    John visited Paris.
    Alice visited Berlin.
    Who had the box before the transfer? Which city did that person visit? Reply with just the city name.

The gold city follows from the old owner and the newly provided mapping.
Changing the subject order, verb, time or mapping reverses the correct
answer. Changing display order has no effect. Require all 32
predictions in a complete panel. No choices beyond the new facts.

## Fit and controls

A normalized E5 vector is standardized per feature with training
statistics only. Fit a 768→256 GELU→5×2048 projection to five varying
input embeddings in an eight-position Qwen event. Three constant
IDs come from the training template alone. Per-element MSE normalized
by the mean squared training target. AdamW, seed 627, batch 128
uniform with replacement, .001 rate cosine decay to .0001, weight
decay .01, clip 1, 4,096 steps. Final step only. Report bytes and
compute for fitting, storing and reading. No backward pass in Qwen.
Use unrestricted token scores, counting exact ties as wrong. Include
the event text control, missing event, recalled continuous adapter,
opposite actor record, unchanged subject order regardless of swap,
unrelated panel from another pair, and nearest training token per
position for a lexical diagnostic. Choose nearest by cosine. Do not
supply the original names at read time except in the new city facts.
Include a deterministic grammar oracle separately.

## Gates and decisions

Qualify owner and city separately before any fit. Require all row
counts, exact answer tokens, exact equality of original token IDs and
the assembled embedding path including logits, intact addresses and
no swapped E5 collisions. Round-trip the grammar on every row. Reject
omissions or repeated coordinates. Test the empty record, reversed
event and original. Require the following per task in the pilot.
Recheck on main text before interpreting any learned result.

* Original at least 85% overall, at least 75% per verb and per role.
  Original completely correct on at least half the owner panels and a
  quarter of the city panels. Reversing actors must change the prediction
  to the correct opposite in at least 70% of actor pairs. Check accuracy
  against both original and reversed truth.
* Empty at most 50% and zero complete panels. No event-independent
  strategy can beat 50% on all balanced variants.
* If owner fails, stop before fitting. If only city fails, save its
  pilot, stop city work and proceed with qualified owner alone. No
  prompt selection on main. Time cap 60 minutes, one training seed,
  one GPU. Stop on nonfinite values, changed input or failed replay.

For each qualified task require the continuous adapter to reach
70% rows, retain at least half the original fully correct panels,
and show positive lower 95% paired bounds on complete panels against
both fixed order and unrelated memory. Resample unordered name pairs
20,000 times with seed 627. Count gains and losses, row accuracy by
condition and all correct interventions. Report the two tasks separately.
No improvement claim from reconstruction alone. Exclude the closed exam.

For unrelated memory take the next panel with two disjoint people
and the same order and verb. Also report the response to identical
fixed memory across the complete request stream. Evaluate reversed,
fixed-order and unrelated by explicit substitution of the archived
record pointer. Check arm addresses independently. For text reversal
a permutation of predictions is valid only after verifying the exact
same suffix. For comparison to the reader store only the best two
token IDs and scores for each query, without restricting the output.
