# F300 · Open a summary before asking who gave the gift

[F297](../00297-subword-roleprobe/README.md) found high accuracy
on F263 Mean when it was given the 16-ID event alone. In full
64-ID passages the estimated held-actor result was almost chance
at event locations absent from probe fitting. Can **one archived
64-ID message** recover the needed relation?

## One supervised readout, no additional fitting examples

Use F297's exact held-actor folds, eight damaged fits and
factored query-to-event comparison. Regenerate and verify every
coefficient against F297. Use its test queries, opposite-role
rivals, both directions and fractional ties. No access to the
actual names, object, verb, grammar or event location during ranking.
The one changed sentence is surrounded by identical background
within each gallery. This favors a sum that cancels the background.
Do not assume a positive result transfers to arbitrary passages.

* **Expanded**, primary. Read the 1,024-byte F263 Mean root only.
  Predict the two 32-ID messages, then the four 16-ID messages.
  Transform each with the existing F297 event probe, compare it
  to the original 16-ID query key and average the four scores.
  Use the resulting matrix to score each direction independently.
  Do not read the original passage, predicted words or child index.
* **Stored**. Average the same comparisons with all four actual
  child messages. These cost 4,096 bytes per passage. The unchanged
  contexts contribute the same values to every passage in a row,
  but can affect the reverse query choice. Report both directions.
* **Retyped**. Decode the passage from the root into 64 predicted
  IDs and re-encode its four 16-ID spans before the same readout.
* **Located**. Give the event location to a diagnostic and use just
  that predicted child. Also report the isolated true event,
  direct passage readout and F297's event-to-root transfer. Save
  predicted-versus-true child cosine and event token fidelity.

All choices are made on the F285 main template episodes. A technical
precondition for stored averaging is that the **forward** choices
match the isolated ones because the distractor backgrounds cancel.
Check it with identical inputs and a common tie tolerance by scaling
all four-child score differences by four before rounding. If this
fails, diagnose the discrepancy before interpreting Expanded.
Also inspect the accuracy of identifying actors at changed locations.
No new model training. Keep the closed exam sealed.

## Screen

Require at least 80% averaged accuracy in Expanded with at least
75% at every position, mention-order stratum and direction.
Require a positive paired lower bound over direct passage readout
and direct event-to-passage transfer and five points over all eight
damaged fits. Report paired contrasts against Stored, Located and
Retyped, with 5,000 resamples of entire actor and noun rows per F285.
These intervals measure composition sensitivity. A useful secondary
result needs both directions above chance and a positive lower
bound over direct readout at held locations 2 and 4. No claim of
access by untrained cosine or general relation understanding.

Use the 4090 and F297's one-thread CPU settings. Verify packet
and source hashes, hidden data separation, exact
training-fold identities, invariance to child order, oracle controls
and fresh byte replay. Independently recompute all comparisons,
votes and decisions using a second implementation on CPU.
Stop at any failed control, nonfinite value, mismatch or command
over 40 minutes.
