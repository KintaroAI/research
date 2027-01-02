# F635 · Can a frozen reader answer from compact event codes?

[F634](../00634-e5-codes/README.md) tests matching passages with a
question. This next test gives the same codecs one memory per event.
Ask whether a stored code can reconstruct enough information to tell
who gave the box to whom. Use the same trained codebooks, no fit or
adaptation on the events. This is a different task from finding the
event. The address is supplied. No retrieval ranking or original
vector is available to the decoder.

## Frozen transfer

Use all 384 unique [F627](../00627-e5-reader/README.md) test events,
384 stored E5 vectors and the unchanged questions and panel schedule.
Evaluate raw, one ID, direct byte and nibble, the two residual controls,
32-byte product codes and the 34-byte version with an ID. Repeat the
residual rotation damage of F634. Restore a 768-vector from each
payload, then use the frozen F627 transcription model and frozen
Qwen2.5-3B-Instruct. The three constant positions in eight are still
supplied. Do not adapt the projection or use event tokens to correct
the codes. Only the explicitly labeled text reference uses true event
tokens. For the diagnostic nearest-token check use training vocabulary
and report reconstructed positions. The decision uses unrestricted
next-token predictions from continuous transcription, with ties failed.

## Gates

Pin F634 books, evaluation and audit hashes. Check the frozen
F627 reader and archive, no overlap of name pairs and exact
reversal mapping. Replay the original, removed, reversed and
raw-adapter conditions including top two logits on 1,024 owner
queries. Require 1,015 original, zero empty, 1,014 raw-adapter wins
and 118 raw-adapter panels. Verify every payload byte count,
decoded shape and equality with independent decoders, and ensure
the same record produces the same output for an identical query.
Check that reversing actors retains words and flips the correct
owner. Stop downstream evaluation on any change in the reference
or numerical setup.

## Decision

Record collisions between 192 pairs of unique actor reversals.
If both directions have identical codes, an unrestricted single
answer cannot satisfy both role questions in both directions.
Compute the complete-panel ceiling from these collisions and
still evaluate all methods. Do not infer usable ownership from
absence of collisions. Keep the F630 counterexample in view.

The primary criterion for each codec is retaining at least 90%
of F627’s **same** 118 successful panels, thus at least 107.
Report total, retained, gained and lost, rows, paired reversals,
paired before/after, verb and role results, panel counts on 128
occurrences and 96 distinct panels, and 20,000 paired bootstrap
draws of 24 name-pair clusters with seed 635. Compare to the same
codec’s F634 hit retention. Count dictionary bytes separately and
explain what the direct event token IDs would cost. Test one GPU
with inference only. One hour cap, no closed exam.
