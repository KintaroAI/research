# F375 · Actor alignment when the two roles survive compression

[F372](../00372-subword-binding/README.md) stopped at its losslessness
gate. One Fresh sentence about a crane changed in two orders, from
“Bill fed a crane by the lake.” to “Bill Bill a crane fun the lake.”
Every actor and target noun was readable. No heads were fitted or
scored. Restrict the question here to **matching actors given intact
actor IDs and target nouns**, with measured sensitivity to the remaining
damage. It is an open, fixed-template experiment. The new check
explicitly uses the known location of that damage.

## Keep the data and fit fixed

Use the [F372 plan](00360-subword-binding.md) unchanged for all
examples, seeds, controls, heads, training and decisions. Bind its
failed setup and reproduce its observed arrays. Retain every case,
including both damaged children. No test IDs during fitting. Only
the frozen Paired model has prior vocabulary exposure. The generator
supplies matches by repeating the first symbol with independent
tails. This teaches a positional shortcut. No matching labels,
position indices or raw IDs enter the learned lookup. The externally
known 8-ID boundaries remain a strong assumption.

Each child supplies a 32-number learned matching address and a
128-number frozen content key. Compare both possible assignments
by summed address cosine. Score the candidate using concatenated
content cosine with that alignment and no centering. Compare with
Initial, Displaced, raw message cosine for matching, decoded first-ID
equality and supplied roles. Preserve child shuffles and unshuffled
checks. Record each match and choice. Read targets only for qualification,
the deterministic controls and scoring.

## New checks and sensitivity

In each of Original, Fresh and Shift require **all actor IDs and
target nouns intact and at least 99% complete 8-ID children**. A
noun must survive at the intended position of its sentence. Require
the exact F372 diagnostics including the locations of its four
changed IDs. Reproduce F368 LocalKey and all synthetic controls.
Measure actor alignment and choice accuracy separately. A discrepancy
in any prerequisite, nonfinite result, failed replay or failed audit
is inconclusive. Verify again from raw observations on CPU.

The primary evaluation keeps all 512 Original and 2,048 Fresh
decisions. For a prespecified sensitivity check remove the complete
Fresh block for the word crane, set 2 and the pair Bill/Joe. Keep
both assignments, sides and both query and candidate orders together.
Report all methods for that block (16 decisions) and the clean
remainder (2,032). Also mark direct exposure to a damaged query or
candidate. No retuning. Shift and the independent-symbol pilot are
diagnostics. Position is altered only in Shift.

Require on **both full panels** at least 90% correct actor alignment,
75% choices, 70% choices for each order and ten percentage points
in choices over both Initial and Displaced. A point miss is negative.
If the same gates fail on the clean Fresh remainder despite an overall
pass, classify the result as inconclusive. Repeated names and templates
remain dependent. Avoid general claims about natural language or role
discovery.

Use GPU0 (3090) with a 10% cap for brief inference. Allow eight CPU
threads or workers, 12 GB host memory and 3,600 seconds per command.
Study budget 100 minutes. Keep closed material sealed.
