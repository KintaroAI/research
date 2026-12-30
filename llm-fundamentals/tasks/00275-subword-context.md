# F287 · What is reconstruction worth to a language model?

A reconstruction mistake can be harmless, or it might change what
the language model predicts next. Take an independent text reader
([F258](../00258-subword-dense/README.md)) and feed it the text
opened from a single saved root. Compare prediction costs with full
history and with spending the same bytes on the most recent IDs.
No model changes or training. The closed exam stays sealed.

## Cases and controls

Use the 2,048 fixed [F263](../00263-subword-recursion/README.md)
report blocks of 64. Read the following 16 real IDs in the F257
stream as targets. Do not condition selection on a word, boundary
or perfect reconstruction. The model sees a candidate past and,
during scoring only, all preceding real IDs of the target. Score
the boundary ID separately and the 16-ID average, including the
first ID. Report bits per ID, top choice accuracy, agreement with
full context and 5,000 paired 95% intervals resampling whole cases
with seed 2871. Some cases cross story boundaries. No free generation.

Use the ten registered decodes of [F282](../00282-subword-repair/README.md)
with no repairs. Their scoring arrays are the greedy texts read in
previous studies using only the packet. For each also replace the
last eight predictions with the eight true IDs. This requires 14
extra bytes packed at 14 bits per ID. Charge for the tail and keep
the whole root. A full baseline is 112 bytes. Each matched tail
control stores the last min(64, floor(bytes × 8 / 14)) exact IDs.
This allows a fixed schema for every format and omits model,
offset and index costs. Also report only the last one, eight,
16 and 32 real IDs. Use the full text from a different case
as a negative control and replace its last eight in a second
control. Include donor swaps on the primary arm with the eight
exact IDs held fixed.

## Decision

Primary arm is the 96-byte Hybrid plus 14 bytes of exact tail.
Can the older part contribute after the tail is preserved?
Require a paired upper 95% bound below zero on mean loss change
against the same eight-ID tail alone, against the unmodified
Hybrid, and against a swapped Hybrid with the same tail. Require
the upper bound on the increase over the full 64 real IDs under
0.05 bit per ID. This is a utility claim only. A stronger efficiency
claim additionally needs a paired advantage over the 62-ID tail
available at the same fixed-width budget. Show the latter difference
for every channel. No architecture selection or extended-context
claim on this 64-ID test.

Verify all source packets and text, archived F258 replay, true target
alignment including the first prediction, no access to later IDs,
swapped and intact controls, constant-logit oracle, byte counts,
exact 14-bit padding and readback of each retained suffix. Require
fresh-process agreement on choices and loss within 1e−5 bits using
a second reduction and independent CPU recount of all matched
comparisons and decisions. Use the same RTX 4090 and BF16 Flash
reader as F258. Stop on failed controls or any command above
25 minutes.
