# 00064 · Should a source switch also shorten the visible history?

**2026-12-27** · [F00077](../00077-hidden-context/README.md)

[F00076](../00076-split-trees/README.md)'s two small trees beat a
pooled tree. At 32 characters per visit its filter lost to equal mixing.
The first eight forecasts after a switch can condition on characters
from the previous text. Test whether a distribution over the amount
of history to keep reduces that cost without being told about switches.

## Freeze everything except context length

Use F00076's packed Detected1 and Detected2 unchanged. Reproduce its
chronological Shakespeare and GPT-4 TinyStories open streams at 256 and
32 characters per visit, both orders. Keep the same first eight warm-up
characters for the entire stream. Score the next 131,064 targets on each.
Both trees initially get half the probability, with a full eight-character
history. Carry evidence continuously. No label, visit length, switch
signal or reset enters a forecast. No training or further texts.

* **Carry** is the F00076 filter. Even immediately after a hypothetical
  switch, each tree still reads all eight preceding characters.
* **Age** keeps a joint probability over tree identity and the number
  of preceding characters in the current visit, capped at eight.
  Each state predicts using only that many suffix characters, with
  exactly the stored trees' smoothing and fallback. Before observing
  an answer, mix all 18 distributions under the current probabilities.
  Multiply by the likelihood of the answer and normalize afterwards.
  On a stay, advance the age by one up to eight. On a switch, change
  trees and give the next prediction age zero, the root distribution.
  Marginalize all paths. No hard assignments.
* Both use the original **1/256** probability of a switch per character.
  Also run the same matched Carry and Age pair at **1/32** as a
  prespecified diagnostic following F00073. Keep **Equal** and
  **Pooled** from F00076 as references. No rate selection by scores.

## One budget

Charge the two packed files plus all state carried between predictions.
They occupy 3,883,576 bytes, leaving 64 of the 3,883,640-byte allowance.
Use the warm-up prediction directly. Subsequently store 16 float32
entries, the two sets of masses at ages one through eight conditional
on a stay. After reading and normalizing, scale these by one minus the
switch rate. The mass at age zero in each tree is the switch rate times
the opposite tree's summed conditional mass, so it needs no stored entry.
Check against a full double-precision implementation of all 18 states.
Apply F00076's accounting convention for code constants, input context,
working buffers and output traces. Report these separately from the
prediction state. The diagnostic rates are separate deployments.

## Decisions before scoring

Use bits per character, lower is better. For the primary 1/256 pair
require all of the following in **each** starting order.

* At 32 characters save at least 0.02 against Carry **and** 0.02
  against Equal. At 256 cost at most 0.005 extra against Carry.
* On either source at either length cost at most 0.01 extra against
  Carry. Stay within the byte budget.
* For the proposed explanation separately require at least 0.05
  saved over Carry on the first eight targets after actual switches
  in all four streams. Report later targets separately, excluding
  the initial visit from both groups. Also report probabilities of
  short context by time since an actual switch. Only the evaluator
  uses these boundaries.

Give the same comparisons for the faster diagnostic without allowing
it to rescue the primary decision. Report tradeoffs, savings against
Pooled and initial and later behavior. All four streams use the same
known texts and artificial changes. They cannot establish transfer to
new documents or identify a universal switching rate.

## Verification and stopping

Stop on mismatch with F00076's bytes, input hashes, exact full-depth
scores or Carry and Equal controls, nonfinite values, normalization or
causality failures, or an error over 0.0001 bits on any target against
the independent double-precision reference. Check previous-position
order, future mutation, the first prediction and a small exhaustive
path sum. Independently decode packed records. Repeat scores, decisions
and traces. Run all four cases on CPU even if a quality threshold fails.
Provide tests, an offline viewer and an archived summary.
