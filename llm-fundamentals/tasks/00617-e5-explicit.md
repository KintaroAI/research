# F629 · Use a generated name explicitly in the next question

[F628](../00628-e5-bridge/README.md) stopped at 298/512 on original
text even with the correct name in a previous turn. After two visit
lines, “that person” could refer to either of the two most recently
mentioned names. Test a literal binding by the program. Substitute
the model's own generated token in “Which city did NAME visit?”
No change to any other content. No name from labels, no name recovery
from the visits. The question is reconstructed using the decoded token
and ordinary tokenization in its new location. Record both IDs.
An error, including the empty record's “user”, must propagate. A tied
first prediction is counted as a failure, even if the city is correct.

Keep the [F628 plan](00616-e5-bridge.md) arms, gates, assignment and
scoring. In both opposite controls replace the first generated name
and its copy in the question together. In the new main run use the
same transfer, actual owner prediction and later visits as in the
original pilot design. One request stream, frozen E5, F627 adapter
and Qwen. Keep 16 pilot and 128 main panels, 32 requests per panel.
There were no main city queries in F627 or F628. The change targets a
previously seen pilot, so a positive pilot alone cannot establish it.

## Qualification and decision

Recount F628's failed pilot. Verify causality by changing the gold
while holding the generated first token fixed. The new question and
model inputs must not change. Require that deleting the repeated
name and restoring “that person” recovers the old prompt exactly.
Check every saved generated input and visit mapping. Verify ID and
embedding logit agreement on all original pilot cases. Reuse the
tie, damaged token, panel and grammar checks. If the original gates
fail again, stop development of this task. Preserve this control.

Require 85% original accuracy, at least 75% per role and verb, at
least a quarter of panels, 70% actor pairs correct on both orders,
and 25 percentage points of damage from exchanging generated names.
Empty at most 50% and no full panels. Require the same controls
on main before reading Soft. Require at least 70% correct chains
on Soft, retain at least half the original complete city panels,
and beat Empty, Opposite and Reverse on complete panels with positive
lower paired bounds. Use seed 628 and 20,000 draws by unordered name
pair. Report all requests and complete panels and preserve the score
of the first answer separately from the final answer. Verify with
a fresh reload and independent audit. One 3090, 45 minutes, no fit,
no closed exam. A success demonstrates an explicitly bound lookup.
This remains distinct from reasoning using opaque prefixes.
