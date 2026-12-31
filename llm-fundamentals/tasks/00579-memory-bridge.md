# F591 · Can a question-blind adapter make two F314 records usable?

Build on the admitted F590 text reader. Use F314 Eight with the F257
tokenizer, two independent events of at most 16 IDs each. Fill unused
positions with period IDs. Each message is two 256-wide FP16 vectors.
Check published hashes and positions. Freeze both models. Supply the two
addresses. Neither encoder nor adapter may see other records, questions,
actor options, indices, order of the sample, or any answer key. The reader
receives the same question as in F590. No memory text or cached states
from the task may bypass the summaries. Test each wording only if it
clears F590. Check exact records via the archived decoder on every
pilot and reporting message. Require at least 99% exact task tokens
per role and eligible wording on pilots, report misses on test. Do not
exclude failed test decodes. Inspect and requalify on setup failure.

Compare the adapters and the F590 controls on identical groups. Fit on
disjoint pairings, hold out both object and person pair in test. Check
first trainable gradient and first update, frozen models and identity of
repeated messages before the main run. Measure direct answer changes,
joint eight-answer wins, cost, memory positions, bytes, time per fit and
per query. The two texts must never be joined inside a writer.
Register exact fit, readout, decision thresholds and setup checks in this
file before implementation of training or access to test scores.

## Filler correction before pilot

The repeated period check lost a name and final punctuation in the
ownership fixtures, with two of the four non-padding strings exact.
Before seeing any F590 result, switch to the leading IDs of the fixed
string " It was fun." for the remaining zero to four positions. The
four miniature fixtures were exact with this suffix. Keep period as a
negative comparison. Recheck on the full 32 F590 pilot scenes in
both directions. If merged roots still fail 99% exact records in a
required cell, diagnose the loss with the original two unmerged leaves
and use them only after a separate successful qualification. No lowering
of thresholds or selection of individual rows.
