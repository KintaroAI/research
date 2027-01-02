# F665 · Can a reader check its own memory shortlist?

[F662](../00662-e5-cues/README.md) found the designated source in
8,189 of 8,192 exact E5 top fours. With the Aligned reader, the first
result solved just **one of 512** complete pair and color panels.
A specialized index constructed from transcribed records solved 418.
Test whether checking the known participant with the frozen reader can
recover much of the gap, without reading the stored sentence as a
sequence of fields.

Run one open CPU replay of the pinned F656 and F662 captures, within
ten minutes including qualification and independent checks. No fitting,
new inference, external inputs or closed exam. Use all 64 supplied
archives, 128 cue strings and 8,192 requests. The four candidates for
each cue are fixed in the original E5 order. Each archive has only
64 records and exactly one designated answer per cue.

## Confirm the known role

For “Who gave the red box to Sarah?” Sarah is the **receiver**. Read
the archived answer to “Who had the box after the transfer?” for each
of the four candidates. Take the first exact Sarah match. For “Who
received the white box from Alice?” check whether Alice held the box
**before** the transfer. Both prompts use the original instruction
“Reply with just the person's name.” An exact logit tie fails to match.
If no candidate matches, return the first E5 candidate.

The primary selector, **Confirm**, receives only the cue name, four
local IDs in E5 order and their known-role Aligned predictions. The
role determines which prediction to expose. The original E5 question
still contains the color. No explicit color, stored actor identities,
record text, parsed transcription, score margin, requested-role output
or target is supplied to this selector. Controls use separate inputs.
Once selection is frozen, score the other role at the chosen address.
Use only archived F656 answers for the same input tokens and suffix.
A candidate's global ID is used only to fetch its own cached answer.

## Controls

* Keep all F662 selectors including E5, the full Aligned grammar index
  and direct text address. Compare with each fixed E5 position (Pos2,
  Pos3, Pos4 in addition to E5).
* WrongRole compares the cue name against the opposite prompt by design.
  Shift spends the same four checks and uses the candidate two positions
  away cyclically from the first match. Both fall back to E5 first.
* LastMatch uses the last match, with E5 first as fallback. StrictRole
  abstains when there is no match. PriorRole and TextRole use those
  readers to check the known name. Keep the final reader Aligned for
  all primary comparisons and give separate results with Prior and Text.
* Rule4 restricts the previously frozen Aligned grammar posting to E5's
  four, taking the first in E5 order. Rule4Local uses F662 local-address
  order on that same intersection. Both abstain on no match.

## Qualification, score and decision

Verify both archives by digest. Check all before and after requests,
source IDs, unrestricted top-two winners, ties and repeated prompts.
Reconstruct all E5 top fours and the eight earlier controls. Check the
fallback, multiple matches, abstention, tie, swapped role and matched
shift on synthetic data. Require F662's 4,357 correct first addresses,
8,189 within four, 1 E5 joint panel, 418 specialized joint panels and
442 at the supplied source. A broken replay stops the comparison.

Write selections before scoring. Independently reconstruct each choice
from the frozen evidence. Require the designated address and correct
answer on all **16** prompts for a joint panel, both wording families,
both directions, both orders and both roles. Count address-only,
answer-only, grounded, eight-prompt and joint outcomes separately.
Report the ceiling when the target is in the shortlist and the final
reader is right, the frequency of no match or multiple matches,
corrections and regressions against E5, and the number of cached checks.
One full replay entails 524,288 original E5 dot products, 32,768 logical
known-role checks and 8,192 final reads. Report distinct cached requests
separately. The archive already contains the answers, so this cannot
estimate fresh model throughput.

Pass if Confirm gains **at least 52 net joint panels** over E5 (ten
percentage points rounded up), and every lower paired 95% bound is
positive against E5, Pos2, Pos3, Pos4, WrongRole and Shift. Resample
the two casts independently with replacement 20,000 times using seed
665, keeping both colors and the frozen retrieval outcomes together.
Report a separate proximity threshold of **377** joint panels, at
least 90% of F662's 418. Also compare the same panel identities. The
proximity threshold has no bearing on the primary decision.

This is a retrieval diagnostic with known roles, frozen projected
answers, a supplied archive boundary and nearly complete top-four
coverage. It does not establish general language understanding, a
better initial search, or a runtime advantage.
