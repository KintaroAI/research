# 00071 · Does a slower average protect a second start?

**2026-12-27** · [F00084](../00084-second-average/README.md)

The first trajectories in [F00078](../00078-slower-average/README.md)
passed both orders on the ordered text. A slow average that starts a
new learner may give enough time to detect a change before the learner
loses the earlier skill. Check whether the scores hold on an independent
initialization. Start only after full verification of F00078.

## Change only the starting weights

Use seed 2841 as in [F00067](../00067-second-opening/README.md).
That experiment shuffled its excerpts. Here both texts still arrive
in document order, exactly as in F00078. Check that both orders start
from the archived F00067 initial weights and that their hashes differ
from F00078. Keep all excerpts, probes, update counts, optimizer settings,
return visits, causal forecast and detector unchanged. Require exact
identity of all input-only detector values through confirmation and
the two delays. Do not use the expected delay to set the split.
The average still has a half-life of 128 updates. Once recruited both
learners can adapt at the same nominal rate. No replay or source labels.

## Decision

Use [the original stopping rules](00059-ordered-split.md). Stop for
inadequate skill at 512 or 2,048, missing the 128-excerpt detection
window or crossing the 0.15 early damage and acquisition cost limits.
Report Single, Fixed, Winner and both individual learners. In each
order require at most 0.03 extra bits per character on either old test
before the first return, at least 0.10 gain on both new tests and
at least 0.03 online saving over Single during the 32 return visits.
Also show whether the saving over Fixed reaches 0.03. Verify the
complete repeat including parameters, optimizer state, scores and
allocation. No search for a better seed. This repeats a setting on
the same passages. It does not estimate a causal half-life effect
on the new seed or test transfer to previously unseen text.
