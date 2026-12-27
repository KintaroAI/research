# 00032 · Can grouping help without any correct interior cuts?

**27 December 2026** · [C41](../00041-shifted-cuts/README.md) · [C40](../00040-group-boundaries/README.md)

C40's randomly rearranged lengths left 37.8% of hidden operations at
the intended endpoints and token count. Those trials carried almost all
the final correlation. Test whether six groups and 21 windows per trial
still suffice when no internal cut remains in place.

## One new presentation

Read the two open C40 streams from its fixed archive on CPU, retaining
C39's exact action order, reward bits, original skills, cues and probes.
Carry forward the three verified C40 controls Aligned, Recut and Flat.
Check their original predictions and scores again. Only Shifted learns
anew, starting without counts.

For each six-call path, draw one direction with Python
`Random(4100 + seed).choice((-1, 1))` using one generator per seed in
trial order. Move all five interior cuts by that amount in primitive
steps. Share the resulting path across all six cues. No dependence on
responses, targets or hidden positions. The first and last cuts around
the whole path stay fixed. The four middle piece lengths stay unchanged.
Keep C40's codes for lengths two and three. Use A and B for single
steps, and 0123456789mnoprs in lexical A/B order for four-step pieces.
Compose every map from the same frozen primitives. No additional trials.

Require identical expanded paths, six nonempty pieces, zero shared
interior offsets and zero hidden spans with both endpoints retained,
including on successes. Report direction counts, end lengths, observed
token types, candidate and cache sizes, single-call shortcuts and ties.
Each scorer sees only the presented path, its executable maps and the
final bit for its cue. Use C40's pooled Pearson rule with the same ties.
As a diagnostic, measure how often the displaced window at the same
token indices still implements the intended effect on successful and
unsuccessful trials. Report the correlation for the intended effect at
its original token count. These checks have no role in selection.

## Decision and stopping

At 64, 256, 640 and 1,280 trials per cue record correct effects separately
from correct effects with original token counts. Freeze the final winners.
Use C40's 192 tiles per seed, isolated gC and transfer guC and wgC with
intermediate maps, unrolled execution and donor substitution. Keep half
turns separate. One cue accounts for 384 transfers. The main test is
whether Aligned and Recut each beat Shifted by at least one cue on each
seed at 1,280. If Shifted matches both on both seeds, exact interior
alignment was unnecessary here. Otherwise a tie on one seed is inconclusive.
Require a full cue advantage on both seeds for either direction of the
Shifted versus Flat comparison. Apply that same rule separately to half
turns. Early leads are descriptive. Changes in end pieces and vocabulary
limit causal claims. Stop if histories, controls or overlap checks fail.
No retuning, extra arms or seeds. Leave the closed exam sealed.
