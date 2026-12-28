# 00062 · Can one saved pair recognize a returning rule?

**28 December 2026** · [C71](../00071-pair-recall/README.md) · [C70](../00070-rule-reset/README.md)

C70 traced recovery to finding the right senders. An old pair can
already contain both the addresses and a complete truth table. Does
keeping one parent pay for the checks it displaces? Does reinstating
its votes beat learning a new table on the same two inputs?

## Matched histories and branches

Run C70 Senders through 1,024, continuing its independent fair draws
through 1,536. Replay the eight layouts 6501, 6502, 6601, 6602,
6801, 6802, 6901, 6902 and check against its archive. Add two fresh
layouts 7101 and 7102. Report both groups separately. C70's frozen
test at 1,024 precedes the new revision there. Continue scheduled
revisions every 128 through 1,408. Count sender evidence until then.

Each receiver j needs XOR of two adjacent originals in a ring of
eight among 24 independent fair inputs. Start with positions j and
j+1 (A), shift one forward at 385 (B), then branch at 1,025.

- **Return** goes back to A.
- **Novel** moves one more position forward (C). This shares one
  B input just as Return does. C shares none with A.
- **Stay** continues B without another switch.

No cue. Only feedback applies the switch. Use the same fair inputs
and 256-scene open probe per layout. Relabel probes in the evaluator.
Keep the 128-scene first cutoff to four senders, then C69 protection
and ordinary competition. Make exactly two checks per prediction.

## Local events and four methods

Alarm on the first failed prediction by a leader with at least 32
observations, all four patterns seen and a consistent two-input rule.
Save its pair index and, in arms with a parent, its ballot before
that failure. On the first subsequent failure of a trusted leader
with a different pair index raise a second alarm. Clear sender
evidence on each alarm while counters remain, counting the current
report once. No scheduled alarms. Each receiver can do this sequence
only once. Never consult a switch time, probe, sender role or task.

- **Reset** uses ordinary challengers throughout. Store only the old
  index needed to distinguish the next broken leader.
- **Probe** replaces the next four challenger checks after alarm two
  with the saved pair, voting from its frozen table even for senders
  outside the current four. The active leader still predicts and
  learns. Log agreement before any update. Ignore the result.
- **Addresses** uses the same four checks. If all four match,
  reinstate the saved input IDs after the fourth feedback. Start
  their ballot empty. This control uses saved votes for acceptance.
- **Recall** applies the same acceptance rule at the same time.
  Reinstate the saved pair with its archived vote counts, age and
  priority information.

For the latter two methods select the union of the saved and
second broken pairs, filling any spare places from current inputs
by ID. Keep histories for surviving pairs except the reinstated
one. Clear entrants and evictions. Recompute the ordinary leader,
without forcing any vote. If a revision coincides, apply it after
this step. Never train on the four checks of the frozen parent.
On Novel the two truth tables disagree half the time, so four
matches by chance have probability 1/16 on independent scenes.
Charge reads even when the archived pair is also active. Track
peak state, extra memory, missed challengers, sorts, calls and CPU.

## Decisions

Primary measure is actual live errors on the first 32 predictions
after the second branch across all receivers, including missed
alarms and rejections. Also score the first eight, first 128, all
512, strict common votes, fallback effects, paired corrections and
losses, delay, old rule use and final frozen errors and exact
leaders. Split out receivers that could recall and compare
eligibility with proven ability. Report successful and false
acceptances and their costs. Count how often the parent actually
predicts after re-entry and how quickly the new rule takes over.

1. Require Recall to beat Reset and Probe on Return in the first
   32 and across all 512 in each block with no fewer exact final
   leaders. Require fewer first-32 errors than Addresses in each
   block to credit the saved votes beyond addresses.
2. For a recommendation require fewer total live errors on equally
   weighted Return and Novel branches than Reset in each block.
   Require no more than one fewer final exact leader on Novel
   per block, Stay identical to Reset, and at most one false
   acceptance per eight completed Novel checks across both blocks
   (four checks form one decision). A failed safety criterion
   limits the claim to a measured return benefit.
3. Stop for drift before the new revision at 1,024, disagreement
   with independent replay or a failed repeat. CPU only, no
   threshold tuning, extra draws or closed probes. Reproduce
   evidence, summary and viewer byte for byte.
