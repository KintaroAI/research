# 00020 · Can a fast local warning protect a slow truth table?

**2026-12-27** · [Column 29](../00029-error-reserve/README.md)

[Column 25](../00025-noisy-feedback/README.md) found an uncomfortable trade.
Immediate abandoned a convincing shortcut in one to four clean scenes,
but one bad feedback bit could erase a useful receiver. Votes preserved
its rules but needed 57 to 153 updates to recover. Can a contradiction
lower a receiver's priority long before it justifies erasing the receiver?

## One change to Votes

Keep each receiver's four lifetime pairs of zero and one counts. Use
strict majorities for its four entries. A missing or tied patch uses
the direction's fallback vote. Let m be the fewest contradictions over
the ten Boolean functions that depend on both inputs and n the total
local observations. Retire permanently only when m reaches
`3 + floor(n / 32)`, exactly as before. Compare **Votes** to **Reserve**.

For Reserve add one signed integer per receiver. Start at zero. After
each of its own observations do the following.

    If m increased, subtract 16. Otherwise add 1.
    Clamp the result to the interval [−16, 16].

The minimum can only stay constant or increase by one. Call a live
receiver ready at zero or above. A negative balance lowers its
priority temporarily. It still learns whenever queried. It can recover
in at most 16 more consistent observations. Idle receivers keep their
balance. The choice of 16 allows one isolated contradiction after 16
clean observations but flags a second within the next 16 observations.
That is a local timescale chosen with the earlier 1% noise rate and
the 32-update recovery goal in mind. The warning measures new conflicts
with the rule class, independently of whether a guessed bit happened to
match. No new labels, event history or time since the world changed.

Use readiness as the first criterion wherever Votes already ranks
surviving receivers. For a spatial leader use readiness, filled patch
count, observation count, then reverse lexical order. For the cue use
the number of directions with a ready receiver, the number with a ready
complete two-input table, then the original Votes counts of viable and
complete directions, then reverse lexical order. If all are flagged the
original priority resolves the competition. Warning flags never hide
a surviving receiver from the final checks or excuse missing data.

Keep the [Column 24](../dev/sparse_discovery.py) rotation intact including
flagged challengers. Each scene the leader and one rotating challenger
query their active direction. Each can send up to four two-bit messages,
the leading pair and up to three least-observed viable alternatives.
Do not reserve priority turns or repeat trials for favored cues. At most
eight messages across 225 possible cue and pair choices. The sole external
feedback is one correctness bit after the deployed binary prediction.
Only queried pairs learn. No validation labels, replay, hidden data,
change-point signal, manual freeze or explicit task identifiers.

## Paired streams

Use exactly the prior scenes and corruptions on seeds 0 and 1. A scene
contains six ordered markers with gaps and six independent fair bits.
A before B calls for AND of 1 and 2, otherwise NAND of 3 and 4. Repeat
with an independent hidden bit replacing input 2 in the target. Flip
either zero or 18 feedback bits, with the 18 selected by
`Random(25000 + seed).sample(range(1, 1793), 18)`. Match the masks in
every comparison. Reproduce Votes and its recorded observations against
the archived Column 25 results. Immediate is the earlier reference only.

Measure true errors before learning, total and final 512, message costs,
cue switches, warnings, restorations, lost true pairs, time to eliminate
all other cues and stable selection. Record the shift leader and both
A/B spatial choices. Compare time to first change from the shift cue,
first A/B prediction and stable structure. Record the active scores
around the shift and inspect any delay between warning and action.

Stable means the first completed update from which A/B and the correct
complete visible tables stay selected, with no surviving receiver on
any hidden direction. Report recovery as stable minus 1,280, floored at
zero. A missing recovery misses the deadline. Run the same clean exhaustive
checks after 128, 512, 1,280, 1,288, 1,312, 1,408 and 1,792 updates, each
covering all 720 orders at longer gaps, all 64 visible rows and both
hidden values where applicable. No result feeds back into training.

## Decision

At both gates require Reserve to keep both true pairs when visible and
the intact pair in the hidden case. The only viable cue at the end must
be A/B with exactly the correct pairs, 100% accuracy on each visible
direction, zero surviving receivers and 75% accuracy on the impossible
direction. Require the communication limits and no more than 53 extra
true mistakes per 1,792 scenes against Votes in any comparison.

1. **Ordinary.** E/F agrees with A/B with probability 7/8 for 1,280
   scenes, then the last 512 use uniform orders. Require all eight
   comparisons above and zero true mistakes on every visible final
   stretch, including noisy feedback. Stop if any requirement fails.
2. **Perfect shortcut.** Only after the ordinary gate passes, repeat
   the eight comparisons with perfect agreement until the same shift.
   Require stable selection by **32 updates** after the shift on every
   run, including noise and hidden cases. Require strictly fewer final
   512 mistakes in aggregate at each feedback dose, four equally
   weighted cases per dose. For visible runs require no cue switches
   during the last 64 scenes before the shift. Count a faster escape
   only when both learners start the shift on E/F and Reserve actually
   settles earlier. Require at least one such matched escape per dose
   with visible inputs. Treat an earlier A/B start separately.

Keep negative results, no retuning or extra streams. Use CPU only,
repeat, independently verify rankings, messages, scores and decisions,
and archive the evidence, checksums and interactive viewer.
