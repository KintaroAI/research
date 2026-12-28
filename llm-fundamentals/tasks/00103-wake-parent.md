# F00115 · Can one saved learner resume practice without erasing the new skill?

**28 December 2026** · [Report](../00115-wake-parent/README.md) · [F113 plan](00101-protect-return.md)

F113 always updates the same learner. Its Plain runs have no alarms.
The first altered runs show alarm checkpoints at 302 and 303. Their
learning outcomes and the later offset are pending at design time.
[F89](../00089-parent-returns/README.md) found an advantage to
letting a parent learn on its wins on short returns. Will one saved
branch suffice for two long skills if each can claim a training
example after observing the full outcome?

## Keep participation separate from practice

Use F113 Recent in both orders of seed 2701. Reuse history through
the first alarm, including the update on that observation. At the
alarm keep the saved weights, AdamW moments and clock from the most
recent 64-update checkpoint and the moving learner with its own
optimizer. Continue with two copies and no replay through observation
32,768. No world ID, time of change, spelling label, test answer
or second alarm tells us who learns.

Before updating, predict all 128 observed characters with both
copies. Assign on total pre-update loss, preferring moving on a
tie. Use the same optimizer, clipping, learning rate and batch of
one passage as F113. Use real preceding characters throughout.

- **Winner** updates the winning copy once. Either can learn.
- **Skip** updates moving on its wins. If saved wins, skip.
- **Always** reuses F113 Recent. Update moving even when saved
  wins. This matches Winner's update budget.
- **None** replays Always with no saved participant. **Store**
  uses F113’s permanent first backup as a return control.

Include both unchanged Plain runs without new training if their
alarms remain silent. Reconstruct the four altered streams with
the same Early and Late offsets and the archived input hashes.
Record a detection failure if an alarm falls outside the exchange.
Never insert a supplied start in its place.

## Serve with identical rules

Pick the eligible original with the smallest loss on the 32 prefix
targets using F113 Table 25. Following F112, assign equal mass to
that original and to each available learner. After predicting each
character, multiply each mass by its likelihood of the observation
and normalize. Start fresh on each suffix. The mixture over three
pays at most log₂(3) bits per 96 observed targets over its best
participant on that excerpt. Verify this bound. Relative to the
eligible original the old-skill ceiling follows by construction.

Also apply F113’s two-bit gate on identical forecasts. Reproduce
its scores for Always, None and Store. Compare individual copies,
assignment counts, the first and last 64 decisions in each phase,
live losses, the old and new probes before, in the middle and at
the end. Use the probes only for measurement. Count updates,
participant forecasts and storage including optimizer moments.
Separate these costs from evaluation and offline logging.

## Decision before results

Require **Winner with the adaptive mixture** to pass all four
changed streams separately in bits per character and no alarms
on Plain. Use F113's old tests and the same H, Hio spelling pairs.
Vary only the update rule in the main comparison.

1. At the middle test gain at least 0.03 on Hio relative to opening.
   Match Always on middle Hio and during the exchange within +0.03.
   Preserve H at the middle and end within +0.03 of opening.
2. Keep Hio within +0.03 of its own middle score at the end. Also
   stay within +0.03 of Always's middle Hio at the end. On H at the
   end require within +0.03 of Always's final H. Require each of
   the six old probes within +0.03 of the original at both endpoints.
   Report damage to each individual copy.
3. Stay within +0.03 of Store for the first 64 ordinary return
   passages and of Always across the return. Call the protection
   useful only if Always loses over 0.03 of its own middle Hio by
   the end and Winner beats it by over 0.03 there. Recommend waking
   the saved learner over skipping only if Winner also beats Skip
   by at least 0.01 across the ordinary return in every changed run.

Two orders, related streams with offsets 32 apart, one seed, one
exchange. The exam stays closed. Stop for bad hashes or alarms,
overlap, nonfinite forecasts, mutated protected weights, divergent
replays under identical choices, incorrect costs or failed verification.
Rebuild choices and losses independently. Repeat both orders
starting from the reproduced F113.
