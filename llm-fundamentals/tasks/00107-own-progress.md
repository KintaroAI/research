# F00119 · Can improving on new text tell a learner when to split?

**28 December 2026** · [Report](../00119-own-progress/README.md) · [Backup](00101-protect-return.md) · [Which copy learns](00103-wake-parent.md)

F113 detected the i/o exchange that four protected readers already
knew. A temporary backup also worked there. The first F115 Winner
runs assigned all post-alarm exchange passages to one learner and
all returns to the other. F115 confirmations and F118's unfamiliar
change alarms are pending. Can **one** practicing learner and a
periodic copy protect each other without needing any previously
trained readers to sense or predict the change?

## Two unfamiliar changes

Reuse F113's SG and GS seed 2701 after 32,768 ordinary H passages
from F111 Most. Use the last 32,768 without replay, with separate
Early and Late changes after 276 and 308 passages for 16,384,
then return unannounced to H. Reuse the 512 open H test excerpts
paired with their changed counterparts and all six older probes.
Reproduce Trial's silence on all 32,768 Plain observations in
both orders using the archived F113 controls. No closed tests.

- **rs** exchanges r and s. These models learned the i/o exchange
  on other text, never this particular exchange.
- **Reverse** reverses letters within each word of each entire
  normalized story before extracting the same excerpt. Only the
  source may transform data. A supplied one-letter translation
  cannot reverse words. The task also changes many more letters.

Check F109 source offsets and 48-character train/test separation
including each rendering. All transformations affect both observed
inputs and targets. Keep the true context before each prediction.

## One backup slot

Start with the inherited moving weights and optimizer. Every 64
passages, including at zero, keep a temporary copy with its own
clock and moments. Compare it with moving on the **last 32**
passages of the block, forecasting the suffix of 96 targets after
the initial 32 with both. Moving learns after every forecast. If
its mean saving over the temporary copy exceeds 0.03 bits per
character, keep this copy at the end of that block. Stop taking
snapshots. A decision first affects the next passage. This rule
uses no original bank, statistics before monitoring, change hint,
test answer or second alarm. It senses learning progress, which
might occur even without harmful forgetting.

Compare on identical real examples and score before learning.

- **None** keeps learning on every passage, no backup.
- **Store** makes the initial copy permanently available.
- **Always** activates the temporary copy on that first signal,
  leaving all updates to moving. These three reuse one trajectory.
- **Winner** serves exactly like Always. Following activation,
  whichever learner predicted the full 128 targets with less
  total loss learns once from this passage. Moving wins ties. Use
  F115's inherited optimizer, clipping and rate throughout.

With no alarm, keep the None path and count a miss. If a signal
arrives outside the exchange, count a timing failure, report it
and stop that case before allocating a second training run.

## Separate protection by copies from protection by originals

Primary deployment uses moving alone when there is no saved copy
and an equal mixture of the two learners otherwise. On every
suffix update probabilities with the likelihood of each character
only after predicting it. Reset probabilities each passage.
In a separate readout add F115's best invited frozen original to
the mixture at equal starting odds. Reuse identical learner paths.
Show every component and the older losses even when they fail.
Count predicted targets with reusable prefixes, including temporary
checks, optimizer updates, persistent and peak parameter storage
and copies. Price offline evaluation separately from deployment.

Require every changed stream in both orders separately. Loss
differences below are in bits per character. Report each failure.

1. Timely decisions require no Plain triggers and detection within
   128 passages, allowing a complete new block after a partial one.
   Record how many changed updates each backup already received.
2. For the **primary Winner** require opening to middle gain of
   at least 0.03 on the changed probes. Keep H at middle and end
   within +0.03 of opening, changed final within +0.03 of middle,
   and within +0.03 of Always on middle changed, final H, the
   live changed phase and entire ordinary return. For the first
   64 returning passages require within +0.03 of Store.
3. Credit protection on H only if None loses over 0.03 at middle
   and Winner beats it by over 0.03 there. Credit the training
   decision only if Always loses over 0.03 of its middle changed
   skill by the end and Winner beats Always there by over 0.03.
   Report specialization by full-passage wins, including the first
   and last 64 of each phase. No minimum assignment purity.
4. For the secondary readout also test whether both endpoints
   stay within +0.03 of the invited original on every older test.
   With equal initial odds this ceiling follows from the likelihood
   bound. Never credit this test to learned protection by the pair.

The two offsets largely share stories and the orders share one seed.
Stop for nonfinite scores, overlap, mismatched histories, clocks,
states or failed verification. Repeat from the reproduced F109,
F111 and F113 data. Rebuild decisions, losses and costs on CPU.

### Preflight amendment before forecasts

F118's source check found eleven shared 48-byte windows after
word reversal. Reversing a complete word can bring letters from
outside the original 129-byte slice into a match. Omit affected
H probe indices 61, 164, 214, 238, 344 and 374 (zero-based) for
every rendering and both orders. Use the same 506 H pairs in each
case. Keep the training streams untouched. Verify all remaining
probes against original and transformed practice. This amendment
precedes F119 training and evaluation.
