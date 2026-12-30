# F316 · Does more copying practice improve handoff matching?

[F302](../00302-subword-roletransfer/README.md) found that one random
replacement per 64 training IDs made the giver, recipient and object
readable in 1,073 of 3,072 passages. Ordinary matching from regenerated
children stayed at 67.90%, near the original 68.46%. Test whether more
practice helps **both** outcomes on those same scripted handoffs.

## Matched endpoints

Compare the [F314](../00314-subword-dose/README.md) **Four** writer
(primary) and Eight (secondary) separately with the verified F302
**Uniform** writer from [F296](../00296-subword-prevention/README.md).
Keep all three frozen on the same 4090. Use their terminal weights
regardless of their vocabulary scores. No writer training, checkpoint
selection or new readout search. Keep the closed exam sealed.

Follow [F302's protocol](../tasks/00290-subword-roletransfer.md)
and unchanged implementation throughout. Keep all 768 queries,
3,072 passages and 1,536 isolated event strings from F285. Reuse
the 17,920 F297 fit strings, eight held-actor folds and their eight
balanced damaged controls. Fit the same supervised ridge readouts in
each writer's coordinates, with fit-only centering, RMS scale and
regularization 0.01/d. Each fold excludes both tested actors and all
test nouns from fitting. Passage fits see positions 1 and 3 only.
The writers may already know the words. These are familiar templates.

## Outcomes

* **Arguments** counts all 3,072 distinct passages, including invalid
  decodes. Open the single 1,024-byte root. Parse at the known event
  position for measurement only. Require a valid verb and preposition,
  both ordered roles and the correct object. Report repairs and new
  errors, roles without the noun, slot and syntax scores, event and
  token recovery, and the 32 synthetic insertions per name.
* **Expanded** uses one query root and four children regenerated from
  one passage root. Sum the four F302 compatibility scores without
  the event position. Choose between the two transfer directions
  separately from each side. Score all 12,288 choices from 1,536
  galleries, including repeated texts and half credit on ties within
  1e−9. No decoded labels or extra query enter this decision.
* Keep all F302 diagnostics, including joint correct selection and
  readable destination versus uniform selection, direct and isolated
  scores, transfer, retyping, true children (4,096 bytes), supplied
  location, unchanged F263 readouts and the original F300 absolute
  screen. Report the two-query assignment separately. Its promise of
  one-to-one matching is extra information. None can rescue a failed
  ordinary comparison.

## Decision

Use F302's 5,000 paired resamples of entire noun rows crossed with
entire actor pairs, seed 2851. Keep all grammars and locations and
hold the fits fixed. Show both directions, each location, positions
2 and 4 pooled, mention order and actor splits. Compare each arm
to **Uniform** using the identical gallery rows.

1. Require a gain **over 10 percentage points** in readable passage
   arguments, at least 308 net repairs.
2. Require a gain **over 5 points** on ordinary Expanded. Both
   directions, both mention orders and pooled held positions must
   each exceed 50%. Beat the best corresponding damaged fit by at
   least five points.
3. Require positive paired 95% lower bounds on both gains. If the
   point screens pass but either lower bound fails, classify the arm
   as inconclusive. A missed point screen is negative. An arm stopped
   before 30,000 steps is descriptive and inconclusive.

Four alone decides the primary result. The strict gain thresholds
agree with F302's inclusive checks on this panel because 10% of
3,072 and 5% of 24,576 half-votes are both nonintegers. Report
partial effects separately. One shared training start and reused
open cases limit inference. Additional substitutions also remove
ordinary context. These tests cannot identify the mediator of a
change or demonstrate general comprehension.

## Checks before scoring and verification

Bind the F302 and F314 records and shared sources. Keep the original
32-row packet calls, BF16 Flash and ordered FP16 edges. Refit F263
legacy probes from the F297 fit archive and verify their fingerprints.
Recreate **Uniform** and require its F302 fit packets, held readouts,
test and child bytes, margins, votes, parsed fields and summary
exactly. Check reversal, synthetic ranking, damaged parses, donor
delivery after source erasure, assignment, eligibility and gate
boundaries before testing the two new writers.

Save the new physical packets, fit hashes, field flags, margins and
votes. Require a fresh-process replay and independent CPU recount
using F302's dual projection and literal parser, including the
Uniform control, paired changes and both decisions. Block on failed
checks, nonfinite results, archive changes or commands over 40 minutes.
