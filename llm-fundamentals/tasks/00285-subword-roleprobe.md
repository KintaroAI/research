# F297 · Do frozen search keys retain handoff roles?

In [F285](../00285-subword-handoff/README.md), the F284 Synopsis key
scored 80.44% on object foils and 49.87% on role reversals. This probe
asks whether a **supervised compatibility score** can recover the
direction of a handoff between two people whose names were absent
during fitting. It uses only the two keys at test time. It neither
predicts an unseen name as a class nor supplies the candidate names to
a classifier. A positive result demonstrates accessibility under this
supervision. A negative result leaves other readouts open.

## Fit elsewhere

Use F285's two query templates, two passage templates, background and
16 actors. Exclude every original actor pair, leaving 112 unordered
pairs. Use eight new single-ID nouns, book, ball, pen, stick, shoe,
cake, sock and key. Cross each pair with each noun, both directions
and both mention orders. Use query Q (16 IDs), passage P (64 IDs,
event in slot 1 or 3 only), and the corresponding event E (16 IDs,
including its actual leading-space variant). Retain each unique
string once. Fit separately per field. No pair of episodes is needed
to index a new key.

A CPU tokenizer census gave 3,584 Q, 7,168 P and 7,168 E rows. None
matched any archived F285 query, repeated-noun query, passage or event.
Verify all surfaces independently, especially that role reversals
have identical bags of IDs and that each grammar is balanced. The
fit and evaluation nouns are disjoint. Familiarity from the original
language training is allowed.

Use eight **actor-held-out** folds. In each fold, eliminate every fit
row containing either member of one F285 actor pair, leaving 84 fit
pairs and 2,688 Q, 5,376 P and 5,376 E rows. Evaluate only that pair's
192 original F285 episodes. Combine all eight disjoint outputs. A
separate diagnostic fits all 112 pairs and therefore knows the name
inventory. Keep it separate even if much stronger. Never fit on the
F285 evaluation keys, scores, permutations or labels. Do not fit
centers or scales on test rows. No model selection.

Generate the new fit keys once with frozen F285 writers on the 4090.
Use F258, F263, and all the F283 projections, F284 projections and
F284 unprojected roots (Next, Synopsis, Shift). Reuse the verified
F285 test keys byte for byte. All readout fitting is CPU float64.

## Two scores from shared geometry

For each field separately, center by the fitting mean and divide by
the fitting root mean squared vector length after centering. Call the
result X with n rows and d coordinates. Set

    R = XᵀX / n + (0.01 / d) I.

For each of the m fitting pairs use a consistent but arbitrary orientation,
the earlier actor in F285's fixed list. Form one contrast vector per pair
as half the difference of the two conditional means. D contrasts who
**gave** the object. M contrasts who was **mentioned first**. In both
cases the positive side has the earlier actor in that role. Average
over all grammar, noun and position variants within each side. Let
D and M have these vectors as columns.

For a query key x and passage key y after the respective transforms,

    linear(x, y) = (x Rq⁻¹ Dq) · (y Rp⁻¹ Dp) / m
    mention(x, y) = (x Rq⁻¹ Mq) · (y Rp⁻¹ Mp) / m

These are dot products of linear readouts, bilinear in the key pair.
Equivalently, fit one compatibility matrix from paired contrasts.
Changing the arbitrary orientation of any fit pair on both sides
cancels exactly. Neither a test actor nor a test pair has a fitted
coordinate. No dictionary or actor inventory enters the score.

For a modest nonlinear probe let v be +1 for giver-first grammar
and −1 for recipient-first. Fit a ridge prediction of polarity per field
using b = R⁻¹ Xᵀv / n. Multiply two **predictions**, without supplying the
test grammar, signs or raw words.

    factored(x, y) = mention(x, y) (x bq) (y bp)

Each side is quadratic in its centered input. The decomposition into
mention and polarity is given explicitly. Check polarity accuracy
separately. Also score mention with the true polarities as an oracle
diagnostic to distinguish actor alignment from grammar errors.

## Evaluation and controls

* Primary comparison is F284 Synopsis projected, actor-held-out,
  **factored**, Q against the full P. Run every probe also on Q against
  E, and transfer the E readout to P using E's own fitting mean, scale
  and coefficients. The transfer readout has never fit a 64-ID key.
  Compare positions 1 and 3 to withheld 2 and 4. These are familiar
  verb templates. This design cannot establish novel syntax transfer.
* Rank the two F285 candidates with the same object and opposite
  transfers. Preserve original permutations, both directions, all
  1,536 episodes and the same 1e−9 tie rule. This yields 12,288
  decisions with reuse per condition. Do not jointly solve a gallery.
  Record signed pair margins and credit, and summarize directions,
  grammar cells, matched and reversed mention order, actor pair, noun
  row and slot. Compare to the original centered cosine on the very
  same keys. Object retrieval is outside this probe.
* Include the learned mention-only score. Exact first-actor matching
  must score 100% on one mention stratum and zero on the other,
  averaging 50%. An ID bag must tie. The raw transfer parser must
  score 100% and flipping one side must score zero. Reversing one
  predicted polarity side must complement factored credit with
  ties. Replicate F285's role-only cosine choices.
* For eight damaged fits per field, reverse both giver and polarity
  labels on four of eight fit nouns within each actor pair, independently
  by field and pair. Use NumPy default_rng(2971) to take the first four
  entries of an eight-noun permutation for each replicate, field Q/P/E
  and lexicographically ordered pair, in that nesting order. Reuse the
  schedule across readers, restricting it by fold. Hold each reversal
  constant across both mention orders, both directions and all positions.
  Counts stay balanced and the mention task stays intact. Report both
  the mean and strongest shuffled result for each readout.
* Validate the entire fit and scoring procedure on a small artificial
  two-coordinate code per actor, evenly spaced on a circle. If a key
  gives the difference of mention coordinates and a separate polarity,
  the factored probe must solve held actors and the direct probe must
  tie. Append the signed giver difference and the direct probe must
  solve it too. A symmetric actor sum with polarity must tie. Check
  that swapping both sides' orientation convention and permuting test
  galleries preserve the answers.

## Decision and limits

The primary readout passes if role credit is at least 60%, with lower
95% panel-composition bound above 50% and a positive paired lower
bound over raw cosine. Both directions, both mention strata and the
withheld slots pooled must each exceed 50%. Require five percentage
points over the strongest of the eight corresponding damaged fits.
Keep the same diagnostics for linear without changing the primary.
Report the difference from Shift and F263. No claim about benefits of
matched training without a positive paired lower bound against Shift.

Reuse F285's 5,000 draws with seed 2851 over whole noun rows and
actor pairs, crossing their resampled multiplicities. Hold the fitted
readouts fixed. These intervals describe sensitivity to the panel,
without treating repeated decisions as independent. The task is one
templated relationship. A successful score might use position and
verb cues. It says nothing about spontaneous binding, open-ended
language understanding, or decoding a name unseen by a classifier.

Check source and plan digests, frozen writer replay, eligibility,
rank controls, fit-only transforms and all folds before actual
scoring. Save fit strings, labels, packet bytes, readout coefficients
or hashes, damaged-fit schedules and directional decisions. Require
fresh-process reproduction and independent CPU verification of the
fit equations, role decisions, controls and verdict. Stop on nonfinite
values, setup or replay disagreement or a command over 40 minutes.
Keep the closed exam sealed.
