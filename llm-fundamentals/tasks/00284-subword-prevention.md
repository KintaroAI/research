# F296 · Can recursive training protect previously readable words?

[F292](../00292-subword-integrity/README.md) found 810 lost frequent
IDs in the Mean reader, even though [F263](../00263-subword-recursion/README.md)
recovered 98.28% of tokens from 64-ID roots. Compare two independent
preventive changes. Use one seed on the original 4090. Keep the closed
exam sealed.

## Matched training

The unprotected reference is the original F263 Mean checkpoint.
Rescore it and F259 Mean on this card. Start both new fits independently
from the same F259 Mean weights and identical new F263 level and query
parameters. Use the F263 code, seed 2631, all 30,000 starts × 32 blocks
of 64 IDs, the archived learning rates and original optimizer settings.
Use BF16 Flash attention and FP16 on every message edge.

* **Uniform** is primary. For each training block sample one position
  uniformly in 0–63 and replace it with an independent uniform ID in
  0–9,999. Draw all positions first, then all replacement IDs, with
  NumPy default_rng seed 2961. Keep coincidental matches. The altered
  block is both the source and the target. This uses the same number
  of forward and backward passes. One slot in 64 trades natural text
  for practice copying an arbitrary ID. All weights can change.
* **Freeze** uses the exact original text. Zero the first 10,000 rows
  of the tied input and output table gradient before global clipping.
  The table has no weight decay. Verify that the text rows and their
  moments never move at checks. Keep every other parameter trainable.
  The clipping scale can change.

Keep the full F263 objective. Average the four text cross-entropies
from eight, 16, 32 and 64 IDs and add half the mean child cosine
distance. Check clean and whole-donor validation at 0, 500, 2k, 5k,
10k, 20k and 30k. Use the F263 stop at 10k if both 5k and 10k are
below 80% at eight, or both have less than a ten-point intact advantage
at 16. Score a stopped arm at its endpoint and mark it unsuccessful.
No checkpoint selection. Report exact input exposure counts, actual
changes, loss components and timing. No report labels determine
sampling, masking, updates or stopping.

## Tests

1. Reproduce F292's four carrier strings with all 10,000 IDs at every
   position. Each ID has 32 trials. A loss means at least 24 correct
   as a F259 leaf and zero after recursive training. Use the same
   5,281 primary IDs with at least 1,000 training occurrences excluding
   the 16 original space-prefixed actor names. Give counts of prevented,
   persistent and new losses versus unprotected F263. Include all
   frequency bands and unchanged or never-trained IDs separately.
2. Open the F292 first occurrences from the real 256-ID blocks of the
   F257 open report, using every available depth up to 64. Include all
   7,808 represented IDs, the 5,239 primary markers, and separate
   diagnostics for all 19 space-prefixed and three plain Kate examples.
   Distinguish recovery on re-encoded text from compatibility with old
   memory. For the latter, send serialized F259 leaf packets unchanged
   to every terminal reader and report natural first-marker accuracy.
3. Rescore the F263 report of 2,048 × 64 natural IDs with the original
   full-byte decoder. Include token accuracy, exact blocks, bits and
   both-slot plus single-slot donors at each level. Compare losses
   and gains on common text. These positions can overlap the F292
   natural panel. Show examples of substitutions, rescues and damage.

## Decision

Uniform passes only if it completes training and clears every gate.

* At most one fifth as many primary losses as same-card unprotected
  F263. Count all losses, including newly damaged IDs.
* At least 95% correct on primary natural first occurrences from eight.
* On the actual F263 report at 64, lose at most one percentage point
  of token accuracy and ten points of exact passage recovery.
* Beat the whole-message donor by at least 30 percentage points at
  each starting depth.

Use integer counts. Report all measures for Freeze under the same
thresholds without substituting it for Uniform. Protection of an
eight-ID leaf does not establish recovery at every higher level.
This is a single-seed test of copying and reader compatibility on
open data. The uniform intervention changes frequency, context and
exposure to unnatural text together.

## Admission and verification

Require identical F263 starts, rates, initialization and validation
at step zero. Test the actual altered batches, intact targets, ordered
edges, FP16 round trips and donor readout. Check gradients on separate
disposable models. Probe graph capture, zero-rate and positive-rate
updates, text and non-text changes and fresh moments before any fit.
Every actual fit starts with new weights, gradients and optimizer state.

Require exact same-card F263 report choices and packet bytes. Compare
4090 vs F292's 3090 on F259 and F263 markers and natural cases.
Require at least 90% choice and 98% correctness agreement on inserted
markers and natural leaves, 90% choice and 95% correctness agreement
on natural roots, and no more than 40 IDs difference from the F292
primary loss count. Record differences. Require source-free decode,
fresh-load replay with identical choices and message hashes, costs
within 1e−5 bits, and independent CPU checks of schedules, exposure,
counts and thresholds. Stop on nonfinite values, failed gates,
verification errors or any command exceeding 105 minutes.
