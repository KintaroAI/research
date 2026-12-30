# F321 · Does arbitrary-symbol practice work on a second training run?

[F314](../00314-subword-dose/README.md) found 1,843 of 2,048
complete 64-ID passages with eight uniform replacements versus
1,023 with zero. This was a selected result on a frequently reused
panel. Check a second paired initialization and a different set
of offsets. No model or endpoint selection. Keep the closed exam
sealed. Never tune on this confirmation.

## Paired training

Use the same qualified [F259 Mean](../00259-subword-slots/README.md)
leaf checkpoint and original 4090. Construct a Mean tree with
PyTorch seed 3211, then load the old weights exactly as in F263.
Only the three new level and four child query rows differ at
initialization. Both arms must start identically. Draw training
starts using NumPy default_rng 3212, 30,000 rows of 32 offsets
with replacement from zero through train length minus 64 inclusive.
Use the original rates, tree objective, AdamW, BF16 compute,
FP16 messages, logging and 10k stop of F263.

* **Plain** always uses the original training text.
* **Random** replaces eight distinct positions per block with
  uniform draws from all 10,000 IDs. Use the altered inputs as
  targets too. With default_rng 3213 draw 960,000 rows of eight
  positions sampled uniformly without replacement. For columns
  j = 0,...,7 sample one integer in [j,64) for each row in order,
  then swap that column with column j of a fresh 0–63 array per
  row. After the eight iterations take columns 0–7 in order.
  With the same generator then draw a 960,000 by 8 integer matrix
  in [0,10000) in row-major order. Keep coincidental matches.

Use the same altered positions and replacements in the independent
audit. Save the original start and rate matrices with both traces
and evidence of the exact prepared rows. No change at inference.

## New offsets in the open report

Take 64 IDs starting at 768i+384 for i = 0,...,2047. These
positions are disjoint from the original F263 report and the
first 256 positions of each such block. Require all 2,048 rows
distinct and zero identical rows in the original F263 panel.
The parent stories and shorter strings can still be familiar.
No claim these positions are unseen by every earlier probe or
that the full passages are absent from training.

After training, read this same panel with the archived F263 Mean
and F314 Eight too. Give all four the usual F263 whole-message
and slot interventions and physical replay checks. Keep the two
earlier outcomes descriptive. Reproduce original choices on the
old offsets before allowing new training. No closed data.

## Decision

The primary is the **new** Random minus Plain whole-passage
recovery, including all 2,048 examples. Require both to finish,
a gain of at least 20 percentage points, positive lower 95%
bound and at least 75% exact for Random. Also require a positive
lower bound on token improvement and at least 30 points over
whole donors at every depth in Random. Use 5,000 paired report-row
bootstrap draws from default_rng 3214, int32 shape (5000,2048).
Include both paired comparisons, repairs and damage and complete
donor results. These intervals reflect sampled rows, not variation
between independent runs. A stopped arm is inconclusive.

Require a fresh optimizer, zero and positive rate controls on
disposable models, untouched old weights at initialization, matching
input bytes, altered targets, donor damage and same-device replay.
Store checkpoints and packet traces. Independently verify the
training rows, updates, packet outputs, paired scores and decision
on CPU. Stop on mismatches, nonfinite results or any command over
45 minutes. One additional paired seed still shares the entire
F259 pretraining, tokenizer and corpus.
