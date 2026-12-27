# 00027 · A single unfamiliar excerpt per update

**2026-12-27** · [F00040](../00040-short-returns/README.md)

After testing long visits on repeated, homogeneous batches in F00037–39, first
stress the learner as a whole. Can online learning improve over simply keeping
both predictors fixed on fresh text? This changes observation size, visit length
and material together. It cannot identify which of these explains a difference
from F00039.

## Data and order

Take 1,024 disjoint rows of 129 normalized bytes each from the unused training-side
suffix of Shakespeare and from the GPT-4 rows in data03 entries 5,000 to 9,999.
Keep a further 256-row test per source, with a 16-row gap for Shakespeare and
entries 10,000 to 14,999 for stories. Verify exact digests, unique 128-byte
substrings internally, and no 128-byte matches between any new split and any
other or the six F00033 train and probe strings. These are new to this lineage.
No claim of novel vocabulary or unseen authors.

Shuffle within each source once with NumPy default_rng 2740 for S and 2741 for G.
From both original F00034 and F00036 endpoints, show the stored skill first,
then the other, alternating every 64 updates. Each skill returns 16 times.
One context byte and 128 next-byte targets per update. No repetition or replay.
The prediction filter continues across all boundaries, using past bytes only.

## Comparisons

* **Winner** uses F00039's rules, including 0.0001 on the returning model
  and 0.001 on the live one. Select only after observing the whole row.
* **Random** makes the same number of forecasts and updates. Allocate one
  update by an independent balanced permutation of 1,024 zeros and 1,024 ones
  using NumPy default_rng 2742. Both optimizers have the same settings as Winner.
* **Frozen** always mixes predictions by the same evidence but takes no updates.

No ID, visit duration, switch signal or probe enters the learner. Compare scores
before training on each observation, first-eight costs, timing, wrong-branch
updates and changes inside and between visits. Separate predictions from update
selection. Evaluate the two old and two fresh probes before and after training.

## Decision

Require each starting order to gain at least 0.03 bits per byte over Random,
strictly improve over Frozen in aggregate, and cost at most 0.03 against Frozen
on every separate old and new endpoint. Stop the remainder of a training arm
at 512 if it loses 0.25 BPB or more to Frozen on **both** sources, or immediately
for nonfinite loss or data mismatch. Do not extrapolate. A win over Random alone
shows interference avoidance. A loss to Frozen is a reason to isolate learning
rate or gate updates rather than assume more model capacity is needed.
