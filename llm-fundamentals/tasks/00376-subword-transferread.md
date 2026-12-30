# F388 · Does predicting a hidden branch make its message useful to a new reader?

[F379](../00379-subword-arrange/README.md) reused the frozen student
from [F354](../00354-subword-relative/README.md) to order interrupted
pieces. [F384](../00384-subword-switchboard/README.md) studied
selecting the right reader. Here test the **writer** separately.
Do matched readers learn better from messages that practiced hidden
prediction? Can one reader learn both distances from the messages
themselves? Do not use the original search or forecast heads.

## Three writers on the same schedule

Freeze three continuations of F314 Eight. Bind the shared starting
tree and verify the fingerprints of the training inputs and learning
rates. The 8,192 updates took the same order of 64-ID clean passages
and changes to the eight random positions used for reconstruction.

* [Copy](../00327-subword-sibling/README.md) learns to restore
  the altered passages. **Sibling** also learns to predict the
  missing neighbor's slowly updated representation from the clean
  visible piece. Both have the same architecture.
* **Split** uses the stronger forecast recipe from F354, including
  separate previous and next predictions, a direction comparison
  and contrastive matching. This comparison measures the bundle.
  Only their identical writer architecture, with different weights,
  supplies features to the new reader.

## One balanced ordering test

Use the same 262,144 F379 windows of 112 training subwords.
For each block of 256 take 128 randomly selected starts as gap 16
as in F379. Use the middle 64 touching IDs from the remaining
128. Use NumPy PCG64 seed 3881 for that assignment. Each reader
gets the same FP16 messages from its frozen writer over four passes
in F379's order. Each 16-ID piece is encoded alone. Training uses
the generated order, and in one condition the generated gap class.
Give no positional metadata to the reader.

* **One** uses exactly F379's Link, 24 possible permutations.
* **Joint** uses the same hidden layer with two copies of the final
  projection, identical initially. Score all 48 combinations of
  distance and order. Use cross entropy on the correct combination.
  For ordering marginalize the two distances with log-sum-exp.
  Also predict the distance by summing over all orders. It has
  33,924 more trainable parameters and additional supervision.

Use F379's seed, batch size, optimizer, rates and final weights
after 4,096 steps. No tuning. Use one additional Joint with the Split
writer and teaching order replaced by independent F379 random
permutations, retaining correct distance labels. Score the five
F384 panels after freezing all readers. The primary test is the
equally weighted average on 3,840 stories each with both touching
and gap-16 pieces. Include 8,192 F379 stories at the two primary
placements as a secondary check of panel sensitivity. The two
samples differ in passage length and selection, including how
close fragments can be to the end of the story.

## Gates

For a useful writer effect, **Joint on Split** must improve average
exact order by at least five percentage points over Joint on Copy
and ten over its own random-order control. Limit loss on interrupted
pieces relative to Joint on Copy to two points. Require both paired
average lower 95% bounds positive and gap-specific lower bound
above −2 points. Check Sibling against Copy separately with the
same five-point and gap retention requirements. Also compare all
One variants and the Joint change for each writer.

For a separate deployment diagnostic require Joint on Split to
reach at least 50% touching, 15% gap-16 exact and 80% distance
accuracy on the main stories. Compare its average to F384's
untouched Split, Switch, Blend and known-distance baseline.
Passing the writer comparison alone cannot establish that this
is a good deployment policy. One seed and open reused text.

Use 5,000 paired draws by story as in F359. Call point misses
negative and bound-only misses inconclusive. Require at least
99% exact 16-ID messages for each writer on both primary
placements. Check the seven fitting schedules, identical
initial projections and order scores, distance masking,
permutation equivariance, training gradients and isolation of the
frozen trees. Match F379 and F384 forecasts and decisions from
saved values. Check one pilot encoding against archived messages
and readback. Stop on invalid setup, nonfinite values or unequal
replay. Reload all checkpoints for inference, rebuild features and
independently recount choices, metrics and intervals on CPU.
Use GPU 0. Allow 90 minutes per stage and 110 minutes overall,
subject to the remaining campaign clock. Keep the exam sealed.
