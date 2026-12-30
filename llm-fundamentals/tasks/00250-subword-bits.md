# F262 · Can a three-byte message avoid collapse?

[Hard](../00259-subword-slots/README.md) used a single ordered pair
for all 16,384 examples at step 5,000. Keep the two independent
4,096-way choices, their packing, text architecture, seed, same
3090, order, learning rates, objective on text and F259 stop.
Do not allow a soft vector through at inference or in a training
forward pass.

## Contrasts

* Direct selects exactly the same nearest unit code as Hard.
  Replace its codebook and commitment losses with decoder gradients
  into selected rows. Preserve the identity straight-through
  writer gradient. This isolates how the table is trained.
* Spread adds a usage penalty to Direct. Within each slot compute
  the mean soft assignment over the batch (cosine times 32 before
  softmax). Add 0.1 times the slot-averaged divergence in nats from
  uniform. This changes the incentive, and only the hard winners
  transmit data. A diffuse surrogate need not imply healthy winners.
* Bits is a structural alternative. Take the signs of the first
  twelve components of each normalized request. Use that 12-bit
  ID to choose the normalized signed sum of twelve shared learned
  vectors. All 4,096 combinations have distinct addresses. Use
  tanh(16 x) derivatives through the hard signs. Initialize the
  basis from the first 12 code rows. This factors the table,
  changing the active parameter count and the estimator together.

## Decision

Require at least +10 percentage points over shuffled pairs, at
least +2 points for replacing each slot separately and no pair
covering over 5% of the panel. Any arm meeting all three supports
useful noncollapsed communication at 24 bits. Report each arm
including early stops. Compare 5k validation scores against Hard
even if candidates continue. Report clean recovery, bits, exact
spans, effective rank, distinct codes and input collisions. The
collision ceiling is conditional on this panel. This is a one-seed
remedy screen. No transfer or semantic claim.

## Checks

Check F259 artifacts and the original Hard collapse first. Verify
all 4,096 IDs through actual three-byte packing and lookup, a
known nonuniform usage cost, nonzero gradients for writers,
reader and basis or selected rows, unchanged zero-rate step and
changed positive-rate step. On real messages require identical
logits after erasing all source inputs. For Bits report the unused
table rows. Keep all F259 checkpoints, termination rules and replay
checks. Rebuild from terminal weights and independently recount
the decision and interventions from saved messages and outputs.
Stop on nonfinite values, any command over 30 minutes, a missing
control, a 1e−5 bit scoring mismatch or any other disagreement.
