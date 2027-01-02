# F651 · Let the actor readout see the original E5 features

[F650](../00650-e5-actors/README.md) asks whether perfect names
help the frozen reader. Proceed only after the primary actor repair
passes. Test whether a learned pathway can preserve this information
in [F637](../00637-e5-moments/README.md) without reading old examples
during its update. One RTX 3090, at most 35 minutes. No reader,
encoder or question training. Keep the closed exam sealed.

## One new pathway

Keep the original E5 record x at the supplied address. Let h denote
the 256 frozen hidden outputs of the original F627 transcription
network. A separate process before updating computes the joint
second moment of [h, x, 1] on the 2,688 old training vectors.
Store a packed upper triangle in float64. F637's 257-dimensional
moment is not sufficient to do this retrospectively. This step needs
the old vectors while still available. Check the original submatrix,
symmetry, positive semidefiniteness, penalty identity and a damaged
feature alignment. Do not feed old records or old targets to the fit.

Append 768 zero rows to the two original actor readouts, before the
bias. Verify initial outputs and reproduce the F637 baseline solve.
Use the original 2,688 incoming training examples only. Match the mean
squared coordinate of the new block to that of [h, 1] on these inputs.
Use the same scalar s for all cells, both old and incoming statistics
and every control. Let Z be the resulting [h, s x, 1] design and C the
joint old moment with both axes rescaled the same way. With W₀ the
initial actor output matrix and Y the incoming target embeddings at
positions 0 and 6, solve in float64 for the joint change D.

    (Zᵀ Z / 2688 + C + λ I) D = Zᵀ (Y − Z W₀) / 2688

Keep F637 damping λ, deployment precision float32 and stationarity
limits 1e−9 before and 1e−5 after casting. Recompute the objective
and compare with the feasible F637 solution. No selection by outcomes.
Use the protected F637 Full outputs on all remaining positions.
No label for the current vocabulary group enters the mapping.
A pass could still exploit the fixed template or paired training
distribution. The extra coefficients and statistic cost memory.

## Arms and controls

Compare against [F647](../00647-e5-certify/README.md) Pool. Reuse
its six nonactor tokens, including verb and preposition. Before
loading any questions, write the following arrays over 384 addresses
per condition. Only the negative controls use the permutation of
addresses at test time.

* Pool chooses the nearest input token by cosine for each new actor
  vector among all 81 ordinary training tokens, positions unrestricted.
  Verify by a separate float64 cosine calculation. Do not assume
  the full ordinary vocabulary would reproduce these new choices.
* Deranged has identical width, ridge, old moment and targets. During
  fitting, only the added x rows move by a single label-free cycle with
  seed 651. Test on aligned input.
* Reversed runs the intact fit with x alone from the opposite order
  (same verb and color), leaving h and all other positions untouched.
* Swap exchanges both Pool names with the event 192 addresses away.
  Count unchanged names in this deliberately imperfect control.
* Soft supplies the two aligned continuous vectors directly as BF16
  in the same six-token surroundings. This isolates the discretization
  of the actors. The rest of the sentence stays discrete.

Validate the role of the E5 coordinates using known alignments, a
one-cycle derangement, reversed order, synthetic ties and malformed
controls. Verify F647 decisions and matching logits on all six inputs
before any new fit. Reproduce its closest-token choices from the
protected model. Require verified input and checkpoint hashes, exact
schedules and the F650 intervention result. Stop on a failed setup.

## Decisions

Use F647's four groups and the same reader, prompts and top-two tie
rule. Include byte inputs for Old and New. In each case give the
same raw or decoded E5 vector to both pathways. Report ordered actor
accuracy on distinct events, repeated or changed words and collisions.
Count both roles, both orders and all eight answers on each panel,
including unique counts. A complete panel answers all eight correctly.

Primary test on **new names with old verbs**. Require strictly more
ordered actor pairs than F647's 215/384, a positive lower paired
bound in panel gains over F647 Pool and both added-feature controls,
and the F647 transfer gate. This requires 70% answers, at least half
the text successes retained by identity, and positive lower bounds
over Fixed, Unrelated and Swap. Report the same transfer gate on old
names with new verbs and the [F636](../00636-e5-drift/README.md)
acquisition, retention and byte tests separately. Use 20,000 paired
draws over the same 24 original name pairs, seed 651. Record negative
results and any tradeoff on the other cells. This is repeated use of
the same open test. The task supplies addresses and a fixed grammar.
