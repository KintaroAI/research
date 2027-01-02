# F637 · Protect old reader outputs with an activation summary

[F636](../00636-e5-drift/README.md) changed the hidden features and
the output layer together while training on an incoming vocabulary.
Test whether one small second moment of **unchanged** hidden activations
permits a shared reader to learn without revisiting old examples. This
is a closed-form update for a linear last layer. It uses no role labels,
test examples, task ID, query, example cache or language model gradient.

## Change only the penalty

Freeze the original F627 network through its 256 GELU outputs. Append
one constant for the bias. On the 2,688 original training records,
form C = H_oldᵀ H_old / 2688. Store the 257×257 full float64 matrix,
528,392 bytes. Use a separate process to fit on 2,688 incoming F636
training records. It receives the fixed network, that statistic and
new inputs and target token embeddings only. Account for the cost of
building the statistic from old training records once. This is a
retrospective reconstruction of what could have been saved earlier.

Let H be incoming hidden rows, W the original weight with bias, and
Y the incoming five embedding targets concatenated. Solve in float64

    G = Hᵀ H / 2688
    (G + P + λI) D = Hᵀ (Y − H W) / 2688
    W' = W + D

with λ = 0.0001 × trace(G) / 257. The same λ also applies to the bias.
Deploy in float32. The only change among fits is P. Use Zero, P = 0,
Full, P = C, and Diagonal, P = diag(diag(C)). The latter keeps the
individual feature weights and discards their coactivation structure.
The exact Full term trace(Dᵀ C D) equals the mean squared output change
on all old training records, summed over positions and coordinates.
This protects their original predictions even when imperfect. A
penalty is not a guarantee for unseen old pairs or noisy keys.

## Qualify before fitting

Pin F627 training, F635 stored bytes, F636 incoming and evaluation
archives, original reader and frozen projection. Require prior pilot,
empty and reversed-address controls, F636 main text gates and replay.
Check five variable slots, disjoint clusters, unchanged old tokens
and frozen normalizers. Reproduce all old Raw0 and Byte0 decisions,
two leading logits and F636 New Raw0. Verify symmetry and PSD within
roundoff and the direct cost identity on the real training split with
seeded perturbations. Check nondegenerate cross terms, a damaged
row/coordinate alignment and scalar toy with known solution. Stop on
changed references. Check numerical stationarity before and after
casting and verify no other learned parameter changes.

## Decision

Use the same 1,024 F636 Old and New queries per representation.
The supplied addresses, unrestricted readout, controls and 24
original name-pair clusters stay fixed. Repeat F636 acquisition
requirements on New raw, followed by retention of 107/118 Old raw
panels. Require Old Byte to retain at least 90% of the same 116
initial Byte successes and 107/118 original raw successes. Full is
the primary intervention. Report all three solutions separately.
Use 20,000 paired bootstrap draws over the 24 original clusters
(seed 637) and require a positive lower limit for a claim of
advantage on Old over the other two penalties. Keep the F636 full
update for context. It uses a different solver and more trainable
weights. If even Zero cannot acquire the new vocabulary, consider
changing the feature map separately before blaming preservation.
One RTX 3090 for scoring. One hour cap. No closed exam.
