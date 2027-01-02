# F625 · Does predicting a missing representation improve a recursive search tree?

One seed (619), one RTX 3090. Three fits of 4,096 updates within a
60 minute cap, using frozen F619 vectors and the open test panels.
No new encoder, answer model, generated data or closed exam.

## Comparison and isolation

[F621](../00621-e5-repair/README.md) found a learned merge better than
averaging at the two trained depths but worse at the unseen third.
Preserving the geometry of E5 helped. Test whether predicting a
related missing paragraph teaches something beyond matching topic
or reconstructing the visible context. This is a JEPA-inspired loss
against a frozen encoder. No online target encoder or pixel reconstruction.

Reuse retrieval-only C and normalized sums A. Retain H, which combines
their levels, and L, F621's geometry control. New arms train the same
F619 C with the same stream, optimizer, development selection,
clipping, learning rate, 1,024-window archive, depth two and 128
questions per step. Add a second batch of 128 independent paragraph
contexts per update. Keep the same sampler and auxiliary head in all
three new fits. Extra head and computation are training costs. They
never participate in search.

- J predicts the frozen middle paragraph vector from two preceding and
  two following paragraphs. All four output slots predict the same
  target. The predictor has no access to the target input.
- S displaces the target halfway within the same article's list of
  valid centers. This preserves the marginal, topic and all inputs.
- R reconstructs the four visible paragraph vectors in their original
  slots. The merge is symmetric, so order can be ambiguous. Also
  measure unordered reconstruction.

Use each paragraph's earliest available window, with ties by vector
position. Discard representatives reused within an article. Require
five consecutive unique representatives and at least six valid centers
per article. Use document order here, without similarity grouping,
so a hidden input cannot leak through group construction. Compute
retrieval on the usual separate similarity-ordered archives.
Freeze the training E5 mean. The auxiliary head maps the centered
quartet through 96 hidden units to four residual vectors added to
the centered input. Initialize its final layer at zero. Add mean
cosine distance to the centered frozen targets with coefficient 1.
Log costs and verify that no gradient reaches any target. Keep
selection on the same retrieval-only development loss for all fits.

## Metrics and decisions

Primary endpoint is direct support at the unseen third merge with
room for 16 originals among 1,024, for 8,439 held-out SQuAD questions.
Require the lower paired 95% article resampling bound to exceed zero
against A, C, R and S. Compare the result separately with L's 4,973.
No claims of generalization from fitting the auxiliary task alone.
Report all three depths and final four-window retrieval, all 44
articles, flat retention and gains/losses. Use 20,000 draws as F621.

Test each head on held-out contexts against true and displaced targets.
Measure spread and effective dimension of summaries at each depth,
and monitor vector norms and invalid outputs. Compare document-level
latent prediction separately from retrieval grouping. Replay F621
A, C, H and L controls on all four open panels, including 500 LongMemEval
requests and 64 singleton margins. Keep the original F619 widths
32/16/8 to isolate training changes. Require at least 390/470 complete
returns below 133,692 comparisons with an article improvement over
A for a conversation candidate. Do not promote on reused evidence alone.

## Before fitting

Verify source hashes, original C and L checkpoints, fixed schedule,
split disjointness and context counts (13,684 train, 1,707 development,
1,693 test). Check target absence, invariance under hidden-only changes,
within-article displacement, one-to-one targets, gold versus displaced
self matches, centered constant controls, and nonzero finite gradients
through both merges. Require the F619/F621 retrieval paths to match
their frozen rankings, work and article arrays. Stop for failed
qualification, non-finite loss, altered input or time exhaustion.

One auxiliary seed 625 for contexts, shared by the three arms.
Center targets using the training-split global mean, held fixed for
every split. Training on an adjacent context and evaluating the same
training article cannot establish transfer. Assign any repeated
window to neither paragraph and use unseen articles for the primary
test. An independent check must verify 100% of context provenance
and the absence of the center from every input. Report simultaneous
comparisons descriptively. Keep the F624 scaling problem separate.
