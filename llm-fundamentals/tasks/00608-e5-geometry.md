# F620 · Do recursive summaries collapse, drift or lose dimensions?

**1 January 2027** · Frozen diagnosis of F619, one study, CPU only. Stop
on verification or within two hours. No training, new retrieval policy,
reader, tuning or closed exam. Keep original caches and checkpoints intact.

## Decision

Choose whether to prioritize diversity, compatibility of scores across
depths, or both. Inspect A, B and C together and D against D0, always
matching the same positions. A and D0 are fixed means. Exact collapse
would leave zero variance. Flag numerical collapse only if centered
energy per vector is at most 1e-10 (near the squared 1e-5 unit tolerance)
and check raw variation. Treat a concentrated spectrum with nonzero
spread as a separate result. A large common query shift can coexist
with useful rankings. A shift alone cannot change within-level order.

Use all 500 open LongMemEval S histories from F619, including 30 without
support. Compare with the same three complete 1,024-window archives
and 8,439 article-held-out SQuAD questions from F619. Reused distractors
and overlapping histories preclude independent sample claims. Keep
the two panels separate. Use F615 E5 windows, Group order seed 610,
the actual F619 weights and the same tree to depth three.

## Measurement

1. Omit the incomplete final group of 16 from the geometry of all arms,
   including the adjacent slot in D. From each successive group of eight
   take a random leaf (seed 620), then its ancestor vector at each level.
   Match sample count and identities across arms and depths. Repeat with
   offsets shifted four modulo eight as a sensitivity check. Expect 62,492
   sampled paths over LongMemEval and 384 over SQuAD per draw. Every
   768-dimensional vector at the third merge in complete groups is used.
2. Center vectors within archive before measuring energy, participation
   ratio, entropy rank and leading share of covariance. Pool centered
   moments separately for each panel. Report per-history paired changes
   too. Rank can be sample limited. Compare ratios with same-depth A or
   D0 and report a consistent loss only if both ranks decrease relative
   to controls in both draws and both panels. Inspect all levels for
   monotonicity. Mixed directions are inconclusive for progressive loss.
3. Compare matched cosine, centered alignment and a displaced-row
   control. Measure within-node slot similarity for D and D0. Compute
   query scores on all complete nodes, using the maximum slot in D/D0.
   Split squared score differences from controls into per-query common
   offsets and residuals. A majority common component means more than
   half the squared change. Also report within-query score spread,
   correlation and winner agreement. A common shift is harmful evidence
   for mixed scales only when the real unchanged key actually wins.
4. Require all original F619 held-out direct16 masks at all three
   levels, and all 64 actual singleton rankings and top margins within
   1e-5. Include the real incomplete groups only for replay. Compare
   actual score shifts to this failure and check whether the rankings
   still carry information. Diagnostic full scans have no live cost claim.

## Setup gates

Before measuring, check pinned F619 records and checkpoints, F615
cache hashes, the SQuAD test digest, LongMemEval lengths and eligible
cases. Test constant vectors, rank-one and isotropic fixtures, rigid
motion and additive score offsets. Check F619's high and low singleton
rank outcomes on real inputs for each arm and replay at least 128
held-out question masks per arm. Stop for drift, missing cases, changed
scores or invalid magnitudes. Requalify on any setup change. Validate
the spectrum implementation against direct singular values. Verify
saved outputs independently. Numerical findings on these open
embeddings cannot establish either semantic loss or a causal remedy.
