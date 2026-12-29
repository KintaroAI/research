# F162 · Can exact old positions recover names in a frozen full reader?

**29 December 2026** · [F158](../00158-normalized-name/README.md) · [F156](../00156-story-normalized/README.md)

The pooled readers failed on distant names. In the 256–511 group
Dense got both versions right for 107 and 116 of 128 cases. At 640+
it got 52 and 63. Use the former as an exploratory positive control
and keep the latter visible. This choice follows inspection of the
open F158 results. A reduced-input reader can reuse a copy mechanism
which a trained sparse model may never learn. First ask if exact
information could be useful with weights held fixed.

## Fixed comparison

Take both healthy F156 Dense final readers and the F158 paired prefixes,
data01 exclusions, original candidates, all four strata (128 each),
32 disjoint near pilot cases and exact log probability comparison.
Require the verified archives. Use four visibility patterns at every
layer with intact F151 normalized projections and the same weights.

* Full uses all causal keys as in F158.
* Local keeps all preceding block bytes plus the causal current
  block of 128, with no earlier keys. No dummy slots.
* Random adds 16 exact keys and values per nonempty older range.
  The ranges for query block i are [i−2s,i−s) clipped at zero for
  s = 1, 2, 4, ... in blocks. Assign position priorities once with
  NumPy default_rng(162).permutation(T), higher wins. Keep exactly
  the top 16 per range. Use the same priorities in every example.
* Capitals uses the same budget and priorities, with a bonus of T
  at each ASCII capital and each of its three following bytes.
  This includes punctuation and spans block boundaries. Compute
  priorities only from that position and earlier bytes. No name
  dictionary, target positions or labels. Same positions for every
  head and layer within a forward pass.

Use packed local and exact keys, with binary merges of fixed top
lists to avoid quadratic selection. No means. The direct diagnostic
may materialize a full mask. Verify selected indices against an
independent implementation and all logits against explicit FP64
attention on a pilot sequence with real text and enough blocks to
exercise the longest range. Include length and boundary tests,
prefix invariance for suffix edits, and exact equality of the
selected positions across name alternatives. Require every arm to
solve both variants on at least 24 of the 32 independent nearby
cases per start. Reject altered weights, incorrect scoring controls
or any changed inputs. Require Full to reproduce the archived
both-correct counts on all groups and at least 96 of 128 primary
cases on each start. Verify Local has zero dependence in 640+.
Use one 3090, FP32 with TF32 off. No updates. Closed exam sealed.

## Interpretation

The primary contrast is Capitals minus Random in both-correct
fraction at 256–511. Require at least ten percentage points and
a positive lower 95% paired percentile bound on both starts
(5,000 story resamples with NumPy default_rng(162), same indices).
Also require Capitals to retain at least 75% of the Full count and
beat Local in that stratum on each start. Report the 640+ result
descriptively regardless. Report all strata, exact first-name
coverage at the first scoring query, balanced choices and median
shift in half log odds. A difference here cannot justify a claim
about new names, other scripts, trained sparse readers or free
generation.

As a separate check on general cost, score the entire 524,288-byte
F156 open validation split on every arm. Flag any increase over
0.05 bits/byte against Full. Record synchronized forward time
including selection (8 × 2,048) as a diagnostic on this GPU.
Include no training or speedup claim. Allow ten minutes total
for setup and measurement excluding admission and tests. Stop
on failed controls, nonfinite scores or a budget overrun.
