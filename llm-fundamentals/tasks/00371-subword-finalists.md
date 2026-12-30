# F383 · Can two reader checks do the work of four?

[F380](../00380-subword-accept/README.md)'s two reader signals
saved almost as much as adding learned similarities. Comparing
four retrieved passages can cost more than searching the entire
tree path. Hold retrieval and refusal training fixed and try
pricing fewer candidates. Estimate how much of the conclusion
depends on which earlier questions calibrated the threshold.

## Same retrieved addresses, different numbers of checks

Keep the frozen [F370](../00370-subword-offset/README.md) Random
retriever, [F376](../00376-subword-width/README.md) width-64 tree
and frozen BF16 F258 reader on the original RTX 4090. Use the
same 24,576-record banks, hidden 96 subwords and 96 observed
subwords as F380. Every method sees the same four addresses in
retrieval order. Compare checking just the first, the first two
or all four. The number checked is fixed for a method across
all questions. No dynamic widening. No candidate sees another
query, future text, support, hidden text or the true address.

For k candidates, physically score the 96 observed subwords after
each candidate. Choose the cheapest by total cost, using earlier
retrieval order for ties. As before, **G** is bits saved on
the last 64 observed subwords by the winner compared to their
recent prefix alone. **P** is the full observed cost of the
cheapest alternative minus the winner's. For k = 1 there is
no alternative. Use **G32**, the last 32 subwords' savings, as
the second reader signal in that case.

| Method | Candidates checked | Refusal inputs |
|---|---:|---|
| One | 1 | G, G32 |
| Two, primary | 2 | G, P |
| Four, reference | 4 | G, P, identical to F380 Price2 |
| Gain1, Gain2, Gain4 | 1, 2, 4 respectively | G alone, fit cutoff only |

The Gain controls keep the refusal signal identical at each
budget. The first three rules all fit two slopes, an intercept
and a threshold. No similarity enters any of these after retrieval.
For sensitivity only, repeat F380's Initial4 and Joint4 on the
same four candidates and the same splits. This tests whether
the earlier differences in missing-source harm and present
savings persist when calibration cases change.

## Separate fitting, calibration and evaluation

Use the same F360 questions for fitting and calibration as F380.
Use only the F376 panel of 3,840 questions for evaluation. Every
question runs once with the source and once missing. Keep all
pairs together when assigning roles. The F376 panel has already
been studied. Leave shard 48 for a separate confirmation and keep
the closed exam sealed.

* In the main comparison, use F380's permutation with seed 3801.
  Fit on the first 1,024 questions, including both trials. Predict
  whether the selected address is correct. Use F380's standardized
  logistic regression with summed binary loss plus half the sum
  of squared slopes. Require maximum absolute gradient below
  0.000001. Fit scores independently for each candidate budget.
  Keep the four-candidate comparison exact, including weights.
* For each rule use the remaining 512 missing-source trials for
  calibration. Accept a score strictly above the 26th largest.
  This allows up to 25 false openings. Use G directly for the
  three Gain controls. No future text or costs enter fitting or
  calibration. Use no evaluation outcomes in the decision.
* Repeat all fits and calibration with seeds 38301 through 38324.
  Use the same permuted split per seed across all rules. Summarize
  variability, including 10th, 50th and 90th percentiles, paired
  changes, missing-source harm, and number meeting the point
  criteria. Show F380's trained key against reader-only Four and
  the initial key separately. Treat these overlapping splits as
  a sensitivity check. Do not average models or select a split.
* Fix all decisions before report target scoring. For One, Two
  and Four in the main comparison physically read the selected
  history or only the 96 observed IDs. Check equality to the
  forced read and Suffix costs on every trial. Use these forced
  read and Suffix outcomes to evaluate other decision rules.
  Predict the next 32 IDs with earlier true targets visible.
  Separately count coverage, correct winners, accepted accurate
  passages, wrong openings, harm and cases lost or gained
  between Two and Four. No updating of the reader or retriever.

## Costs and prerequisites

Include F376's unchanged retrieval cost. Measure batched F258
execution of each budget, separating pricing, reference,
acceptance, actual conditional reads and evaluation-only work.
For k candidates charge k × (95 + 127 + 159) pricing positions
and 63 + 95 for the prefix reference, plus 191 on acceptance or
127 on refusal. Report both logical positions and physical
padding to multiples of 32. No isolated GPU speed claim.

Check source and model hashes, disjoint documents, paired order,
candidate alignment and fitting counts. Require at least 100
correct fitting winners per budget. In both earlier pilots require
Full and Located to improve at least 0.02 bits over Suffix.
Check known winners, ties, cutoff boundaries, source changes,
reordering and first-target causality. Verify original reader
outputs on 32 examples before the full comparison. Require Four
to reproduce F380's choices and main fit in the comparison.
Check that each smaller method uses only the observed costs
of its first k candidates and that changing prices beyond that
point cannot affect selection or refusal. Stop on failed setup,
nonfinite scores, degenerate features, failed optimization or a
stage beyond 30 minutes.

## Decision

The primary test compares **Two to Four** at seed 3801. Treat
85% of Four's prediction improvement as the smallest useful
retention. At the previous 0.01272 bits saved this allows a loss
of about 0.00191 bits per new ID. Require all four conditions.

1. Present savings over Suffix for Two exceed 0.85 times the
   savings for Four, with a positive lower 95% bound on the
   paired difference from that floor.
2. Two saves at least 0.010 bits per new ID over Suffix on present
   trials with a positive lower bound. This absolute floor avoids
   accepting merely a large fraction of a weak result.
3. Missing-source excess over Suffix stays below 0.005 bits,
   including its upper 95% bound.
4. Reduce total logical reader positions over both support
   conditions by at least 40% relative to Four, including the
   final read and reference.

A point miss is negative. An interval miss alone is inconclusive.
Use 5,000 paired bootstrap resamples of 3,840 questions with
seed 3830 and keep the rules and banks fixed. Evaluate One
against the same conditions as a secondary comparison. Other
differences and split sensitivity are descriptive. Replay all
decisions, predictions and counts. Independently audit candidate
membership, model optimum, cutoffs, costs and intervals on CPU.
