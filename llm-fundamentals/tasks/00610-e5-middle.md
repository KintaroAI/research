# F622 · Score pairs with means while holding the hybrid's earlier decisions fixed

**1 January 2027** · One CPU comparison on frozen inputs, up to 45 minutes.
No training, new seeds, reader changes, search tuning or closed exam.

## Hypothesis and alternatives

[F621](../00621-e5-repair/README.md) found ten LongMemEval S questions
where the mean tree succeeded and the hybrid failed. Seven dropped a
best visited passage when choosing pairs. Those losses may be reversible.
The same decision may also explain the hybrid's five gains. A different
quartet selection or a new distractor could prevent recovery.

* A uses F618 normalized means for all three decisions.
* H repeats F621, with means at the top and F619 C at both lower levels.
* P differs from H only when scoring pairs for selection. Use A's
  normalized pair sums with its exact precision. Retain H's quartet
  vectors computed from **learned** pairs. Build top means from the
  original leaves. Charge both builds.

Keep F615 frozen E5-base-v2, 120 content WordPieces and eight overlap,
F444 similarity order seed 610 at the visible cutoff, C checkpoint
seed 619 step 4096, vectors of width 768, opening 32 octets, 16 quartets,
eight pairs and scoring up to 16 original windows for four distinct
records. Use earliest original positions for ties. Construct before
seeing the query. Evaluator labels never enter construction or search.

## Decision rule

The primary target is at least 390/470 complete LongMemEval S returns
below 133,692 query vector comparisons on all 500 requests. The second
requirement is more than A's 7,703/8,439 held-out SQuAD answers at 240
comparisons per request. Report whether P preserves H's 7,888 there.
A gain over H alone is partial progress. Use paired 95% resampling
intervals as in F621, with 20,000 draws by question for LongMemEval
and by article for SQuAD. If the interval includes zero, treat the
direction as uncertain. Confirm on fresh histories before adoption.

Reproduce all four open panels and the three held-out article archives.
Give all and any support at four, source count, all 14 over-budget cases,
30 unsupported requests, runtime, bytes, builds, rotated NoLiMa and
synthetic copy. Report support survival and the strongest visited A
passage at each stage. Trace the prior ten losses, seven pair losses,
five gains and all previously concordant questions separately. These
subsets motivated the proposal and cannot confirm generalization.
Report stage diagnostics separately from live query costs.

## Before comparing

Reject altered inputs or a wrong representation, especially accidental
recomputation of quartet vectors from mean pairs. Verify F619, F615,
F621 controls, F611 gold and damaged source checks, and fixed test
split. Verify all support counts, the ten losses and five gains. Replay
A and H on at least four real histories including a singleton. Check
the flat answer on full opening, 27 tied and incomplete lengths, exact
A pair scores and H earlier choices. Include a planted cue where
changing only pair vectors drops a required address. Reject corrupted
middle vectors. Lock thresholds in the accompanying JSON.

Stop on failed qualification, changed controls or data, inconsistent
scoring, altered earlier decisions or budget exhaustion. Check all
A/H rankings against F621 and the search by independent full-table
replay before interpreting. Requalify after relevant setup changes.
