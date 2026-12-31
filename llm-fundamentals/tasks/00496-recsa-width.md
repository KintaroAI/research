# F508 · Confirm wider search on the remaining stories

Preliminary [F504](../00504-recsa-nearest/README.md) found 73
of 78 dense wins retained by Search16 and 65 by Search8. Search16
cost .01115 added bits. On different prompts, does that transfer?
Does opening by content actually do better than always opening
the newest groups when both have the larger budget?

## Precommit the reader and the evidence

Keep F504's frozen F435 DenseLong FP32 weights, 4K original
positions, group multiplicities, heads and branching factor.
Use the original F504 code. Only add a Recent16 setting forcing
the 16 latest groups at each level. Score all candidates even
if they have no effect on selection. All versions see every
past word either as a leaf or in a summary. No tuning.

* Full uses ordinary dense attention.
* Search8 is the original AbsoluteCount from F499.
* Search16 doubles the openings at each level. Primary.
* Recent16 has the same candidate counts as Search16.

Score all 384 F452 intact pairs outside F431. Each edit has 3,072
additional subwords **before** the original 1,024. Use the F498
ordinary report histories with indices 17 through 80. They were
used for a different family of binary methods. No F504 test
row, story or altered example may appear in the corresponding
new test. Reuse previously analyzed open data only. Keep the
questions with nearby clues separate from true distant recall.
No gap test here. The unmodified reader failed its interruption
control in [F502](../00502-subword-namecheck/README.md).

## Decisions

Use the original point thresholds for replacement on all arms.
Require upper paired 95% bounds below .02 extra bits of actual
word cost and .005 excess first-choice error compared to Dense.
Require the same 90% of Dense strict wins. Additionally report
a stronger decision requiring the paired lower bound of
intersection minus 90% of Dense above zero. Score 262,144
word predictions on 64 whole windows and both name edits on
each of 384 whole stories. Use 5,000 paired resamples with
seed 5081. Use exact integer tenths for the overlap test.

For the benefit of content require Search16 to solve at least
20 more strict pairs than Recent16 with a positive paired lower
bound, at most .02 excess bits over Recent16 by upper bound
and a pass on the standard replacement decision. For the benefit
of width require Search16 to save at least .01 bits versus
Search8 with positive lower bound and retain at least as many
of Full's original strict wins. Report matched first-place votes,
overlap, how often the cue group opens for both edits at any layer
and any head, and the true cost in valid and padded candidates.
Compare work within each budget. Do not infer speed from counts.
Point misses are negative and confidence-only misses inconclusive.

## Checks and reproduction

Verify all dependencies including F504, F452 and F498. Match the
dense F498 reference prices in the original F496 conversion, all
choices, the sources of the 384 stories and the first eight F504
examples with both search widths. Require at least 192 complete
Dense successes in setup. Verify Recent16 against a direct
chronological rule at both levels, matching coverage and suffix
isolation. Stop on mismatch or nonfinite results. Verify a fresh
process run and independently audit metrics, leaf coverage and
thresholds. Leave the closed exam sealed.
