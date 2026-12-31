# F583 · Time the complete mixed retrieval and prediction path

[F578](../00578-recsa-pairstop/README.md) reduced the pair search
to 233 tag comparisons per lookup. How expensive is that route
including the full proposal, selection and reading? Require exact
decisions from F561, F571 and F578. Use the existing 6,144 questions
and both 98,304-record banks. No refit or closed data.

## Matched work

Rebuild the chronological lexical counts and postings, random
priority lists and both pair layouts. Use F561's archived tree
structure and immutable folded keys. Time live F370 query encoding,
native CPU tree and posting search, interleaving, F557 on-demand
encoding of both halves for 16 nominees, F548 Found selection and
F546 Shared reading. Include transfers. The only model inputs are
the real visible words, bank contents and previous true outcomes.

* **Half** combines F578 Both with priority postings to realize
  F571 Half. Use the real visible 96 IDs to form all lexical terms,
  select up to 16 rare subwords, compute the legal budget and probe
  the pair index. Include the same full lexical rescoring.
* **Original** uses F578 Original inside the same path.
* **Sample** uses the F561 priority lists. **Mix** uses first
  arrivals. Both use eight rare lexical clues and the same beam of
  29 as Half. **Wide** uses beam 64 and 16 first-arrival lists.
* **Recent** computes only the F258 baseline.

Repeat every open trial. Require exact visited leaves, tree and
lexical proposals, workload counts, finalist IDs and reader choices.
Check the exact ordered visits for the pair arms. Require all 32
forecasts per trial to match archived prices within 2 × 10⁻¹¹ bits.
Report F561 and F571 savings only after that check. Predictions on
these stories are prior evidence.

## Limits and decision

Sample 32 questions per cohort in each bank without replacement,
seed 5831. Keep that sample for timing. One warmup and twelve rounds
with rotating order, using one CPU thread and one RTX 4090. Check
GPU exclusivity at round boundaries. Synchronize the GPU at stage
boundaries. Keep validation, compilation, index construction and
model loading outside the timed path. Document index storage and
serial preparation, including what stays available only for checks.

For a practical cost pass require median paired **total** time
for Half at most 1.10 times Sample and Mix, and at most .95 of
Wide. Require the known F571 gain and unchanged predictions.
Separately test a .98 ratio versus Original. Report dispersion,
stage medians, cold costs, and ratios vs Recent. A missed time
threshold is negative for that decision. Block on invalid setup,
device interference or changed predictions.

Check both banks and cohorts on 128 real trials before admission,
including changed candidates under rotation. Check activation of both
layouts, exact postings and hidden caps, stable score alignment and
timing decisions. Replay all deterministic work in a fresh process
and independently audit archived outcomes, timings and decisions
on CPU. Reuse actual timing logs.
