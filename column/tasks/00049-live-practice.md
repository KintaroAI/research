# 00049 · Do better votes help the cells choose practice?

**28 December 2026** · [C58](../00058-live-practice/README.md) · [C57](../00057-practice-frequency/README.md)

Only Shared benefited from C57's frequency correction on both
metrics and seeds. Test whether better scores also lead to better
questions. Distinguish changes in selection from changes in access.

## Fresh stream

Use the C54 generator, seed 44 and 45 for the patterns, noise and
cell initializations. Each seed has 4,096 fresh batches of eight
followed by 4,096 held-out scenes. Test at steps 0, 16, 64, 256,
1,024 and 4,096. Step 64 matches C55's budget. Fourfold increases
let us check whether initial differences survive ample practice.

Keep two groups of four cells, one common scene, both selections
fixed before either answer, one label per side and one update per
cell. No unselected labels, test feedback, prior scenes or change
signals enter the decision. CPU with one thread per run. Preserve
identical initialization and inputs across policies.

- Random always takes the first example.
- Shared maximizes the original disagreement averaged across groups.
- Corrected maximizes disagreement after adjusting the votes of
  each cell by the C57 formula using only earlier answers.
- Periodic follows C55, replacing every fourth Shared choice with
  the first example. It tests the earlier top-choice result again.

The same input and feedback budgets apply. Compute both sets of
votes for all candidates for the audit. Only the assigned scores
affect training. Ties choose the earliest example. Score each
learned state frozen with both original and adjusted votes.

## Decisions

Compare Corrected and Shared under the same adjusted readout.
At 64 require strictly lower joint Brier on both seeds, no loss
of correct pairs and an actual change in chosen inputs on each
seed. Require the same at 4,096 to claim a lasting gain. Reverse
Brier direction on both is harm. Otherwise inconclusive. Apply
the same checks against Random before recommending selective
practice. Also report the two original readouts, C57's readout
contrast within Shared and Periodic versus Random top accuracy
at 64 with original votes. No further policy variants.

Track minimum practice per field, worst pattern accuracy at each
checkpoint and counts of correct pairs gained and lost between
successive snapshots. Compare probabilities with top choices.
Count changed questions, scores, requests, labels and cell updates.
Check frozen state, every decision and held-out score independently.
Stop for incorrect budgets, leakage or failed audit, otherwise
finish both seeds with no tuning. Keep the closed exam sealed.
