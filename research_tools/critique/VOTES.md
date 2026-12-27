# Pairwise decisions

Each cell gives the majority verdict followed by votes for the first option, ties and
votes for the second. Two strict preferences are needed to win a case. The last
column counts flags in original, solo and assisted order.

| Case | Assisted vs solo | Assisted vs original | Solo vs original | Flags |
|---|---|---|---|---|
| P1 [F89](../../llm-fundamentals/00089-parent-returns/README.md) | L 0/0/3 | W 3/0/0 | W 3/0/0 | 0/0/0 |
| P2 [C26](../../column/00026-short-duels/README.md) | L 0/0/3 | W 3/0/0 | W 3/0/0 | 0/0/0 |
| P3 [S32](../../thalamus-sorter/00032-refuse-links/README.md) | L 0/0/3 | W 3/0/0 | W 3/0/0 | 0/0/0 |
| P4 [V482](../../visual-motor-agent/00482-vision-drift/README.md) | L 0/0/3 | W 3/0/0 | W 3/0/0 | 0/0/0 |
| P5 [S34](../../thalamus-sorter/00034-cue-motion/README.md) | W 3/0/0 | W 3/0/0 | W 3/0/0 | 0/0/0 |
| P6 [V484](../../visual-motor-agent/00484-visual-choice/README.md) | L 0/0/3 | W 3/0/0 | W 3/0/0 | 0/0/0 |
| P7 [F93](../../llm-fundamentals/00093-accumulated-error/README.md) | W 3/0/0 | W 3/0/0 | W 3/0/0 | 0/0/0 |
| P8 [C30](../../column/00030-first-conflict/README.md) | L 1/0/2 | W 3/0/0 | W 3/0/0 | 0/0/0 |

## Case totals

- assisted vs solo · 2 wins, 0 ties, 6 losses
- assisted vs original · 8 wins, 0 ties, 0 losses
- solo vs original · 8 wins, 0 ties, 0 losses

## Review criteria

- Fail · Six assisted wins against solo
- Fail · At most one assisted loss against solo
- Pass · Five assisted wins against original
- Pass · No majority flags for assisted

The [separate evidence check](README.md) also requires a change to an interpretation.
