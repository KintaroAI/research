# F371 · Unpacking a child changes how well it predicts

**Reopen missed. Reencode passed.** · [Plan](../tasks/00359-subword-longpieces.md)
· [Setup](../tasks/00359-subword-longpieces.json) · [Study](../dev/subword_longpieces.py)
· [Links](../dev/longpiece_probe.py) · [Tests](../dev/test_subword_longpieces.py)
· [CPU audit](../dev/audit371.py)

**The tree can keep the words while losing much of their useful
prediction signal.** Applying the 16-subword heads unchanged to
a 32-subword parent got just 427 orders right. Reading its
children gave 2,810. Re-encoding the recovered words gave 4,606,
the same total as the original child messages.

## Going up a level

Use [F359](../00359-subword-ordering/README.md)'s 8,192 stories
and shuffles. Double the length of each of the four fragments to
32 subwords. Test [F354 Split](../00354-subword-relative/README.md)'s
frozen student with a 16-subword prediction head per direction.
No teacher needed during scoring. In the child variants, a link
connects the last half of one fragment to the first half of the
next. The two forecasts contribute equally. When reading the
parent directly, each 32-ID piece gives a single message.
Normalize target features for each level on separate validation
text. Compare all 24 orders, using neither positions nor a story
identifier.

| Where the forecasts come from | All four in order | Correct links | Pairwise order | All four with gaps of 16 |
|---|---:|---:|---:|---:|
| Chance | 4.17% | 25% | 50% | 4.17% |
| Forecasts displaced across stories | 5.02% | 24.89% | 51.39% | 5.25% |
| Original children | 56.23% | 75.52% | 78.28% | 7.23% |
| Direct parent | 5.21% | 27.08% | 50.71% | 5.37% |
| Reopen parent to children | 34.30% | 59.16% | 67.13% | 6.37% |
| Read text then encode children | 56.23% | 75.52% | 78.28% | 7.23% |

Reopen gained 29.09 points [27.98, 30.20] over Direct but lost
21.92 [20.82, 23.02] versus Original. This missed the five-point
preservation criterion. Reencode gained 51.01 [49.79, 52.17] over
Direct and tied Original on the mean [−.04, .04 points]. Intervals
pair 5,000 draws by story. The separated condition missed the
opportunity floor even for Original. The order of more distant
events remains hard.

## Can copying explain the loss?

On touching text the parent decoder got 99.993% of the IDs and
99.84% of complete pieces right. All four pieces were intact on
8,140 stories. Among these, Original and Reencode made 4,578 correct
choices, Reopen 2,792 and Direct 424. The gapped panel retained
all four pieces on 8,139 stories, with 591 correct for Original
and Reencode, 521 for Reopen and 437 for Direct.

[F364](../00364-subword-reencode/README.md) found a similar mismatch in
the search key. Here the same problem affects directional predictions.
A head trained only at one level cannot be assumed to work on the
next. A stronger test trains it at both levels.

Storing two 16-ID children costs 2,048 bytes per piece. Storing
a 32-ID parent costs 1,024. Reencode also needs the full read and
another write before applying the forecaster. Packed text would
take 56 bytes. These are measurements of transfer between levels
and of access to internal states.

## Reproduce

Use 0b9575be on GPU 0 and fresh OUT. From here with archived DATA,
run `make test preflight`, check setup and admit, then
`make run verify`. The F359 scores, F356 pack path and neighboring
piece isolation checks passed. Both dev suites passed. Replaying
the model and independently recounting recovered IDs, decisions,
rates and intervals on CPU reproduced the report.
Results are in `~/data/research/llm-fundamentals/exp_00371/001_longpieces/`.
