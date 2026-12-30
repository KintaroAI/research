# F388 · Hidden prediction transfers to a new reader, mainly at neighboring joins

**Both writer comparisons passed. The interrupted reading target failed.**
[Plan](../tasks/00376-subword-transferread.md) · [Gates](../tasks/00376-subword-transferread.json)
· [Model](../dev/transferread_head.py) · [Study](../dev/subword_transferread.py)
· [Tests](../dev/test_subword_transferread.py) · [Recount](../dev/audit388.py)

**Predicting a hidden neighbor while learning to copy made the
resulting messages easier to put in order.** On touching pieces a
new reader improved from 37.34% to 61.22% by changing only which
tree produced the messages. With a gap of 16 subwords at each join
that change gave 5.86% versus 5.76%. More explicit training on
direction helped at both distances.

## Test the part that gets stored

Three trees continued from [F314 Eight](../00314-subword-dose/README.md)
for 8,192 updates on the same text, altered positions and learning
rates. All learned to restore text with eight replaced IDs per 64.
[Copy](../00327-subword-sibling/README.md) did only that. **Sibling**
also forecast a hidden neighbor's representation from the visible
piece on a second, clean pass. Its target came from a slowly moving
copy of the encoder. [Split](../00354-subword-relative/README.md)
added separate past and future projections, a direction choice and
contrastive training. Split measures those changes together.

Freeze the writers. Discard every specialized forecast and search head
and the target networks for this test. Encode each 16-subword fragment
by itself. A new reader sees only four shuffled messages and scores
all 24 arrangements. Use the same training batches drawn from 262,144
windows, half with touching pieces, half with gaps of 16. Use the true
order from the training text. No positions or distances are supplied
at test time. This is supervised readout of frozen features.

**One** predicts order directly. **Joint** scores both distances for
each order, then adds the two probabilities. It gets an extra training
label and 33,924 more parameters. The random-order control retains
the true distance labels. All seven readers took 4,096 updates.

## Reconstructing the exact order

Each main placement has the same 3,840 [F384](../00384-subword-switchboard/README.md)
stories. Chance is 4.17%. Each writer reconstructed at least 99.97%
of complete 16-ID messages in both main placements. Sorting itself
uses only their stored vectors.

| Frozen writer and new reader | Touching | Gap 16 | Equal average | Gap 8 | Gap 32 | Sentence starts |
|---|---:|---:|---:|---:|---:|---:|
| Copy One | 30.94% | 5.60% | 18.27% | 6.30% | 6.64% | 8.81% |
| Copy Joint | 37.34% | 5.76% | 21.55% | 5.03% | 6.46% | 7.79% |
| Sibling One | 51.80% | 6.07% | 28.93% | 7.06% | 6.43% | 10.07% |
| Sibling Joint | 61.22% | 5.86% | 33.54% | 5.96% | 6.80% | 7.79% |
| Split One | 59.69% | 8.98% | 34.34% | 9.90% | 9.35% | 13.11% |
| **Split Joint** | **68.91%** | **9.71%** | **39.31%** | 9.69% | 9.82% | 13.64% |
| Split with random order | 4.87% | 4.56% | 4.71% | 4.45% | 4.30% | 5.11% |

Compared with the earlier rules on the same panel, Split Joint's
39.31% exceeded the original Split at 29.79%, Switch at 28.74%,
Blend at 30.22%, and even choosing between two older readers
given the true distance at 33.72%. This last number only bounds
that particular pair. Split Joint has dedicated training for
the order test. It inferred the distance correctly 84.82% of
the time, above 80%. Its interrupted order score missed 15%.
The gap-specialized earlier Link got 13.23% there.

| Paired gain in percentage points | Equal average, 95% interval | Gap 16, 95% interval |
|---|---:|---:|
| Sibling Joint over Copy Joint | +11.99 [11.05, 12.96] | +0.10 [−0.81, 1.02] |
| Split Joint over Copy Joint | +17.76 [16.69, 18.79] | +3.96 [2.86, 5.05] |
| Split Joint over random order | +34.60 [33.62, 35.57] | +5.16 [4.06, 6.28] |
| Copy Joint over Copy One | +3.28 [2.53, 4.04] | +0.16 [−0.52, 0.89] |
| Sibling Joint over Sibling One | +4.61 [3.75, 5.46] | −0.21 [−1.04, 0.65] |
| Split Joint over Split One | +4.97 [4.09, 5.83] | +0.73 [−0.26, 1.69] |

Intervals use 5,000 paired resamples by story, keeping each
story's two distances together. The simpler One reader also
improved with the Split writer by 16.07 [15.01, 17.11] points
on average. Sibling isolates the extra forecasting objective
more directly than Split does.

## Sensitivity to the stories

On the earlier 8,192 [F379](../00379-subword-arrange/README.md)
windows, the average rose from 21.22% with Copy Joint to 35.16%
with Sibling Joint and 43.99% with Split Joint. The latter got
74.18% touching, 13.79% interrupted and 85.86% on distance,
again missing the 15% interrupted threshold. Window lengths
and selection differ across panels. Keep their estimates separate.

This is one seed with reused open stories. Local syntax and word
boundaries might explain much of the advantage. There is no test
here of causal understanding or of reproducing missing text.
The individual 1,024-byte messages cost far more than 28 bytes
of packed subword IDs.

## Repeat

Use `e694524c` on GPU 0 with a fresh OUT and archived DATA.
Run `make test preflight`, check setup and admit, then
`make run verify`. Two early setup attempts caught an omitted
launcher mode and a live gradient path left by a qualification
comparison before CUDA graph capture. We corrected the mode
and performed that comparison without gradients before scoring.
No threshold changed. Checkpoint replay rebuilt the features
and the CPU audit recovered schedules, probabilities, choices
and intervals. Both dev suites passed. Logs and arrays are under
`~/data/research/llm-fundamentals/exp_00388/001_transferread/`.
