# F00033 · Do two kinds of stories need two specialists?

**Complete · 2026-12-27** · [Plan](../tasks/00020-matched-writing.md) · [Data](../dev/matched_text.py) · [Experiment](../dev/matched_writing.py) · [Makefile](Makefile)

**Training one network on both sources won both long-visit comparisons.** Even telling
a pair of separately trained networks the actual source did worse. This is a useful
control for the [earlier switch test](../00025-two-paths/README.md). Picking a source
reliably does not establish that it needs a separate network. Here the shared learner
received alternating batches throughout. A learner that sees each source once in a long
block may need different protection.

[Inspect cuts in the two streams](/home/user/data/research/llm-fundamentals/exp_00033/comparison.html) · [All results](/home/user/data/research/llm-fundamentals/exp_00033/summary.json)

## The two comparisons

Normalize every source to lowercase ASCII letters separated by single spaces. S denotes
Tiny Shakespeare. G and H denote TinyStories examples tagged GPT-4 and GPT-3.5. We tested
S against G, then G against H. The tags form the datasets. They never enter a forecast.

Each source has 786,433 training bytes. Take the first 90% of the Shakespeare file for
the training pool, the last tenth for validation. For stories use rows 0–4,999 of data03
and 5,000–9,999 of data00, respectively, selecting by generator before truncating.
Drop four H validation blocks that overlapped training text. An independent scan found
no 128-byte substring shared by the resulting probes or mixed streams with any training text.
The separate validation probes have 65,536 targets apiece.

All five models start with the same dense [F00022](../00022-tiny-experts/README.md)
initialization, 562,176 parameters. Each specialist receives 2,048 updates. The two
shared models alternate 2,048 updates per source, 4,096 total. Each update has 16 blocks
of 128 targets. The models see the same batches for a given source and both designs get
equal total updates. Each specialist has its own optimizer and warmup. A shared model
uses one optimizer with one warmup and benefits from updates on the other source. Every
arm passed the early check. The two specialist models together store twice as many weights.

## Both presentations have cuts

The evaluator shuffles 128-byte chunks, cuts them into variable visits and reorders visits.
Two successive visits may come from the same source. The 512-byte condition has 131 true
changes and 134 same-source cuts. At 64 it has 1,011 and 1,026. We reversed the source order,
using 65,536 bytes from each source per stream. Positions reset every 128 inputs as in
training. Real switches never reset the selector. A cut can still affect context even
when the source stays fixed.

Report bits per byte across all targets. Lower is better. **Half** averages probabilities
equally. **Filter** uses the two previous likelihood histories with a fixed 1/256 transfer.
**Hard** selects whichever has more weight. **Byte** selects a specialist using the same
recursion and training byte-pair tables with 0.5 pseudocounts. **Label** uses the true
source. A label can pick a worse forecast. This diagnostic is separate from the selector.

| Pair · first | Typical bytes | Joint | Half | Filter | Hard | Byte | Label |
|---|---:|---:|---:|---:|---:|---:|---:|
| S/G · S | 512 | 2.2664 | 2.3488 | 2.2778 | 2.3253 | 2.3648 | 2.2857 |
| S/G · G | 512 | 2.2692 | 2.3523 | 2.2800 | 2.3259 | 2.3650 | 2.2878 |
| G/H · G | 512 | 1.7043 | 1.7932 | 1.8150 | 1.8656 | 1.8774 | 1.8538 |
| G/H · H | 512 | 1.7024 | 1.7938 | 1.8148 | 1.8653 | 1.8784 | 1.8534 |
| S/G · S | 64 | 2.4488 | 2.4830 | 2.4483 | 2.5139 | 2.5919 | 2.4433 |
| S/G · G | 64 | 2.4540 | 2.4827 | 2.4474 | 2.5113 | 2.5888 | 2.4438 |
| G/H · G | 64 | 1.9506 | 1.9788 | 2.0133 | 2.0731 | 2.0929 | 2.0570 |
| G/H · H | 64 | 1.9488 | 1.9744 | 2.0113 | 2.0722 | 2.0877 | 2.0541 |

## Reading the result

On long S/G visits the larger weight matched the source about 89.5% of the time. The
filter beat fixed halves by over 0.07 BPB, but trailed joint training by 0.011 BPB.
It helped Shakespeare by 0.022–0.025 and hurt stories by 0.045–0.046 relative to
the joint model. That fails both the 0.03 overall improvement and the per-source limit.
At 64 bytes it edged ahead overall by 0.0005–0.0065, below the planned margin.

On long G/H visits the hard selector matched the source about 67% of the time.
Byte pairs did better at identifying it, about 73%, but produced worse predictions.
Here even fixed halves beat the adaptive mixture. Combining the strengths of both
writers in one model helped more. The two training sets have many similarities, and the
result cannot distinguish the contributions of shared features, more updates per
parameter and the single optimizer trajectory.

## Reproduction

Use the F00022 fundamentals venv and raw TinyStories JSON shards 00 and 03 from the
same distribution. Run `make test run verify page OUT=/tmp/writing33` here.
Thirteen tests passed. We checked prefix causality, batch order, corpus overlap,
reconstruction of the stream, every checkpoint and exact scores on both orders.
The archive includes all 20 model checkpoints, routing inputs and summary. These are
open development probes from a single seed. No previous experiment is reevaluated
on new labels. The next comparison should preserve the total examples while placing
all updates on one source before the other.

If rebuilding this archive as input to F00034, run `make manifest OUT=/tmp/writing33`
after rendering the page. The supplied archive already has its SHA256SUMS file.
