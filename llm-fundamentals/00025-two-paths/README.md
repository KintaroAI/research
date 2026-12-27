# F00025 · Can two probabilities select between two language memories?

**Complete · 2026-12-27** · [Plan](../tasks/00012-two-paths.md) · [Model and selector](../dev/two_paths.py) · [Tests](../dev/test_two_paths.py) · [Makefile](Makefile)

**Yes, for two already saved models on these texts.** Both model families passed.
On the 512-byte setting, the individual-unit pair finished within 0.0063 bits per byte
of choosing by source on each corpus in both orders. Both models still had to predict
every byte. This addresses selection. It leaves the cost of keeping and learning two
versions open.

[Follow individual switches](/home/user/data/research/llm-fundamentals/exp_00025/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00025/summary.json)

## What the model knew

Use the full [F00022](../00022-tiny-experts/README.md) weights before and after story training.
One pair has 200 dense middle units. The other has 2,000 candidates with 200 winners per byte.
The selector starts with equal weight on each version. When the actual byte arrives, multiply
each weight by the probability its model gave that byte, normalize, then move 1/256 of each
weight to the other side. This two-state forward algorithm sums over possible switch histories.
The next forecast mixes the full probability distributions using the updated weights.

Take 32,768 new targets from each validation stream, immediately after the previous probe.
Interleave equal-length visits, uniformly between half and 1.5 times the typical length.
Reverse which source starts while keeping the same lengths. Only the first input is a newline.
The Transformer has a 128-byte context with boundaries fixed to absolute position. Both its
input and the selector state continue across real switches. The source labels enter only
the evaluator and a diagnostic that always picks the matching snapshot. This diagnostic
can lose to the mixture, since either model can win on particular words.

## Bits per byte across the complete stream

Lower is better. A starts with Shakespeare. B starts with stories. The fixed mixture weights
both models equally. The 16-byte rule uses the winner over the previous 16 observed bytes.
Hard takes the model with larger prior probability. Ties select the earlier snapshot.

| Pair | Typical bytes · first | Switches | Fixed mixture | 16-byte rule | Hard | Filter mixture | Source label |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense | 32 · A | 2,035 | 2.7401 | 2.9469 | 2.8424 | 2.7062 | 2.6305 |
| Dense | 32 · B | 2,035 | 2.7429 | 2.9499 | 2.8435 | 2.7081 | 2.6332 |
| Dense | 128 · A | 517 | 2.4493 | 2.3711 | 2.3395 | 2.2734 | 2.2546 |
| Dense | 128 · B | 517 | 2.4478 | 2.3690 | 2.3390 | 2.2729 | 2.2536 |
| Dense | 512 · A | 133 | 2.3663 | 2.2089 | 2.2001 | 2.1512 | 2.1483 |
| Dense | 512 · B | 133 | 2.3680 | 2.2102 | 2.1993 | 2.1527 | 2.1480 |
| Individuals | 32 · A | 2,035 | 2.6953 | 2.8780 | 2.7806 | 2.6524 | 2.5673 |
| Individuals | 32 · B | 2,035 | 2.6908 | 2.8852 | 2.7787 | 2.6492 | 2.5597 |
| Individuals | 128 · A | 517 | 2.3846 | 2.2948 | 2.2617 | 2.2032 | 2.1796 |
| Individuals | 128 · B | 517 | 2.3845 | 2.2968 | 2.2652 | 2.2064 | 2.1825 |
| Individuals | 512 · A | 133 | 2.2980 | 2.1261 | 2.1121 | 2.0761 | 2.0708 |
| Individuals | 512 · B | 133 | 2.2985 | 2.1284 | 2.1144 | 2.0768 | 2.0707 |

At 512 bytes the individual pair improved over the equal mixture by 0.222 in both orders.
The differences from label selection were +0.0047 and +0.0059 for Shakespeare,
+0.0059 and +0.0062 for stories. The planned limits were a gain of 0.05 overall and
a cost of at most 0.15 on each source. The individual pair scored 2.5771 on uninterrupted
Shakespeare and 1.4913 on uninterrupted stories. Mixing the contexts itself makes
prediction harder, even with labels. These probes use the same bytes across conditions.

## Watch the transition

For the individual pair at 512 starting on Shakespeare, the larger probability picked the
incoming snapshot only 6 times in 133 first bytes. That reached 72.9% at offsets 8–15,
89.9% at 16–31 and 96.3% at 32+. There were 1,328 changes of winner inside visits.
At 32-byte visits, hard selection even lost to the simple fixed mixture. A noisy winner
can be useful for blending predictions while still being a poor signal to allocate new
memory. Short spells of disagreement alone would trigger far too many allocations.

## Reproduction

Use the F00022 archive including SHA256SUMS and the same raw corpus files. Run
`make test run verify page OUT=/tmp/paths25` here with the fundamentals venv. CPU only.
Verification regenerated 1,835,008 per-model byte losses and compared them exactly, then
checked all summaries. The tests check prefix causality, the 16-byte window, stream order
and the exact likelihood against enumeration of all paths on a short sequence. Only scores
and source positions appear in the page. The frozen snapshots come from one training seed.

### Follow-up check of repeated story text

[F00029](../00029-byte-selector/README.md) found repeated passages across distinct corpus
positions. Excluding every affected target from the averages removed 905 of 32,768 story
bytes. The individual-unit mixture retained gains of 0.2180 and 0.2175 BPB over fixed halves,
and the largest per-corpus gap to the source rule was 0.0061 at typical length 512.
All original pass decisions held. The main table keeps the original all-byte results.

When rebuilding the source archive for later experiments, run
`make manifest OUT=/path/to/your/rebuilt/folder` after generating the page. The later
readers check SHA256SUMS before loading weights or prediction scores. The published
archive already contains this file.
