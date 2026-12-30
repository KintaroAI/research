# F302 · Better words, better understanding of who gave what?

**Complete · Better copying, no clear role gain**
· [Plan](../tasks/00290-subword-roletransfer.md)
· [Readers](../dev/subword_roletransfer.py)
· [Scoring](../dev/roletransfer_score.py)
· [Tests](../dev/test_subword_roletransfer.py)
· [Audit](../dev/audit302.py)
· Sources `6a74829f`, `1a757a55` · `exp/00302`
· [Results](/home/user/data/research/llm-fundamentals/exp_00302/001_roletransfer/verified.json)

**Replacing one random subword per training block more than
doubled the number of readable handoffs.** The separate test
of matching which person gave the object to the other remained
near 68%. Freezing the text rows hurt both measures.

## Two measurements from one 1,024-byte root

Freeze [F296](../00296-subword-prevention/README.md)'s Uniform
and Freeze writers plus [F263 Mean](../00263-subword-recursion/README.md).
Reuse the [F285](../00285-subword-handoff/README.md) actor swaps,
noun pairs and four event locations. Every distinct 64-ID
passage counts even if it decodes to invalid words. For the text
measurement only, parse the known event position. Require the
correct giver, recipient and object and valid verb and preposition.

| Writer | Event tokens | Noun slot | Ordered roles | All arguments / 3,072 | Whole event |
|---|---:|---:|---:|---:|---:|
| Reference | 85.06% | 61.36% | 19.89% | 463 (15.07%) | 3.74% |
| Uniform | 88.13% | 74.38% | 43.88% | 1,073 (34.93%) | 9.77% |
| Freeze | 66.15% | 52.83% | 4.00% | 77 (2.51%) | 0.00% |

Uniform repaired 688 argument triples and broke 78. Its gain
of 19.86 points [8.46, 32.33] passed the text screen. Freeze
lost 12.57 points [2.86, 23.80]. A successfully parsed event
can still have other wrong words.

For **Expanded**, regenerate four children from each passage
and combine their scores without a location hint. Fit the
[F297](../00297-subword-roleprobe/README.md) supervised probes
separately for each writer on the same other examples.
Choose between two possible directions of transfer. Chance is 50%.

| Writer | Expanded | Forward | Backward | Same order | Reversed order | Held locations | Best damaged fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | 68.46% | 79.82% | 57.10% | 68.77% | 68.15% | 68.49% | 50.18% |
| Uniform | 67.90% | 82.91% | 52.88% | 68.12% | 67.68% | 68.31% | 50.36% |
| Freeze | 54.61% | 54.80% | 54.43% | 54.18% | 55.05% | 53.86% | 50.23% |

Uniform changed Expanded by −0.56 points [−11.25, 9.97].
It missed the required five-point improvement. Correct retrieval
with readable destination arguments went from 26.95% to 34.00%,
a gain of 7.05 points [−0.16, 14.10]. Freeze lost 13.84 points
on Expanded [2.82, 25.83]. Intervals use 5,000 paired resamples
of noun rows and actor pairs, with readout fits held fixed.
One training seed and scripted cases limit interpretation.

## Other ways to read the same stories

| Access | Reference | Uniform | Freeze |
|---|---:|---:|---:|
| Direct passage fit | 68.97% | 71.38% | 72.86% |
| Isolated probe on whole passage | 50.40% | 50.82% | 50.24% |
| Re-encode greedy text | 74.58% | 71.97% | 65.12% |
| Give the event location | 73.61% | 73.96% | 51.25% |
| Store four true children | 86.04% | 77.49% | 77.59% |
| Isolated event | 97.00% | 97.86% | 94.54% |
| Original F263 readout on expanded packets | 68.46% | 57.23% | 49.85% |
| Assisted two-query assignment | 80.27% | 85.84% | 54.17% |

Four true children cost 4,096 bytes. The last row promises that
the two queries use the same object and each must take a different
answer. That extra information is unavailable in an ordinary
request. See [F300](../00300-subword-unfold/README.md) for the
underlying comparisons. The result file contains all position,
actor, grammar, marker, error and damaged-fit breakdowns.

## Reproduce

Use [the listed inputs](Makefile). Preflight initially required
equal reuse of isolated string rows. At position one the sentence
has no leading space and occurs twice. In the other three
positions it shares a form used six times. Corrected that check
and added a regression test before scoring. Full passage counts
remain uniform. Nine tests, archived probe replay, fresh scoring,
independent CPU recount and both shared suites passed. The closed
exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00290-subword-roletransfer.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
