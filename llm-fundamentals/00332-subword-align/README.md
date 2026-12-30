# F332 · Contrast, predict or combine?

**Complete · Missed the two-panel criterion** · [Plan](../tasks/00320-subword-align.md)
· [Training](../dev/subword_twinloss.py) · [Losses](../dev/align_objectives.py)
· [Measures](../dev/align_probe.py) · [Tests](../dev/test_subword_twinloss.py)
· [CPU recount](../dev/audit332.py)

**The best forecast and the best search came from different objectives.**
A copying tree that directly compared neighboring branches scored
22.53% and 25.39% on two eight-choice word panels. Adding prediction
of the teacher pushed recognition of a hidden neighbor to 52.23%
and reduced search on both panels.

## Compare the same messages

[F327](../00327-subword-sibling/README.md) showed that a teacher
could help predict the next span without organizing the 128-coordinate
search key by word group. Here 32 clean blocks of 64 subwords each
supply 64 pairs of neighboring 16-ID siblings. Compare every left
key to every right key. Add symmetric cross entropy for finding
the actual partner in both directions, with temperature 0.1 and
weight 0.1. Use the same shared tree to reconstruct altered text,
replacing eight IDs in every block. Replay F327's 8,192 batches and
initial state from F314. Labels only enter evaluation.

* **Unpaired** displaces the right keys by one whole block.
* **Paired** uses the actual neighbors.
* **Mixed** adds F327's directional prediction of a moving teacher
  at weight one. The two objectives share a key.
* **Copy** and **Sibling** reopen F327's original copying and
  copying-plus-prediction models. Those two cost no new fitting here.

| Training | F313 | F328 | Top ten on F328 | Find hidden mate | Exact 64-ID root |
|---|---:|---:|---:|---:|---:|
| Copy | 12.50% | 13.41% | 8.76% | 12.46% | 95.70% |
| Sibling | 12.63% | 11.33% | 10.99% | 39.49% | 94.14% |
| Unpaired | 12.24% | 12.24% | 9.36% | 12.60% | 95.51% |
| **Paired** | **22.53%** | **25.39%** | **22.80%** | 12.26% | 92.29% |
| **Mixed** | 18.36% | 21.61% | 17.67% | **52.23%** | 90.92% |

[F313](../00313-subword-filtered/README.md) and
[F328](../00328-subword-fresh/README.md) each have 768 natural
excerpts, 32 nouns and eight groups. They use different words and
groups. Exact return after finding a related word gave the same
rates in these two columns. Replacing the noun with “thing” reduced
Paired to 16.80% and 17.45%. Pooled precision counts related excerpts
among the closest ten from 372 different-word alternatives, with
a 9.68% chance rate. Hidden-mate recognition compares predictions
with actual standardized teacher targets among eight alternatives.
The directional predictor receives no training signal in Copy, Unpaired
and Paired, so those rows do not measure what a trained probe might extract.

## Tradeoffs

The requirement was 25% on both local panels. Paired missed this
on F313. Against Paired, Mixed lost 4.17 points [0.65, 7.68]
on F313 and 3.78 [0.65, 7.16] on F328. Its key effective dimension
was 9.51 versus 14.26 on F313. Shared objectives might compete
for directions in the same key. This test does not establish why.
A different target, weighting or separate projections might help.

On 2,048 held-out passages Paired restored 99.85% of individual IDs
and Mixed 99.82%. Their exact whole-passage rates were 3.42 and 4.79
points below Copy, within the five-point limit. None of these readers
restored a single earlier F314 root perfectly. All rates use the
same 1,024-byte FP16 message format. A 128-coordinate FP16 key uses
another 256 bytes if cached separately. [F331](../00331-subword-neighborhood/README.md)
achieved 35.94% pooled precision with a separate 18-byte retrieval key.

The 95% intervals describe 5,000 resamples by complete passage or by
whole gallery within orientation. One training start, two open panels
and one domain. No closed exam. The shifted control makes improved
search from paired training credible even though the absolute gate
failed. There is no evidence that simply adding this predictor at
weight one makes a better general-purpose search key.

## Verification

Code `3458f592` and `611ee8ab` · `exp/00332` · [Results](/home/user/data/research/llm-fundamentals/exp_00332/001_align/verified.json).
Use the 3090 and F257, F313, F314, F327 and F328 archives. The first
preflight attempt preceded F327 verification and stopped on the missing
file. After F327 passed replay, qualification matched its starting state,
controls and stream. Tests, complete suites, replay and independent CPU
checks of stored predictions, losses, neighborhoods and intervals passed.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json against the requirements and admit before fitting.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
