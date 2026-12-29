# F195 · Good nearby predictions hid a loss of names

**Negative · 29 December 2026** · Source `exp/00195` · Code `46d12917` · [Plan](../tasks/00183-tree-recall.md) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00195/001_recall/verified.json)

**The two Tree checkpoints followed only 13 and 3 of 128 medium
name changes.** The corresponding Dense checkpoints followed
95 and 98. Erasing the Tree summaries gave 14 and 3. Preserving
precise details is still a problem at the larger training length.

## One change, two answers

In a story mentioning Lily twice, replace the first mention
with Lucy. Use the reader to score both complete continuations
at the second mention. It earns a point only by favoring Lily in
the first version and Lucy in the second. The same rule applies
to all eight name pairs. Counts below are out of 128 per gap,
with starts 1461 / 1462. The maximum gap is bounded by the old
2,048-byte fixtures. All models use a native 8,192-byte forward
pass including padding and the original empty attention slots.

| Model | 0–127 | 128–255 | 256–511 | 640+ | Medium balanced accuracy | Medium median effect in bits |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 128 / 127 | 122 / 122 | 95 / 98 | 33 / 41 | 87.11% / 88.28% | 8.053 / 10.179 |
| Tree | 128 / 128 | 110 / 110 | 13 / 3 | 0 / 0 | 55.08% / 51.17% | 0.804 / 0.249 |
| Tree erased | 128 / 128 | 110 / 110 | 14 / 3 | 0 / 0 | 55.47% / 51.17% | 0.800 / 0.251 |

Balanced accuracy scores each version independently with half
credit for ties. Effect averages each story's two log odds in favor
of the supplied name. Median is over stories. Tree achieved 13.68%
and 3.06% of Dense's paired count, below the 80% goal. Its paired
gain over erasure was −0.78 points [−2.34, 0] and 0 [0, 0] using
5,000 paired draws, percentile 95% intervals conditional on the
trained models. Local blocks can propagate signals between layers.
The 640+ scores are descriptive. These open stories were already
used by [F158](../00158-normalized-name/README.md).

## Checks and reproduction

[Driver](../dev/tree_recall.py) · [CPU tests](../dev/test_tree_recall.py) · [Independent scorer](../dev/check_story_name.py) · [Makefile](Makefile).
Use F157, F158 and F161 archives and the original TinyStories
data01.json. Run `make test preflight`, review admission, then
`make run verify` on the 4090. No fitting or closed exam.

Four 100k checkpoints, 3,215,872 parameters each. Checkpoint and
input hashes matched, both constructions agreed on all 544 cases
and all four readers passed every one of 32 separate near controls.
Both Dense starts passed the 80/128 gate. Causal and padding edits
changed no earlier score. The verification forward passes with
independent CPU log-probability aggregation agreed within 1e-6 on
every score, including Tree erasure. Known, reversed and prior-only
answers, three CPU tests and both topic test runs passed.

Next compare training with a preserved key plus the remaining mean
against two means and a random exception under the same slot budget.
