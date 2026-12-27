# F00057 · Which branches change the forecast most per byte?

**Complete · Improvement passed, retention missed · 2026-12-27** · [Plan](../tasks/00044-branch-value.md) · [Code](../dev/branch_value.py) · [Audit](../dev/check_branch_value.py) · [Makefile](Makefile)

**Ranking endings by how much they change the prediction recovered 75% of
the loss that frequency pruning introduced.** With a tenth of the count
storage, tree loss fell from 1.98924 to 1.88323 bits per character. The
full tree reached 1.84785. The remaining cost of **0.03538** exceeded
our 0.03 limit. Both blends with frozen Transformers missed that limit too.

**Shorter matches often sufficed.** Exact eight-character matches fell
from 23.22% of positions under frequency pruning to 11.03% under the new
rule. Yet loss improved on every probe with every prediction method.

[Inspect the predictions and storage](/home/user/data/research/llm-fundamentals/exp_00057/comparison.html)
· [All scores](/home/user/data/research/llm-fundamentals/exp_00057/summary.json)
· [Selection](/home/user/data/research/llm-fundamentals/exp_00057/selection.json)
· [Retained tree](/home/user/data/research/llm-fundamentals/exp_00057/retained.npz)
· [Audit results](/home/user/data/research/llm-fundamentals/exp_00057/audit.json)

## One change to the storage rule

[F00056](../00056-prune-counts/README.md) kept contexts observed at least
29 times. Here every observed ending from one to eight characters competed
for the same 3,883,640-byte budget. The root cost 337 bytes and always stayed.
For each other ending, take its full-tree forecast p and the forecast q
obtained by dropping its oldest character. Both give probabilities for 26
lowercase letters and a space.

```text
value = observations × sum_i p_i log2(p_i / q_i) / packed bytes
```

A frequent context that barely changes the forecast can lose to a rarer
one with a more distinctive answer. This score measures how much the two
distributions disagree. It cannot tell whether the added detail will help
on new text. Each context costs 13 bytes plus 12 per observed successor.
Rank globally by decreasing value, breaking ties by shorter history and
then lower context ID. Stop at the first record that does not fit. The
final one cost 49 bytes and left 94 free. The next would have cost 193.

The ranking used [F00048](../00048-suffix-tree/README.md) training counts
only. Selection, ranking and packed records were saved before reading probe
scores. Prediction kept [F00049](../00049-cautious-branches/README.md)'s
smoothing. Begin at a uniform distribution. At each retained context add
its successor counts to the shorter forecast weighted by eight times the
number of distinct successors, then normalize. A dropped context contributes
nothing. A retained child inherits the nearest surviving shorter forecast.
No weights or counts were trained here.

## An ending with a missing parent

Open the viewer on the first skipped parent in the earlier Shakespeare
probe. The preceding text is `ta·good·`, where a dot represents a space.
The next character is **m**. The histories `good·` and `·good·` each
occurred 753 times, including 70 instances followed by m. The first changed
the shorter forecast enough to stay. The second added little and was dropped.

The longer `a·good·` stayed. Of its 98 occurrences, only two led to m.
It inherited the 8.801% probability from `good·`, skipped the discarded
step, and lowered the answer probability to 5.970%. Frequency kept all
three and ended at 6.199%. This particular forecast cost 0.05440 bits
extra. The viewer also includes the largest gain and loss on each probe
and its first scored target, all selected for illustration after evaluation.

## Same open probes and quality limits

The four [F00054](../00054-tree-after-learning/README.md) probes cover
earlier and additional held-out Shakespeare (S) and GPT-4 TinyStories (G).
Each earlier probe has 512 rows and each additional one 256. We score
targets 8 through 128 of each 129-character row, giving 185,856 positions.
Rows use true preceding characters. The two blends mix 75% tree probability
and 25% of [F00053](../00053-long-absence/README.md)'s frozen Winner pair.
SG learned Shakespeare first and GS learned TinyStories first. The pair
conditions on the 27 characters and updates its causal mixture from every
observed target, even the first seven per row. It begins neutral once per
probe.

Mean loss in bits per character gives each probe the same weight. Positive
savings favor value over frequency. Positive cost is the penalty versus full.

| Prediction | Full | Frequency | Value | Saved vs frequency | Cost vs full |
|---|---:|---:|---:|---:|---:|
| Tree | 1.84785 | 1.98924 | 1.88323 | 0.10602 | 0.03538 |
| Blend SG | 1.79271 | 1.92570 | 1.84160 | 0.08411 | 0.04888 |
| Blend GS | 1.78384 | 1.91415 | 1.83018 | 0.08397 | 0.04634 |

Every method passed the required improvement of at least 0.02 on average
and no loss above 0.01 on any test. The smallest gain across all 12
comparisons was 0.07825. All three methods missed the 0.03 retention
limit on the mean and the 0.05 limit on the earlier TinyStories probe.
The table gives every individual cost versus full.

| Probe | Tree | Blend SG | Blend GS |
|---|---:|---:|---:|
| Earlier Shakespeare | 0.02327 | 0.04561 | 0.04289 |
| Earlier TinyStories | 0.05137 | 0.05531 | 0.05301 |
| Additional Shakespeare | 0.02123 | 0.04534 | 0.04284 |
| Additional TinyStories | 0.04564 | 0.04928 | 0.04662 |

## Where the bytes went

| Tree | Packed bytes | Contexts | Successors | Mean matched depth | 8-character hits | Shortened |
|---|---:|---:|---:|---:|---:|---:|
| Full | 38,836,401 | 1,200,873 | 1,935,421 | 7.374 | 133,028 | 0 |
| Frequency | 3,849,393 | 43,149 | 274,038 | 5.725 | 43,161 | 133,140 |
| Value | 3,883,546 | 72,574 | 245,007 | 5.473 | 20,504 | 151,920 |

Value spent 34,153 more bytes than frequency, within the same cap. It kept
more contexts with fewer different successors. The two rules shared 27,962
contexts. Value kept 44,612 additional ones below the frequency cutoff
and dropped 15,187 that met it. Of the retained contexts, 8,857 had a
missing immediate parent. Such a gap appeared on 22,737 scored paths.
Shortened counts positions whose longest match became shorter than in full.
The viewer breaks down bytes, contexts and successors at every depth.

## Rare histories

These groups use the **original** training count of the exact eight-character
history. Each observed position contributes once, including repeated
histories. The table shows the tree alone. The viewer also shows both blends.
These are diagnostic slices, outside the decision.

| Training count | Positions | Full | Frequency | Value | Saved vs frequency | Cost vs full |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 52,828 | 2.42359 | 2.58417 | 2.46529 | 0.11889 | 0.04169 |
| 1 | 17,500 | 1.82037 | 2.06166 | 1.90314 | 0.15852 | 0.08277 |
| 2 to 3 | 19,043 | 1.69517 | 1.91376 | 1.77308 | 0.14068 | 0.07791 |
| 4 to 7 | 19,941 | 1.63631 | 1.84691 | 1.69150 | 0.15541 | 0.05519 |
| 8 or more | 76,544 | 1.58017 | 1.64840 | 1.58618 | 0.06222 | 0.00601 |

The prespecified singleton group gained 0.15852 against frequency. Neither
pruned model retained an exact eight-character match at **any** of those
17,500 test positions. That gain came entirely from the shorter predictions.
These positions also had the largest remaining penalty against the full tree.

## Scope and reproduction

The byte count covers the five inference arrays at each depth. It excludes
neural weights, file containers and temporary ranking space. The complete
count tree was built first. A useful future test would estimate the value
against the nearest retained parent, since removing an intermediate context
can change the benefit of its child. No such adjustment was made here.
The probes come from two familiar sources and have appeared in development.

Run from this directory with the topic environment and archived inputs.
Set `ROOT` to change the data location. The original used CPU only with
up to three threads.

```sh
make test
make run OUT=/tmp/F57-copy
make verify OUT=/tmp/F57-copy
make page OUT=/tmp/F57-copy
```

The [tests](../dev/test_branch_value.py) include exact budget edges,
ordering ties and missing parents. All 24 checks passed. Reproduction
compares the [ranking arrays](/home/user/data/research/llm-fundamentals/exp_00057/ranking.npz),
retained record bytes, frozen forecast digests and every reference score.
An independent calculation aggregated unseen answers analytically and
rechecked all 1,200,872 nonroot scores. Maximum difference was below
1.14 × 10⁻¹³ and the retained set was identical. A recount from literal
training text verified every target, with maximum loss discrepancy below
1.78 × 10⁻¹⁵ bits. All 16 viewer examples were checked against the data.
