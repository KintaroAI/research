# F00048 · One tree of local predictors

**Complete · Stopped at the first test · 2026-12-27** · [Plan](../tasks/00035-suffix-tree.md) · [Code](../dev/suffix_tree.py) · [Audit](../dev/check_suffix_tree.py) · [Makefile](Makefile)

**Longer context hurt Shakespeare before the second text even arrived.**
After one pass on Shakespeare, the four-character branches scored 2.5270
and the eight-character branches 2.9197. The final eight-character tree
averaged 2.3076 across both sources. The stop was 2.2419. No mixed tests ran.

[Follow a real prediction](/home/user/data/research/llm-fundamentals/exp_00048/comparison.html) · [Scores and counts](/home/user/data/research/llm-fundamentals/exp_00048/summary.json)

## Branches and messages

Start with a uniform prediction over the 26 lowercase letters and space. Each
observed ending gets its own next-character counts. On the way from zero
through eight preceding characters, read one ending at each length. If the
current ending had T examples, D distinct answers, and C examples with this
answer, replace its parent's probability p with `(C + D p) / (T + D)`.
An unseen ending keeps the parent prediction. One previous example is
enough to give a local branch half of the probability mass. Each depth
uses the same training positions. Overlapping branches can therefore give
the same rare example repeated influence.

We count 786,425 windows once per source, Shakespeare (S) then GPT-4
TinyStories (G), without inserting a training window across their boundary.
The implementation aggregates counts by sorting integer keys per level.
Merging the second source adds its counts to the old ones. The tests
verify that the result equals counting the pooled material. A predictor
does not see source or switch information.

## Pure tests

All numbers are bits per character. Lower is better. Each test has 65,529
positions from [F00042](../00042-small-networks/README.md). Flat uses
only the specified length and adds 0.1 to each answer. The last two rows
give every training observation four times its original count, the number
of presentations in the neural comparison.

| Model | S before G | S after G | Change on S | G before G | G after G |
|---|---:|---:|---:|---:|---:|
| Flat four | 2.4689 | 2.5139 | +0.0450 | 2.5683 | 1.7189 |
| Flat eight | 3.6623 | 3.5860 | -0.0764 | 3.9853 | 2.1811 |
| Tree four | 2.5270 | 2.5892 | +0.0621 | 2.5618 | 1.7008 |
| Tree eight | 2.9197 | 3.0063 | +0.0867 | 3.1824 | 1.6088 |
| Flat four ×4 | 2.5187 | 2.5715 | +0.0528 | 2.6287 | 1.7122 |
| Tree eight ×4 | 3.8186 | 3.8718 | +0.0531 | 4.2113 | 1.9508 |

The eight-level tree improved over a flat eight-character table on both
tests. Blindly counting every exposure four times made this tree worse on
both. The one-pass flat four table beat the tree on S. On G a longer
history helped. The saved final predictions show a minimum at length four
on S (2.5892) and six on G (1.5331). These are descriptive scores on open
tests. We did not use the source label to choose a length.

At length eight, 37,329 S positions had a previously seen context. In
9,312 of those positions the correct continuation had never followed it.
The corresponding counts on G were 55,974 and 5,665. A useful next change
is to give the shorter prediction more influence when coverage is sparse.

## Costs and verification

The nine levels store 38,836,401 bytes of array data after both passes,
including 543,377 observed contexts of length eight. This figure excludes
the array headers, temporary working memory and the Python runtime.
The archive keeps the arrays and probe costs. Exact endings can reveal
text fragments even though the model carries no separate replay log.

Run `make test run verify page OUT=/tmp/suffix48` with F00042, F00046
and F00047 archived. All 15 tests passed. The CPU repetition reproduced
all arrays and scores. A separate literal-string counter rebuilt every
answer probability at 128 sampled positions per source for all six
estimators, with maximum absolute loss difference below 1.5 × 10⁻¹⁴ bits.
The four-pass flat results reproduced F00042 exactly. The mixed-stream
checks, including their parity comparisons, were skipped at the early stop.
