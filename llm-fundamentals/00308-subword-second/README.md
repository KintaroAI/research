# F308 · When should the reader open a second branch?

**Complete · Joint requirement missed**
· [Plan](../tasks/00296-subword-second.md)
· [Study](../dev/subword_second.py) · [Tests](../dev/test_subword_second.py)
· [Audit](../dev/audit308.py) · Source `5c547724` · `exp/00308`
· [Results](/home/user/data/research/llm-fundamentals/exp_00308/001_second/verified.json)

**Opening the other half for close calls gave 30.47% correct
addresses with exact text. Opening both every time gave 30.67%.**
The rule beat random reopening on that measure. The separate
advantage in locating the right snippet was uncertain.

## Make a local decision

Replay [F307](../00307-subword-descent/README.md). Calibrate
the median score gap between the two predicted 32-ID messages on
14 galleries, ignoring the answers. Evaluate on the other 28.
Always explore the better half. When the two half scores differ
by at most the frozen threshold, explore the other half too.
Choose the highest-scoring explored child. Each gallery has eight
queries in 24 orders. Keep all 192 decisions together. These are
the same open cases as F307, with a new split.

| Rule on F289 Both | Open twice | Location | Location and exact text |
|---|---:|---:|---:|
| Stop after one | 0% | 41.69% | 26.49% |
| Half gap, first quartile | 26.00% | 44.31% | 28.42% |
| Random at primary rate | 54.56% | 45.84% | 28.77% |
| Half gap, median | 54.56% | 47.28% | 30.47% |
| Half gap, third quartile | 79.69% | 49.05% | 30.88% |
| Always open both | 100% | 49.29% | 30.67% |
| Child gap, median | 57.50% | 47.47% | 29.35% |
| Low best child, median | 54.84% | 48.36% | 30.39% |
| High rival half, median | 54.65% | 46.74% | 29.95% |

For the primary rule, opening twice rescued the location on 11.20%
of all cases and lost it on 5.60%. A second look can introduce
a more convincing wrong answer. Choosing openings with hindsight
could reach 58.30% location or 37.24% joint return at this budget.
Each of those upper estimates uses its own answer labels.

## Which advantages survived comparison?

With 5,000 paired draws of whole galleries within orientation,
the primary differences versus random openings were +1.45 points
[−0.10, 2.97] on location and +1.70 [0.55, 2.84] on joint return.
Matching the random rate inside each gallery gave +1.40 [−0.07,
2.83] and +1.60 [0.52, 2.68]. Versus full opening they were
−2.01 [−3.78, −0.28] and −0.20 [−1.62, 1.15]. Neither the primary
nor any secondary rule cleared all requirements. The Next reader
never returned a whole correct snippet. Mean remained near or
below chance on location.

This policy requires 2.55 internal expansions on average compared
with three for full opening. It also needs 5.09 node comparisons
versus four because full opening can skip scoring the halves.
The extra work to decode the selected text is unchanged. All
computations replay saved branches. No latency claim follows.

## Reproduce

Four tests, the unseen-score intervention, replay of both F307
paths, fresh evaluation, independent CPU recount and both shared
suites passed. No model training or closed exam. Use the [listed
archives](Makefile) and run

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check [requirements](../tasks/00296-subword-second.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
