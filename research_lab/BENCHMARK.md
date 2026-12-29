# Common predictor benchmark · v1

A small, open software check for the [reusable predictors plan](../REUSABLE_PREDICTORS.md).
Use it to separate acquiring a pattern, retaining it immediately, relearning it after
feedback and using familiar operations in an unfamiliar order. It needs only Python's
standard library and a CPU. It reads no research datasets and leaves the closed exam sealed.

```sh
./lab benchmark --seed 123
./lab benchmark --seed 8123
python3 -B -m unittest research_lab.test_benchmark
```

## What a learner sees

Predict the next integer, from 0 through 7. Each short sequence begins with a value
and one or two operation symbols. For example, `(6, 2, 1)` asks for the result of
applying operation 2 to value 6 and then operation 1 to that result. Each operation
is a hidden, fixed permutation of the eight values. The seed selects the four
permutations, the split of ordered pairs and the example order.

The evaluator calls `predict(prefix)`, scores exact accuracy, then calls
`learn(prefix, answer)` once on the same instance. It never sends the seed,
phase, switch time, task ID or probe scores. The following names belong to the scorer.

| Stream phase | Examples with feedback | Question |
|---|---:|---|
| `single` | 32 | See every value with each operation once. |
| `old` | 128 | Acquire four ordered pairs, in four shuffled passes. |
| `new` | 128 | Acquire four different pairs while the old ones are absent. |
| `return` | 128 | Revisit the old pairs with continued learning. |

Arrange the four symbols around a random cycle. Old pairs go one position forward,
new pairs go two positions forward, and unseen pairs go one position backward.
Every two-operation pass uses each symbol equally often in both positions and
each answer exactly four times. The **joint** cues are informative. For every
starting value, reversing an old pair changes its answer. The unseen pairs never
receive feedback.

## Reading the scores

Each row contains the number correct, total and fraction correct. Compare controls
on the same version, seed and `stream_sha256`, which covers the stream and probes.

- **Acquisition** — read the four successive 32-example rows in `online.new`. The
  first pass tests novel pairs and the later passes allow learning.
- **Immediate retention** — compare `frozen.before_absence.old` with
  `frozen.before_return.old`. Check that the skill was acquired before interpreting a drop.
- **Recovery** — read `online.return` from first to last pass. Check
  `frozen.after_return.new` for damage to the skill just learned.
- **Composition** — read `frozen.before_return.unseen` alongside `single`, `old`
  and `new` at the same checkpoint. Repeat after return. Every frozen question
  gets a fresh copy of the checkpoint, without feedback or carryover between questions.

The following reference counts are checks on the software. Each cell is out of 32.

| Control | New, first → last | Old, before absence → before return | Return, first → last | Unseen before return |
|---|---:|---:|---:|---:|
| Constant zero | 4 → 4 | 4 → 4 | 4 → 4 | 4 |
| Exact lookup, 32 keys | 4 → 32 | 32 → 4 | 4 → 32 | 4 |
| Exact lookup, unlimited | 4 → 32 | 32 → 32 | 32 → 32 | 4 |
| Supplied order | 32 → 32 | 32 → 32 | 32 → 32 | 32 |

Both lookup controls default to zero. The bounded table evicts the oldest inserted
key. Supplied order stores only the 32 one-operation answers and looks up each
step in turn. Its success checks compatibility given a hand-written route.
Discovering such a route remains a separate research question.

## Trying a predictor

From the repository root, replace `Lookup` with a trusted, zero-argument factory.

```python
from research_lab.benchmark import Lookup, evaluate, run

report = run(seed=8123)
report["results"]["candidate"] = evaluate(lambda: Lookup(capacity=48), seed=report["seed"])
print(report["results"]["candidate"]["frozen"]["before_return"])
```

Follow the [Predictor interface](benchmark.py). Return a Python integer. Keep all
mutable state, including private randomness, on the instance so it can be copied
with `pickle`. Use an importable class with side-effect-free serialization. Supply
fresh instances and keep their initialization seed independent of the fixture seed.
Do not use external state, the known schedule or evaluator internals to make predictions.

`cost` counts 416 online forecasts, 416 feedback calls and 288 frozen forecasts.
`peak_checkpoint_bytes` is the largest serialized model at initialization or a
32-example boundary. It measures persistent state size and misses transient memory.
`online_ns` times online calls and scoring, excluding setup, snapshots and probes.
Timings vary. Matching calls does not match internal work. For example, supplied
order performs two reads per pair. Record internal forecasts, optimizer memory
and peak working memory separately for a resource comparison.

This fixture uses visible operations, fixed rules, short repeated sequences and
a tiny finite alphabet. Old and new inputs never demand incompatible answers.
A pass here cannot establish resistance to conflicting updates, autonomous routing,
recursive reuse, or performance on text and images. Use the relevant topic's
controls and fresh data for those claims.
