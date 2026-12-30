# F307 · Find one animal story inside a mixed root

**Complete · Full expansion passed, early choice failed**
· [Plan](../tasks/00295-subword-descent.md)
· [Study](../dev/subword_descent.py) · [Choices](../dev/descent_probe.py)
· [Tests](../dev/test_subword_descent.py) · [Audit](../dev/audit307.py)
· Sources `e8683471`, `539dbf03` · `exp/00307`
· [Results](/home/user/data/research/llm-fundamentals/exp_00307/001_descent/verified.json)

**One root retained enough information to find a related animal
about as often as four separate packets.** The cost of merging
showed up when opening the chosen snippet. Exact returns dropped
from 44.64% to 31.72%.

## Four destinations, all inside one message

Take [F303](../00303-subword-samepacket/README.md)'s 336 questions.
For each 16-subword snippet, place its four possible partners in a
64-ID passage. For example, a query containing “puppy” competes
against passages about a cat, dog, rabbit and horse, each from a
different story. The question is which quarter contains the dog.
Repeat in every order. Use a single 1,024-byte message for the
entire passage and supply no children to its reader.

Start with [F289 Both](../00289-subword-preserve/README.md).
Expand into two 32-ID messages, then four 16-ID messages.
Apply the frozen projection to the generated children, search
by cosine to the query, and read the selected child through the
same frozen decoder. Stored uses the four original 16-ID packets.
Retyped opens all four children as text, then encodes them anew
before comparing. All rates include every query.

| Access | Correct location | Also correct animal ID | Also exact 16 IDs |
|---|---:|---:|---:|
| Stored | 49.70% | 49.40% | 44.64% |
| Expanded | 50.31% | 48.41% | 31.72% |
| Retyped | 46.07% | 45.50% | 31.01% |
| Choose one half first | 44.16% | 42.31% | 27.48% |
| Random half, choose inside | 35.44% | 34.23% | 22.54% |
| Given correct half | 70.88% | 68.46% | 45.09% |
| Uniform over all four | 25.00% | 24.07% | 15.88% |

Full expansion found 50.31% [44.70, 56.30], including 50.94% and
49.68% in the two directions. Across positions it ranged from
48.12% to 52.23%. Replacing the animal words on both sides with
“pet” gave 26.80%. The paired difference versus Stored was +0.61
points [−1.95, 3.41]. Exact detail available at the right address
fell from 87.20% to 63.52%. The joint score fell by 12.92 points
[8.82, 17.06]. This is conditional access inside one root with
four familiar pairs and artificial concatenations.

## What if we choose an early branch?

With the same projection on the predicted 32-ID nodes, the right
half won 62.34% [59.25, 65.43]. Committing to that half lost
6.15 points [2.70, 9.77] in final address accuracy and 4.24
[1.72, 7.01] in joint returns. Both policies scored four nodes.
The early choice allows skipping one of the two expansions from
32 to 16. The projection had no explicit 32-ID retrieval training.
[F308](../00308-subword-second/README.md) tests a selective second
expansion.

Mean, trained for recovery, scored 23.72% address and 18.17%
joint after full expansion. Next, trained for retrieval without
reader protection, scored 53.72% and zero. Intervals use 5,000
paired draws of 42 galleries within orientation. All 24 orders
remain together. Four separate roots cost 4,096 bytes, one
root costs 1,024 and 64 original 14-bit IDs cost 112. The
experiment simulated branch costs and measured no timing gains.

## Reproduce

Use the 4090 and the [listed inputs](Makefile). The first setup
check detected 76 differing bytes in the short final projection
batch. Padded to F303's 256-row batches and reran before admission.
Six tests, physical message checks, earlier rankings, full replay,
independent CPU recount and both shared suites passed. The closed
exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00295-subword-descent.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
