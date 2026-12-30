# F321 · Does arbitrary-symbol practice repeat?

**Complete · Copying gain repeated**
· [Plan](../tasks/00309-subword-repeat.md)
· [Study](../dev/subword_repeat.py)
· [Tests](../dev/test_subword_repeat.py)
· [Audit](../dev/audit321.py)
· Code `499d379f` · `exp/00321`
· [Results](/home/user/data/research/llm-fundamentals/exp_00321/001_repeat/verified.json)

**The new pair improved from 55.37% to 91.02% exact passages.**
Random fixed 758 passages that Plain missed and broke 28 that Plain
got right. The gain survived a different initialization of the new
tree rows, a new training sequence and different report offsets.

## Repeat only the recursive phase

Start both arms from the original [F259 Mean](../00259-subword-slots/README.md)
eight-ID leaf checkpoint. Seed 3211 changes the level and expansion
queries. Seed 3212 draws 960,000 training starts, identical for both
arms. Plain uses the natural text. Random replaces eight distinct
positions per passage with uniform draws from 10,000 text IDs
using seed 3213. The altered inputs are also the targets. Both
trained 30,000 updates with identical rates on the 4090, taking
about 630 seconds each. Other jobs overlapped.

## Open the same new passages with four writers

Start at offsets 768i + 384 in the open report. All 2,048 clean
64-subword passages were distinct, disjoint in position from the
original 2,048 and absent as complete rows there. They may share
stories, words or training text. Discard children and reopen from
two FP16 vectors alone at each depth. The 64-subword root still
costs 1,024 bytes versus 112 bytes of packed input.

| Reader | Exact 8 | Exact 16 | Exact 32 | Exact 64 | Passages / 2,048 | Correct IDs at 64 |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 95.41% | 90.97% | 82.96% | 55.37% | 1,134 | 98.59% |
| Random | 99.99% | 100% | 99.95% | 91.02% | 1,864 | 99.81% |
| Archived [Mean](../00263-subword-recursion/README.md) | 95.29% | 90.93% | 82.64% | 49.56% | 1,015 | 98.30% |
| Archived [Eight](../00314-subword-dose/README.md) | 99.99% | 99.99% | 99.83% | 90.14% | 1,846 | 99.80% |

Random's primary whole-passage improvement was +35.64 points
[33.45, 37.84]. The token gain was +1.22 [1.14, 1.31].
Replacing either slot left 50.61–50.63% of the tokens correct,
both left 1.43%. All predeclared requirements passed. The
archived pair on these same positions improved by 40.58 points
[38.33, 42.82], fixing 857 passages and damaging 26.

The 95% intervals use 5,000 paired resamples of passages. Both
comparisons share the tokenizer, leaf pretraining and corpus.
This is a second recursive training order. Long-term retention,
prediction and the mechanisms behind the copying gain remain
separate questions.

Five tests, identical starts within the pair, unchanged original
inputs for Plain, optimizer controls, original archive replay,
terminal predictions, independent CPU audit and both shared
suites passed. No new parameters are needed at inference.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00309-subword-repeat.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
