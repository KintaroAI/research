# F317 · Can an old edit change a new summary?

**Complete · Local edits work, borrowed edits miss**
· [Plan](../tasks/00305-subword-borrow.md)
· [Frozen readers](../dev/subword_borrow.py)
· [Tests](../dev/test_subword_borrow.py) · [Audit](../dev/audit317.py)
· Sources `cc6ad037`, `024fdb27` · `exp/00317`
· [Results](/home/user/data/research/llm-fundamentals/exp_00317/001_borrow/verified.json)

**Uniform changed exactly the requested noun in 99.57% of
sentences using its own direction. The earlier reader's change
worked in only 3.20%.** The reader with a frozen text table
retained more of the original direction, achieving 48.83%.
Neither met the transfer target.

## One fixed change, different writers

Use [F288](../00288-subword-edits/README.md)'s original 2,560
reference and 2,560 evaluation sentences at eight subwords each.
For a change like dog to cat, average 64 paired message differences
with the noun in the same position. Add the difference to a
new sentence, normalize both slots, and give the frozen reader
only the resulting 1,024 bytes. All seven other IDs must stay
correct. One shared FP64 difference costs another 4,096 bytes.

The old reader is [F259 Mean](../00259-subword-slots/README.md).
Trainable parameters stayed fixed here. F263 Mean had continued
training on longer spans. [F296 Uniform and Freeze](../00296-subword-prevention/README.md)
had done the same with one random substitution per 64 IDs or a
frozen word table. We know the source word and its position.
The test asks whether these externally measured edits transfer.

| Reader | Intact | Own edit | Different position | Analogy | Old edit | Old message, IDs |
|---|---:|---:|---:|---:|---:|---:|
| F259 Mean | 100% | 100% | 0.35% | 0% | 100% | 100% |
| F263 Mean | 87.50% | 87.07% | 0% | 0% | 0.63% | 5.33% |
| Uniform | 100% | 99.57% | 2.46% | 0% | 3.20% | 10.12% |
| Freeze | 99.92% | 97.97% | 1.05% | 0% | 48.83% | 7.33% |

All columns except the last require exact sentences. The
last sends the complete old packet as is. None of the three
recursive readers recovered even one entire old sentence.
F263 Mean still failed intact eligibility because it lost Kate.
Uniform and Freeze cleared both intact and local edit screens.
No evaluation sentence appeared verbatim in F257 training.

## How much of a change survived?

| Recipient | Mean direction cosine | Correct noun | Exact at position 4 | Exact at position 5 | New damage elsewhere |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.213 | 4.53% | 0% | 6.41% | 28.71% |
| Freeze | 0.498 | 61.45% | 53.75% | 43.91% | 20.43% |

The inverse borrowed direction never recovered a complete
target. The unrelated direction recovered zero for Uniform
and one for Freeze. The 95% paired interval for borrowed
minus own was [−99.92, −92.07] points for Uniform and
[−68.63, −32.03] for Freeze. Both miss the five-point
tolerance. Use 5,000 crossed resamples over groups, names
and endings. The two recipients differ in pretraining updates
and representation quality. This small test gives no evidence
of portable analogies or position-independent concepts.
[F318](../00318-subword-align/README.md) tests a map across readers.

## Reproduce

Use the [3090 inputs](Makefile). Original F288 panel packets
reproduced exactly. On 2,048 archived natural IDs per writer,
Uniform differed from the other card once, Freeze twice.
Both had 256 different packets. Four tests, byte and choice
replay, independent CPU scoring and both shared suites passed.
The audit initially looked for Freeze among the F288 controls
because its name also starts with F. Kept that attempt and
repeated with an explicit list. Only the setup digest changed.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00305-subword-borrow.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
