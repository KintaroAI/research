# F320 · Can one tree read both old and new messages?

**Complete · Old marker recovery passed**
· [Plan](../tasks/00308-subword-tworeaders.md)
· [Study](../dev/subword_tworeaders.py)
· [Tests](../dev/test_subword_tworeaders.py)
· [Audit](../dev/audit320.py)
· Code `af22189b` · `exp/00320`
· [Results](/home/user/data/research/llm-fundamentals/exp_00320/001_tworeaders/verified.json)

**The new tree can read 7,727 of 7,808 original markers.**
Training the same tree without practice on old messages recovered
36. The cost was 56 fewer exact 64-subword passages out of 2,048
and an extra frozen writer during training.

## Protect the old reader during growth

Use [F314 Eight](../00314-subword-dose/README.md)'s initialization,
30,000 updates, 960,000 blocks and eight random replacements
per 64 training IDs. Copy those altered texts. Also send the
same inputs through a frozen copy of the original [F259
Mean](../00259-subword-slots/README.md) writer. Add 0.25 times
the live reader's cross-entropy on these eight-ID messages, equal
to the coefficient for one current depth. There is no replay log
or old writer at deployment. The targets supervise both paths.
Training uses extra compute and changes total loss scale and
clipping. The 4090 took 746 seconds versus 630 for Eight, with
other jobs overlapping.

| Reader | Old markers / 7,808 | Current / 7,808 | Correct IDs from 64 / 131,072 | Exact passages / 2,048 |
|---|---:|---:|---:|---:|
| Eight | 36 | 7,807 | 130,800 | 1,843 (89.99%) |
| Dual | 7,727 | 7,808 | 130,713 | 1,787 (87.26%) |

These are the same clean evaluation passages and the first
occurrence of each marker in the open panel. The 1,024-byte
root alone yielded 99.73% token accuracy. Replacing either slot
gave 50.54–50.56% and replacing both gave 1.38%. The packed
original would cost 112 bytes.

## Where it still fails

Dual passed both the copying and compatibility screens.
It read all 5,239 primary markers from fresh leaves and
5,237 from the archived messages. On the 126 low-frequency
markers only 82 survived in the old format. A marker measures
one position per ID. [F322](../00322-subword-backread/README.md)
checks entire eight-ID messages and the reverse direction.
One revision with a known original writer leaves longer-term
stability open.

Four tests, old packet and schedule identity, no drift in
the frozen writer, same-card replay, CPU audit and both
shared suites passed.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00308-subword-tworeaders.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
