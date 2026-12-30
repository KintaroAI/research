# F322 · Can the new reader recover whole old messages?

**Complete · Old phrases recovered in one direction**
· [Plan](../tasks/00310-subword-backread.md)
· [Study](../dev/subword_backread.py)
· [Tests](../dev/test_subword_backread.py)
· [Audit](../dev/audit322.py)
· Code `16f78914` · `exp/00322`
· [Results](/home/user/data/research/llm-fundamentals/exp_00322/001_backread/verified.json)

**Dual correctly read 8,733 of 8,747 old phrases absent from
the original training stream.** The original decoder read 8,477
and Eight read none. In reverse, the original decoder read
zero complete phrases from Dual.

## Send the original recordings through three frozen readers

Use the 16,384 eight-ID recordings from [F259 Mean](../00259-subword-slots/README.md).
These are different tests from the one-position vocabulary probes in
[F320](../00320-subword-tworeaders/README.md). Sampled phrases
favor frequent words. Also write the same passages using
[F314 Eight](../00314-subword-dose/README.md) and Dual. Each writer
returns two 256-wide FP16 vectors. No writer tag reaches any reader.
The old column uses the literal old bytes throughout.

| Reader | Old writer | Eight writer | Dual writer |
|---|---:|---:|---:|
| Old | 8,477 | 0 | 0 |
| Eight | 0 | 8,746 | 0 |
| Dual | 8,733 | 0 | 8,745 |

Cells count exact **absent** phrases out of 8,747. Use the
[F311](../00311-subword-recheck/README.md) partition. Absence
applies to contiguous phrases in the original training stream.
Shorter fragments and individual words can recur. The altered
training examples can also contain new combinations.

## What changed on old messages

| Reader | Correct IDs on absent phrases / 69,976 | Exact on present / 7,637 | Exact overall / 16,384 |
|---|---:|---:|---:|
| Old | 69,677 | 7,595 | 16,072 |
| Eight | 3,411 | 0 | 0 |
| Dual | 69,961 | 7,636 | 16,369 |

Dual fixed 258 previously wrong absent phrases and broke two.
Its advantage was +2.93 percentage points [2.57, 3.29] over
Old and +99.84 [99.75, 99.92] over Eight. With unrelated packets
Dual got 937/69,976 token positions correct. All gates passed.
Intervals use 5,000 paired draws of whole absent phrases,
conditional on this one model family and this open panel.

The reader can learn a second input format while its own
writer diverges. This does not establish a common vocabulary,
recovery after many revisions, compatibility of old internal
nodes or recovery of rare words. Each message still costs 1,024
bytes to hold eight IDs.

Five tests, exact reproduction of the old bytes and predictions,
100% cross-device agreement for both newer leaf checks,
reordered reads, same-device replay, independent CPU audit and
both shared suites passed. No weights changed.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00310-subword-backread.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
