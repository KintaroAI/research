# F319 · Can vocabulary practice improve a 96-byte message?

**Complete · Small gain under the 90% target**
· [Plan](../tasks/00307-subword-tight.md)
· [Study](../dev/subword_tight.py)
· [Tests](../dev/test_subword_tight.py)
· [Audit](../dev/audit319.py)
· Code `deef92a6` · `exp/00319`
· [Results](/home/user/data/research/llm-fundamentals/exp_00319/001_tight/verified.json)

**Starting with the better copier improved hard-root accuracy
by just 0.49 percentage points.** It restored 12 whole passages
out of 2,048. Better copying at full precision did little for
this particular 96-byte recording.

## Same training, different initial tree

Use [F291](../00291-subword-dictionary/README.md)'s Learned
fit, initialized from [F314 Eight](../00314-subword-dose/README.md)
instead of [F263 Mean](../00263-subword-recursion/README.md).
The initial tree had practiced copying eight unpredictable IDs
per passage. Run the same 40,000 clean updates of 32 passages
on the 3090. All weights can move. Inner messages remain FP16.
Each root stores 64 twelve-bit indices. Two slots share the same
32 group dictionaries with a total of 1,048,576 trainable values.
The packet costs 96 bytes, original packed text 112.

| Starting tree | Hard before | Hard after | Exact 8-ID groups | Exact 64-ID passages | Same final model with FP16 root |
|---|---:|---:|---:|---:|---:|
| Mean | 22.58% | 86.06% | 39.45% | 14 | 96.69% |
| Eight | 5.96% | 86.55% | 39.58% | 12 | 97.01% |

Changing initialization shifted post-training token accuracy by
+0.49 points [0.27, 0.71] and whole passage recovery by −0.10
[−0.54, 0.34]. The 95% intervals use 5,000 paired resamples of
passages. Only one run per start. The 90% token screen failed.
The initialization also changes representation and sensitivity
to rounding. There was no substitution practice during this fit.

## No constant field, many lost details

All 2,048 packets differed. Each field used 1,147 to 1,593
symbols, with no symbol above 0.40% within a field. Marginal
entropies summed to 667.83 sample bits, storage stayed at 768.
Replacing one slot left 43.88% or 44.03% correct. Replacing
both gave 1.40%. The intact reader's cross-entropy was 0.8360
bits per target ID.

Four tests, 99.95% initial agreement across cards, exact
same-card terminal recovery, independent CPU audit and both
shared suites passed. Training took 1,517 seconds with other
jobs overlapping. This open panel informed the choice of test.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00307-subword-tight.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
