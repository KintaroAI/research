# F266 · Can a frozen root fit in less space than the original IDs?

**Complete · Negative** · [Plan](../tasks/00254-subword-precision.md)
· [Model and packing](../dev/subword_precision.py) · [Tests](../dev/test_subword_precision.py)
· [Independent inverse and recount](../dev/audit266.py)
· Source `c327d192` · `exp/00266`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00266/001_precision/verified.json)

**The frozen reader needed at least 256 bytes to pass, twice the
size of the original 64 subword IDs.** One sign bit per component
fits in 64 bytes and preserves only about 10% of the tokens. Every
one of those binary roots was distinct. The reader struggled to
recover the text even without collisions on this panel.

## Where rounding happens matters

Freeze both [F263](../00263-subword-recursion/README.md) models.
Each cell reports **correct tokens / exactly correct passages** in
percent over the same 2,048 passages. Root rounds the two saved
vectors once. Descent also rounds every predicted child message.
Tree additionally rounds the original child messages during writing.
Intermediates are transient. Only the root is stored.

| Writer | Bits per value | Root bytes | Root | Descent | Tree |
|---|---:|---:|---:|---:|---:|
| Mean | 16 | 1024 | 98.28 / 49.95 | same | same |
| Mean | 8 | 512 | 98.26 / 49.46 | 98.17 / 47.85 | 98.12 / 46.58 |
| Mean | 4 | 256 | 93.56 / 5.47 | 78.51 / 0.00 | 60.73 / 0.00 |
| Mean | 2 | 128 | 36.35 / 0.00 | 14.45 / 0.00 | 7.42 / 0.00 |
| Mean | 1 | 64 | 10.05 / 0.00 | 1.45 / 0.00 | 0.89 / 0.00 |
| Vector | 16 | 1024 | 95.38 / 14.70 | same | same |
| Vector | 8 | 512 | 95.35 / 14.60 | 95.29 / 13.67 | 95.23 / 13.28 |
| Vector | 4 | 256 | 86.05 / 0.05 | 70.70 / 0.00 | 53.90 / 0.00 |
| Vector | 2 | 128 | 30.07 / 0.00 | 12.38 / 0.00 | 7.29 / 0.00 |
| Vector | 1 | 64 | 9.98 / 0.00 | 2.40 / 0.00 | 1.28 / 0.00 |

A pass required at least 90% token recovery, within five points of
FP16, and a loss of at least 30 points for a donor root. With root
rounding alone Mean passed at four bits, Vector at eight. Both needed
eight for the other policies. Donors scored 0.58% to 1.40% across
all 26 settings. Only the one-bit root is strictly smaller than the
original IDs. The primary failure applies to these frozen models
and this uniform rounding scheme.

For Mean, four-bit rounding at the root left 63.12% of eight-ID
leaves exact but only 5.47% of complete passages. The weakest token
was number 30 at 89.16%, compared with Vector's number 64 at
75.59%. At one bit the weakest positions were 57 and 1, with 5.66%
and 6.20%. Rounding errors affected the entire passage.

## Same first 20 positions of report row zero

| Mean, root only | Output |
|---|---|
| Source, FP16 and four bits | Once upon a time, in a small house, there lived a little girl named Sue. Sue had |
| Two bits | " upon a time and would a beautiful house, bugs hid a big house but hat and hat were |
| One bit | After had a friendly bird started the drink house of rose covered the old house fire hats and Sarah was |

## Checks and next test

Each packet contains two 256-component slots, with no side information
or per-example scales. See the plan for bin widths. Unit tests covered
all finite FP16 components in range, rejected nonfinite input and
detected a shifted inverse. A separate bit reader verified packet
contents and reconstructed component values. Both FP16 baselines
matched the original choices, fresh loads agreed, and the CPU recount
and both shared suites passed. No training or closed exam.

Train through the 64-byte limit before judging its capacity. Compare
introducing it immediately with gradually replacing the FP16 root.
Include the 128-byte version to locate a possible capacity bottleneck.

## Reproduce

Use the [Makefile](Makefile), archived F257 and F263, PyTorch
2.10.0+cu128 and NumPy 2.4.2. PCI device 1 was the RTX 4090.

```sh
export CUDA_VISIBLE_DEVICES=1
export OUT=$(mktemp -d)
make test preflight
```

Check the [registered setup](../tasks/00254-subword-precision.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
