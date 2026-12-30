# F301 · Reopen only two of eight older passages

**Complete · Primary negative** · [Plan](../tasks/00289-subword-retrieve.md)
· [Selection](../dev/retrieve_probe.py) · [Study](../dev/subword_retrieve.py)
· [Tests](../dev/test_subword_retrieve.py) · [Audit](../dev/audit301.py)
· Source `c4a4bbe7` · `exp/00301`
· [Results](/home/user/data/research/llm-fundamentals/exp_00301/001_retrieve/verified.json)

**The learned selector tied a recent window on name changes and
made story prediction worse.** Supplying the location of the
changed cue raised successes from 127 to 352 of 512.
A deployed system has to find the cue itself.

## One search per history

Reuse [F293](../00293-subword-prefix/README.md)'s 2,048 natural
histories and 512 paired name changes. Keep 32 recent subwords.
Use the last 16 to rank eight earlier blocks of 64 each. Restore
selected blocks in their original order and join them to the tail.
Predict 32 targets with frozen [F258](../00258-subword-dense/README.md)
using preceding true targets. Each name pair scores one only when
both versions prefer the corresponding name.

[F289 Both](../00289-subword-preserve/README.md) uses the projection
trained to match a passage with a supplied synopsis. All selectors
receive the same two types of payload at the same addresses. Exact
uses the original text. Read decodes each selected 1,024-byte root
with F289 Both. F293 used F263 for its continuous messages.

| Two older blocks | Exact bits ↓ | Read bits ↓ | Exact wins | Read wins | Cue in both | Clean retained wins |
|---|---:|---:|---:|---:|---:|---:|
| Both | 2.1042 | 2.1124 | 149 | 127 | 166 | 111 |
| Next | 2.1154 | 2.1237 | 136 | 117 | 160 | 99 |
| Synopsis | 2.1058 | 2.1145 | 140 | 119 | 154 | 98 |
| Mean | 2.2833 | 2.2866 | 116 | 100 | 135 | 84 |
| Trigrams | 2.1235 | 2.1318 | 175 | 157 | 202 | 140 |
| Recent | 1.9642 | 1.9776 | 127 | 117 | 140 | 114 |
| Random | 2.3049 | 2.3066 | 108.25 | 90.5 | 128 | 76.75 |
| Fixed positions | 2.4554 | 2.4517 | 287 | 233 | 337 | 192 |
| Located | — | — | 416 | 352 | 512 | 308 |

Random averages eight balanced rotations. Fixed always opens
blocks 5 and 4, counting from zero, exploiting known cue skew.
Located gets the cue address and the latest remaining block.
Clean retained wins are successes shared with the full reader
with unchanged addresses and both cue IDs restored on Read.

## Address versus contents

All eight original blocks gave 374 wins and 1.9565 bits. The tail
alone gave zero wins and 2.1696 bits. Both Read with two blocks
recovered 26.83% of the cost gap and 111/374 clean wins.
Its cost exceeded Recent Exact by 0.1482 bits [0.1353, 0.1612].
Its win rate difference was zero [−3.91, +4.10 percentage points].
Against Recent Read the difference was +1.95 points [−1.95, +6.05].
It beat Random Read by 7.13 points [3.69, 10.84]. Intervals use
5,000 paired whole-example resamples. The informed fixed positions
did much better on names while harming natural text.

Of the 166 pairs whose changed block was selected in both versions,
153 retained both cue IDs. Changing the name changed selected
addresses for 23 pairs. Only eight wins had changed addresses.
Across all pairs, the mean half-change in name log odds was
2.55 bits, with 0.015 from address changes in the crossed test.
The median was zero.

| Older blocks read | Both bits ↓ | Recent Exact bits ↓ | Both wins | Recent Exact wins |
|---|---:|---:|---:|---:|
| 1 | 2.1565 | 1.9941 | 90 | 94 |
| 2 | 2.1124 | 1.9642 | 127 | 127 |
| 4 | 2.0543 | 1.9569 | 208 | 361 |
| 8 | 1.9715 | 1.9565 | 293 | 374 |

Both used 160 initial reader positions at two blocks. Caching
the eight search keys, eight roots and a 14-bit tail costs 16,440
bytes. All original text would cost 952 bytes. The search is
exhaustive over eight blocks per history. Keeping a local suffix
while selecting remote material separately remains open.

## Reproduce

Use the 4090 with [these inputs](Makefile). Nine tests, paired
counterfactuals, source checks, full replay, CPU recount and
both shared suites passed. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00289-subword-retrieve.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
