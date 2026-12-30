# F312 · How small can a useful category key be?

**Complete · Short address passed**
· [Plan](../tasks/00300-subword-widerate.md)
· [Study](../dev/subword_widerate.py)
· [Methods](../dev/widerate_data.py) · [Tests](../dev/test_subword_widerate.py)
· [Audit](../dev/audit312.py)
· Code `8842b54e` · `exp/00312`
· [Results](/home/user/data/research/llm-fundamentals/exp_00312/001_widerate/verified.json)

**A 48-byte address preserved and slightly improved Synopsis
word matching.** It scored 37.63% against 34.90% with the
1,024-byte vector. Counting identical symbols on those same 48
bytes gave 14.99%. Most of the signal survived when we kept only
the geometry between *different* symbols.

## Keep the search problem fixed

Reopen [F310](../00310-subword-breadth/README.md)'s 768 keys and
their neutral controls. There are eight choices and chance is
12.50%. No new training. Split two centered 256-vectors into
1, 4 or 16 fields each. Use [F286](../00286-subword-keyrate/README.md)'s
frozen nearest-vector tables, 4,096 entries per field. Pack
two 12-bit IDs into three bytes. Reconstruct the vectors from
disk and rank by cosine. Compare with the same number of random
sign bits. Split ties. No marker position at inference.

| Synopsis | Intact | Neutral | Identical IDs only | Exclude matching fields | Random signs | Agreement with full choice | Distinct addresses |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 bytes | 34.24% | 14.26% | 12.43% | 34.51% | 18.83% | 55.60% | 567 |
| 12 bytes | 36.33% | 15.10% | 13.00% | 36.59% | 22.37% | 61.46% | 747 |
| 48 bytes | 37.63% | 15.49% | 14.99% | 37.37% | 29.43% | 76.30% | 768 |

The primary 48-byte result was 37.63% [34.38, 40.89]. Its
paired advantage in points was +2.73 [0.52, 4.95] over full,
+22.14 [18.23, 26.04] over neutral, +22.64 [19.50, 25.81]
over literal matching and +8.20 [5.34, 11.20] over signs.
Only 26 queries shared any field with the target. Another 25
shared fields exclusively with distractors. None matched at
all on 717 queries. These counts cap literal matching here
at 15.06%. Removing matching contributions while retaining
both cosine denominators changed the result by just −0.26
points [−0.65, 0.00].

## Which other keys benefit?

| Writer | Full | 3-byte signs | 12-byte signs | 48-byte signs | 48-byte dictionary |
|---|---:|---:|---:|---:|---:|
| Next | 28.12% | 19.33% | 21.38% | 25.91% | 26.17% |
| Adjacent | 26.30% | 16.92% | 23.42% | 23.57% | — |
| Protected | 23.31% | 18.96% | 20.54% | 23.44% | — |
| Both | 28.91% | 19.77% | 25.54% | 29.10% | — |

With 48-byte signs and **another** 1,024 bytes per saved text,
Both found and reproduced 26.37% exactly, Protected 21.29%.
Next and Synopsis still returned zero exact texts. Each address
is solely an index. The 16 original IDs cost only 28 packed bytes.
The 48-byte dictionary requires 36,864 bytes for the intact panel,
another 36,864 for the neutral control, a 4,096-byte center and
4 MiB of shared tables per writer and rate. For signs the shared
projection at 48 bytes is 512 × 384 FP32 values.

Results concern eight groups of familiar words. Comparable accuracy
can mask different choices and collisions. The most popular three-byte
Synopsis address held 21 excerpts. Uncertainty uses 5,000 paired
resamples of galleries within orientation. Secondary comparisons
are exploratory. Eight tests, exact prior replay, CPU audit from
physical files and both shared suites passed.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00300-subword-widerate.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
