# F210 · The last layer could follow a changed name

**Passed for medium recall. Ordinary prediction deteriorated.**
[Plan](../tasks/00198-span-probe.md) · [Layer](../dev/local_span.py)
· [Probe](../dev/span_probe.py) · [Tests](../dev/test_span_probe.py)
· [Operator checks](../dev/test_local_span.py) · Code `a7a16b4c` · `exp/00210`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00210/001_span/verified.json)

Giving only layer four a wider view recovered **92 and 90** of 128
medium changes. Widening any one of the first three layers recovered
at most two. Yet ordinary text loss more than tripled and this wider
fourth layer missed every long pair. This is an intervention in
two frozen Dense readers. Training with the restriction could make
them use their layers differently.

## A one-layer change

Each query sees the causal part of its 128-byte block. All1 also
keeps the preceding full block at each layer. All2, All4 and All8
change the number of previous blocks for all layers. Wide4 gives
layer four four previous blocks and the others one. Wide1–3 move
this extra access to a different layer. Far1–4 allow the same maximum
number of blocks but use lags 1, 6, 7 and 8 at the designated layer.
Short prefixes have fewer available blocks under Far. No padding
tokens or empty slots vote.

Repeat [F195](../00195-tree-recall/README.md) on the original
F157 weights. A point requires preferring both complete names
under the corresponding first mentions. Scores are paired starts
1461 / 1462, out of 128 cases per gap. Medium spans 256–511 bytes,
long 640 or more. Influence is the median medium change in log odds
favoring the supplied name, averaged across its two forms. Ordinary
loss uses the 32 eight-kilobyte [F189](../00189-search-transfer/README.md)
passages, 262,144 targets per start. Edge uses the first 16 targets
of each block. Pairs in the final column are legal query-key scores
for one head summed across four layers over a single 8K passage.

| Access | Medium | Long | Influence, bits | Bits/byte | Edge bits/byte | Legal scores |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 95 / 98 | 33 / 41 | 8.0533 / 10.1791 | 0.7595 / 0.7498 | 0.7706 / 0.7606 | 134,234,112 |
| All1 | 0 / 0 | 0 / 0 | -0.0194 / -0.0151 | 2.9598 / 2.9213 | 4.0363 / 4.6234 | 6,242,304 |
| All2 | 63 / 63 | 0 / 0 | 3.4831 / 3.7298 | 2.5345 / 2.3665 | 3.2591 / 3.7824 | 10,305,536 |
| All4 | 95 / 98 | 0 / 0 | 8.0533 / 10.1791 | 1.9962 / 1.7858 | 2.5707 / 2.918 | 18,235,392 |
| All8 | 95 / 98 | 33 / 42 | 8.0533 / 10.1791 | 1.2303 / 1.1613 | 1.6196 / 1.5647 | 33,308,672 |
| Wide1 | 0 / 2 | 0 / 0 | -0.0156 / -0.0409 | 2.5577 / 2.6191 | 3.6313 / 4.2857 | 9,240,576 |
| Wide2 | 0 / 0 | 0 / 0 | -0.0223 / -0.019 | 2.9482 / 2.9059 | 3.9861 / 4.6036 | 9,240,576 |
| Wide3 | 0 / 0 | 0 / 0 | -0.0481 / -0.0234 | 2.8994 / 2.729 | 3.7538 / 4.2221 | 9,240,576 |
| Wide4 | 92 / 90 | 0 / 0 | 7.3063 / 10.375 | 2.5752 / 2.3869 | 3.3642 / 3.7923 | 9,240,576 |
| Far1 | 0 / 0 | 0 / 0 | -0.0194 / -0.0151 | 2.6413 / 2.6532 | 3.333 / 3.3004 | 9,043,968 |
| Far2 | 0 / 0 | 0 / 0 | -0.0194 / -0.0151 | 3.1674 / 2.9016 | 3.9155 / 4.5436 | 9,043,968 |
| Far3 | 0 / 0 | 0 / 0 | -0.0194 / -0.0151 | 2.9088 / 2.7781 | 3.8497 / 4.3636 | 9,043,968 |
| Far4 | 0 / 0 | 8 / 15 | -0.0194 / -0.0151 | 2.6601 / 2.4901 | 3.4947 / 3.9517 | 9,043,968 |

Layer four won on 1461 and was kept fixed on 1462. It retained
96.84% and 91.84% of the Dense counts. Relative to both All1
and Far4, gains were 71.88 [64.06, 79.69] and 70.31 [62.50, 78.13]
percentage points. These are 95% intervals over 5,000 paired
whole-story draws conditional on the weights and choice. Selection
uses the first start and both starts share the same material.
Far4 recovered 8 and 15 long cases, so the distance the extra
blocks cover matters.

**Every restricted arm missed the ordinary loss tolerance of 0.02.**
Even All8, which recovered the same medium counts as Dense, lost
0.471 and 0.411 bits/byte. Wide4 uses 6.88% of the legal scores
of Dense. This fraction excludes rectangular padding, copying and
all projections. This experiment makes no timing claim. At fixed
width each window has linear work in the sequence length, with
a finite path through the four layers.

## Checks and scope

All 512 Dense paired outcomes matched F195 at 2,048 after trimming
only right padding. The largest score change was below 0.000093 bits.
The four pilot prefix comparisons and all 26 suffix edits gave
zero logit error. The independent pilot scoring gap was below
4e−14. Nine CPU tests, including full mask and gradient checks,
the shared suite and reloading both readers for independent
rescoring passed. These open stories cannot test arbitrary 8K
dependencies. The closed exam stayed sealed.

Reproduce on a 4090 with F146, F157, F158 and F195. Check admission
before the second command.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify
```
