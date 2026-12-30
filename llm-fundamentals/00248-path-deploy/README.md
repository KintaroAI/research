# F248 · One trained BF16 reader for distant names and ordinary text

**Passed all four criteria on both starts** · [Design](../tasks/00236-path-deploy.md)
· [Driver](../dev/path_deploy.py) · [Kernels](../dev/precision_kernel.py)
· [Tests](../dev/test_path_deploy.py) · [Audit](../dev/audit248.py)
· Source `f72cfb5d` · `exp/00248`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00248/001_deploy/verified.json)

**The trained Key4 reader processed 8K prompts at 1.26× the
throughput of BF16 FlashAttention Dense. It won 184 and 222
of 256 distant name pairs**, against 168 and 212 for Dense.
Ordinary text cost was lower by 0.00437 and 0.00372 bits per
byte. Its private graph pool took 256 MiB against Dense's
174 MiB. The speed margin over the 1.25× target was narrow.

With exactly the same weights, the fixed Recent tree solved
only 63 and 90 pairs. Opening four paths rescued 121 and
132 without losing a single Recent win. Recent alone was
faster, so keeping those paths is most useful when the
application needs precise details from earlier in the prompt.

## Matched checkpoints and captured inference

Take [F245's four trained checkpoints](../00245-path-combined/README.md)
and [F244's BF16 implementation](../00244-path-precision/README.md).
For each start, Dense uses the [F231](../00231-fold-tune/README.md)
Dense weights and FlashAttention. Recent and Key4 share the
[F238](../00238-recent-tune/README.md) Recent weights. All
received the same 5,000 additional updates on the same bytes
in the same order per start. There is no new training here.

Each reader has its own model and captured CUDA graph on one
RTX 3090. Use that same graph for names, ordinary text and
timing. Batch two, full 8,192-byte prompts. Use FP32 master
weights, residuals and query/key normalization. Use BF16
projections, page means and attention output. Accumulate
attention scores and softmax statistics in FP32.

The Triton tree readers retain the causal part of the current
128-byte block plus one full earlier block in layers 1–3
and four in layer 4. Cover older history with aligned pooled
entries weighted by group size. Favor detail near the query.
Key4 changes only layer four. Wherever pooled history exists,
each query and head opens the four highest-scoring means before
adding the count bias. At each fork descend toward the better
child while keeping the sibling. Each earlier byte contributes
to exactly one final entry. All queries get logits and none
receives a name address.

## Distant names

Use all 256 [F242](../00242-path-transfer/README.md) stories.
Gaps cover 800–1,279 intervening bytes. Every earlier name byte
starts pooled at all answer queries in layer four. Other
positions may still carry clues. Under each earlier spelling,
score the two complete candidate spellings by summing causal
log probabilities. Both versions must strictly favor the matching
spelling to win. Influence is the median half-shift in spelling
log odds in bits. Match / swap gives mean costs in bits per name.

| Start | Reader | Wins /256 | 800–1,023 /189 | 1,024–1,279 /67 | Influence | Match / swap | Reversed |
|---|---|---:|---:|---:|---:|---|---:|
| 1461 | Dense | 168 | 135 | 33 | 6.88 | 5.81 / 12.78 | 0 |
| 1461 | Recent | 63 | 52 | 11 | 2.51 | 8.72 / 11.90 | 0 |
| 1461 | Key4 | 184 | 149 | 35 | 7.42 | 5.50 / 12.99 | 0 |
| 1462 | Dense | 212 | 164 | 48 | 7.70 | 4.89 / 12.48 | 0 |
| 1462 | Recent | 90 | 77 | 13 | 2.78 | 8.03 / 11.11 | 0 |
| 1462 | Key4 | 222 | 170 | 52 | 8.02 | 4.79 / 12.75 | 0 |

## Ordinary text and paired changes

Measure 262,144 targets from the same 32 open F146 report
windows 456–487. Compare Key4 to each control. Positive win
differences and negative cost differences favor Key4. The
intervals are 95% percentile bounds over 5,000 paired draws
of whole stories or whole passages with NumPy seed 248.

| Start | Control | Gained / lost | Change in points | Change in bits/byte |
|---|---|---|---|---|
| 1461 | Dense | 24 / 8 | +6.2 [+2.0, +10.5] | -0.00437 [-0.00489, -0.00385] |
| 1461 | Recent | 121 / 0 | +47.3 [+41.4, +53.5] | +0.00028 [-0.00012, +0.00063] |
| 1462 | Dense | 18 / 8 | +3.9 [+0.0, +7.8] | -0.00372 [-0.00435, -0.00315] |
| 1462 | Recent | 132 / 0 | +51.6 [+45.3, +57.8] | +0.00040 [-0.00003, +0.00080] |

Key4 cleared 80% of continued Dense's count (135 and 170
required wins), with positive spelling influence. It beat
Recent by more than five points with positive lower bounds.
The advantage over Dense in paired choices was smaller.
On 1462 its interval includes zero. On the 67 longer gaps
Key4 still missed 32 and 15 pairs.

Key4 cleared the 0.005 bits per byte margin against both BF16
Dense and its own FP32 reference. Its average cost increased
slightly compared with Recent. Both intervals for this
increase include zero.

## Differences from the FP32 reference

Compare each reader with F245 using the same weights and all
inputs. FP32 ran on a 4090 with different kernels. These
changes combine device, kernel and precision effects. Pair
and preference columns count changed decisions out of 256
pairs or 512 individual preferences. The last column gives
mean and maximum absolute score shifts in bits over 1,024
complete spelling scores per reader and start.

| Start | Reader | Bits/byte | Change vs FP32 | FP32 wins | BF16 wins | Pairs | Preferences | Mean / max shift |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1461 | Dense | 0.770774 | +0.000322 | 168 | 168 | 2 | 2 | 0.070 / 0.608 |
| 1461 | Recent | 0.766122 | +0.000241 | 62 | 63 | 3 | 3 | 0.075 / 0.495 |
| 1461 | Key4 | 0.766401 | +0.000214 | 186 | 184 | 2 | 2 | 0.076 / 5.647 |
| 1462 | Dense | 0.763790 | +0.000263 | 211 | 212 | 1 | 1 | 0.063 / 0.421 |
| 1462 | Recent | 0.759668 | +0.000393 | 90 | 90 | 2 | 2 | 0.070 / 0.341 |
| 1462 | Key4 | 0.760072 | +0.000318 | 221 | 222 | 1 | 1 | 0.069 / 2.432 |

The largest absolute change per start was 5.647 bits on
zero-based story 8 and 2.432 bits on story 204. Each was
for a mismatching spelling. Neither altered its pair decision.
Across all stories, Key4 changed two pair decisions on 1461
and one on 1462.

Each of the 55,488 selected paths per start matched the
independent reconstruction using the same rounded projections
and FP32 dot products. This cleared 99.9%. It checks the BF16
search implementation. The FP32 reference can select other
paths. All graph spelling scores agreed with instrumented
eager calculations within 5e−13 bits.

## Prompt throughput

Each trial processes the same 32 resident prompts in pairs.
Warm up and synchronize before each timed pass, synchronize
again after processing. Count device input copies, dynamic
preparation, full attention, search and all logits. Exclude
host transfers, static geometry, compilation, capture and
scoring. Repeat all six reader orders three times. Show medians
of wall time and within-order speed ratios, the range of all
18 ratios and the three six-order medians.

| Start | Reader | ms | Million bytes/s | Speed vs Dense | Range | Round medians |
|---|---|---:|---:|---:|---|---|
| 1461 | Dense | 163.23 | 1.606 | 1.0000 | 1.0000–1.0000 | 1.0000 / 1.0000 / 1.0000 |
| 1461 | Recent | 115.34 | 2.273 | 1.4136 | 1.3979–1.4335 | 1.4142 / 1.4110 / 1.4163 |
| 1461 | Key4 | 129.68 | 2.021 | 1.2586 | 1.2460–1.2650 | 1.2585 / 1.2565 / 1.2613 |
| 1462 | Dense | 164.35 | 1.595 | 1.0000 | 1.0000–1.0000 | 1.0000 / 1.0000 / 1.0000 |
| 1462 | Recent | 116.06 | 2.259 | 1.4158 | 1.4072–1.4326 | 1.4150 / 1.4134 / 1.4164 |
| 1462 | Key4 | 130.26 | 2.012 | 1.2620 | 1.2502–1.2705 | 1.2615 / 1.2619 / 1.2620 |

All six round medians cleared 1.25×. Three of eighteen
individual trials fell below it on 1461 and none on 1462.
Key4 retained 89.0% and 89.1% of Recent throughput. Opening four
paths cost about 12% additional clock time per prompt
compared with keeping the same tree fixed.

## Memory

Measure separately with one model and graph at a time. The
resident baseline includes the model, inputs and static layout.
Eager peak includes baseline and forward allocations. Estimate
the graph footprint by adding the graph's private input
buffer of 0.125 MiB and full private pool reservation to the
baseline. The pool already includes graph output storage and
allocator slack. These PyTorch figures exclude driver and
process overhead. All measurements are MiB.

| Start | Reader | Before | Model | Inputs | Resident | Eager peak | Graph pool | Footprint | F240 peak | F245 peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1461 | Dense | 0.00 | 12.27 | 2.00 | 54.39 | 182.39 | 174.00 | 228.52 | 262.39 | 262.39 |
| 1461 | Recent | 48.25 | 12.27 | 2.00 | 62.53 | 190.53 | 174.00 | 236.66 | 829.21 | 829.21 |
| 1461 | Key4 | 56.38 | 12.27 | 2.00 | 70.66 | 288.66 | 256.00 | 326.78 | 1210.28 | 1210.28 |
| 1462 | Dense | 88.88 | 12.27 | 2.00 | 103.14 | 231.14 | 174.00 | 277.27 | 274.41 | 274.41 |
| 1462 | Recent | 97.00 | 12.27 | 2.00 | 111.28 | 239.28 | 174.00 | 285.41 | 841.22 | 841.22 |
| 1462 | Key4 | 105.12 | 12.27 | 2.00 | 119.41 | 337.41 | 256.00 | 375.53 | 1222.29 | 1222.29 |

Both Key4 eager peaks and both graph estimates fell below
half [F240's FP32 Key4 peak](../00240-path-prefill/README.md)
on this card. F240 used the earlier weights. F245 used these
trained weights and a different card. The estimated Key4 graph
footprint was 1.43× and 1.35× the corresponding BF16 Dense
estimate, within the twofold cap.

**Memory caveat.** The “Before” column measures live PyTorch
allocations before loading each reader. Although only one model
and graph were kept for these measurements, the process was
reused. The baseline rose with measurement order. Treat the
estimates as measurements in that process. Private pool sizes
were stable across starts. Even counting only the model, inputs,
private input buffer and pool for Dense gives 188.39 MiB,
just above half the largest Key4 estimate. Use a fresh process
per reader before committing to a hard memory limit.

## Checks and limits

The BF16 Dense controls won 168 and 212 pairs, above 128, with
positive median influence. Their average losses matched F245
within 0.000323 bits per byte. We verified all 1,056 variants
including eight pilots, hidden-source coverage, target alignment,
128 layouts, oracle, reversed and biased answers, 14 decision
checks and the BF16 boundaries with Flash-only Dense dispatch.

Graph and eager pilot logits matched exactly. Suffix edits had
zero effect on earlier logits and changed later predictions on
each graph. Omitting refinement changed attention by at least
0.408 at its maximum on both starts. The worst relative RMS
error against direct FP64 reads on rounded pages was 0.183%
or less over all 24 sampled layer, reader and start combinations.
All selected pilot paths agreed with the independent reconstruction.

A fresh process reloaded the checkpoints and rebuilt the graphs.
Alternate FP64 scoring reproduced 6,144 complete spelling costs
within 1e−6 bits and 192 passage losses within 1e−8 bits per
byte. The path counts agreed. An independent CPU recount
verified decisions, intervals, memory and timing summaries
using the original measurements. Five CPU tests and both
shared suites passed.

The open name set and text windows have been used in
development. The closed exam remains sealed. The comparison
addresses processing 8K prompts at batch two with this small
TinyStories model and GPU. It does not establish incremental
decoding speed, training cost or quality at other lengths.

Use the [Makefile](Makefile) and archived inputs including
F231 and F238 checkpoints and F242 packed streams. Set
`CACHE` to the F146 cache path. From this directory on
the RTX 3090 use a fresh output folder.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check the [registered setup gates](../tasks/00236-path-deploy.json)
before continuing in the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
