# F245 · Distant names and ordinary text with one adapted reader

**Passed all three requirements on both starts** · [Design](../tasks/00233-path-combined.md)
· [Driver](../dev/path_combined.py) · [Kernel](../dev/key4_kernel.py)
· [Tests](../dev/test_path_combined.py) · [Audit](../dev/audit245.py)
· Source `963f2e32` · `exp/00245`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00245/001_combined/verified.json)

**Key4 won 186 and 221 of 256 distant name pairs, compared
with 62 and 90 for the same trained weights using the fixed
Recent tree.** On both starts it preserved every Recent win.
It also beat the matched continued Dense reader in average
ordinary text loss by 0.00426 and 0.00377 bits per byte.

On 8K FP32 prompts Key4 delivered **1.44× Dense throughput**.
The tradeoff was peak GPU allocation of about 1.2 GiB against
0.26 GiB for Dense. Recent alone was faster and slightly better
on ordinary text, but it missed more than half of the cases
Key4 solved.

## One reader for every prediction

[F241](../00241-path-adapt/README.md) tested four search paths
only at answer positions. Here every query gets the same
[F240](../00240-path-prefill/README.md) all-position computation,
including on ordinary text. The kernel receives no name addresses.
Each model uses 8,192-byte prompts and computes all logits on
an RTX 4090 in FP32.

Freeze both starts after the same 5,000 additional updates and
in the same order of training examples. **Dense** uses
[F231](../00231-fold-tune/README.md)'s continued Dense weights.
**Recent** and **Key4** share [F238](../00238-recent-tune/README.md)'s
continued Recent weights. There is no new training here.

Recent keeps the causal part of the current 128-byte block,
one earlier block in layers 1–3 and four in layer 4. Earlier
keys and values form a complete cover of aligned means,
prioritizing recent detail. Each mean gets a log-count bias.
Key4 uses the same computation through layer three. In layer
four, when history contains pooled entries, each head opens
the four highest-scoring ones by query dot mean key before
the bias. It follows the better child to an individual key
and keeps each sibling. The original parent contributions
are removed as the finer contributions are added.

## Paired choices

Reuse every [F242](../00242-path-transfer/README.md) report
story. Each contains a name repeated after 800–1,279
intervening bytes. No earlier spelling byte is individually
visible to the initial layer-four read at any answer query.
Other tokens can still carry clues. For either first spelling,
sum the causal log probabilities of the two possible complete
spellings separately. A win requires both preferences to
follow the earlier spelling, with ties failing.

The first count comes from F242's frozen comparison, where
Key4 was used only at answer queries. Remaining results come
from the continued checkpoints with all positions evaluated.
Influence is the median half-shift in spelling log odds in bits.
Cost averages the two complete spellings, in bits per name.

| Start | Reader | Frozen /256 | Continued /256 | 800–1,023 /189 | 1,024–1,279 /67 | Influence | Match / swap bits | Reversed |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 1461 | Dense | 178 | 168 | 134 | 34 | 6.95 | 5.81 / 12.77 | 0 |
| 1461 | Recent | 79 | 62 | 51 | 11 | 2.55 | 8.71 / 11.89 | 0 |
| 1461 | Key4 | 203 | 186 | 149 | 37 | 7.48 | 5.50 / 12.99 | 0 |
| 1462 | Dense | 206 | 211 | 163 | 48 | 7.69 | 4.88 / 12.47 | 0 |
| 1462 | Recent | 79 | 90 | 76 | 14 | 2.77 | 8.03 / 11.12 | 0 |
| 1462 | Key4 | 199 | 221 | 170 | 51 | 7.99 | 4.79 / 12.76 | 0 |

For gaps of 1,024–1,279 bytes, Key4 raised wins from 11 to 37
and from 14 to 51 out of 67. It still missed 30 and 16.
The continued Key4 count fell by 17 from its F242 baseline
on one start and rose by 22 on the other. The search advantage
over native Recent survived continued training on both.

## Ordinary text and paired changes

Use 32 consecutive open [F146](../00146-story-depth/README.md)
report windows 456–487, disjoint from all F242 prefixes and
the earlier loss windows 256–287. There are 262,144 next-byte
targets, including one trailing target after the last window.
The corpus has been used in development. Edge measures the
first 16 positions in each 128-byte block.

| Start | Reader | Bits/byte | Edge | ms / 32 prompts | Million bytes/s | Speed vs Dense | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1461 | Dense | 0.770452 | 0.780106 | 314.6 | 0.833 | 1.000 | 262.4 |
| 1461 | Recent | 0.765882 | 0.775826 | 200.6 | 1.307 | 1.569 | 829.2 |
| 1461 | Key4 | 0.766187 | 0.775933 | 217.8 | 1.203 | 1.443 | 1210.3 |
| 1462 | Dense | 0.763527 | 0.775561 | 315.0 | 0.832 | 1.000 | 274.4 |
| 1462 | Recent | 0.759275 | 0.772864 | 201.2 | 1.303 | 1.566 | 841.2 |
| 1462 | Key4 | 0.759754 | 0.773045 | 218.5 | 1.200 | 1.443 | 1222.3 |

For each matched comparison, subtract the control from Key4.
Positive win changes and negative loss changes favor Key4.
Brackets give 95% percentile intervals from 5,000 paired
whole-story or whole-window draws using NumPy seed 245,
shared across readers and starts.

| Start | Control | Gained / lost pairs | Change in points | Change in bits/byte |
|---|---|---|---|---|
| 1461 | Dense | 27 / 9 | +7.0 [+2.7, +11.7] | -0.00426 [-0.00482, -0.00373] |
| 1461 | Recent | 124 / 0 | +48.4 [+42.2, +54.7] | +0.00031 [-0.00009, +0.00065] |
| 1462 | Dense | 18 / 8 | +3.9 [+0.0, +7.8] | -0.00377 [-0.00437, -0.00322] |
| 1462 | Recent | 131 / 0 | +51.2 [+45.3, +57.4] | +0.00048 [+0.00005, +0.00088] |

Key4 needed 135 and 169 wins for 80% of continued Dense,
with positive median influence. It cleared both. Its net gain
over Recent exceeded five points with positive lower bounds
on both starts. It also cleared the ordinary loss limit of
0.005 extra bits per byte over Dense. The paired interval
on the second start includes zero for the win advantage over
Dense. The evidence is strongest for opening paths compared
with using the same adapted weights without search.

## Cost of reopening paths

Time all six arm orders after warmup. Each measurement uses
synchronized forwards on the same 32 resident prompts in
batches of two, with the appropriate weights loaded before
warmup. Include archive construction, packing, search and
all logits. Exclude compilation, static layout setup, input
transfer, weight loading and scoring. Report medians of times
and within-order speed ratios and the maximum PyTorch allocation
including resident tensors.

Key4 achieved 92.0% and 92.1% of Recent throughput. The
full-prompt implementation repeats pooled-key dot products
to rank them. The ranking matrix alone needs 228 MiB per
batch and the heap 32 MiB per prompt. Reducing temporary
allocations without changing which entries are opened is a
useful next test.

Mean work in millions of attention scores per prompt over
all four layers and four heads is below. Live counts only
entries in the final partition. Dots include reranking and
both children of every split. Padded includes rectangular work
and inactive child steps. A fused backend may skip masked
entries.

| Start | Dense | Recent | Key4 live | Reranking | Key4 dots | Key4 padded | Dots vs Dense | Dots vs Recent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1461 | 536.94 | 118.36 | 118.61 | 10.68 | 129.55 | 173.53 | 24.13% | 109.45% |
| 1462 | 536.94 | 118.36 | 118.62 | 10.68 | 129.55 | 173.53 | 24.13% | 109.46% |

At fixed width, block size and path count the initial cover
and path lengths grow logarithmically, allowing O(n log n)
attention work over a full prompt with linear archive storage.
This test measured only one length, one small model family
and one FP32 GPU setup. It cannot establish a speed advantage
over optimized reduced-precision attention or for incremental
decoding. F242 cases were open and reused. No closed exam
or other task was scored.

## Qualification and reproduction

All [setup gates](../tasks/00233-path-combined.json) passed.
The continued Dense controls won 168 and 211 pairs, exceeding
128, with median influence 6.95 and 7.69 bits. All 128 archived
Dense and Recent window scores matched exactly. We checked
1,056 packed variants, hidden coverage on 264 names including
eight pilots, target alignment in 32 windows, oracle and
damaged controls, seven decision boundaries and all 64 block
layouts.

Across 64 pilot spelling scores, the all-position kernel and
the targeted calculation agreed within 0.000039 bits. Independent
scoring differed by less than 1e−12 bits. Editing unseen suffixes
had zero effect on earlier logits and changed some later logits
by at least 12.44 on each pilot. The largest discrepancy over
192 head outputs against direct FP64 attention was below 1.65e−6.
Omitting the search updates changed attention by over 0.012 on
both starts.

A fresh process reloaded the four terminal checkpoints and
replayed 6,144 complete spelling costs and 192 window losses
with alternate FP64 reductions, within 1e−6 bits per name
and 1e−8 bits per byte respectively. The independent CPU audit
recounted the decisions, intervals, work and timing summaries.
All five CPU tests and both shared suites passed.

Use the [Makefile](Makefile) with the archived inputs, including
F231 and F238 terminal checkpoints and F242's two packed streams.
Set `CACHE` to the absolute F146 cache path. From this directory
on the same GPU start with a fresh folder.

```sh
export CUDA_VISIBLE_DEVICES=1 OUT=$(mktemp -d)
make test preflight
```

Check admission before continuing in the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
