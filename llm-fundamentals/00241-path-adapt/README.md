# F241 · Four paths still helped after Recent training

**Passed on both starts** · [Design](../tasks/00229-path-adapt.md)
· [Code](../dev/path_adapt.py) · [Tests](../dev/test_path_adapt.py)
· [Independent recount](../dev/audit241.py) · Source `bbb0d988` · `exp/00241`
· [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00241/001_adapt/verified.json)

**Opening four paths per head raised distant scattered name
wins from 81 to 102 and from 85 to 109 out of 128.** Moving
the same search to other addresses left wins at 81 and 85.
On the shifted stories, opening four paths gained two distant
wins on each start, where opening the entire last layer lost
13 and 17. The largest net loss at medium gaps was two pairs.

This resolves [F238's recall shortfall](../00238-recent-tune/README.md)
on these development prompts. The next check is to search on
ordinary next-byte queries and measure both loss and runtime.
Here search ran only at the positions needed to score the
answers. We cannot carry F238's ordinary loss over to this reader.

## Same earlier layers, five ways to read the last one

Take the two [F157](../00157-story-normalized-long/README.md)
Dense starts at step zero and the matching F238 Recent weights
after 5,000 updates. Freeze each in FP32 on the same RTX 4090.
Reuse the Recent computation through layer three and share its
resulting layer-four queries, keys and values. No training here.

* **Base** uses [Recent](../00230-forest-frontier/README.md)
  throughout. The causal part of the current 128-byte block
  and one preceding block in layers 1–3, four in layer 4, stay
  exact. Older entries are grouped into aligned means, with
  finer resolution near the query. A log-count bias accounts
  for the size of each group.
* **Key4** and **Key16** select the four or sixteen highest
  query–key scores among pooled entries per head. Open both
  children of each choice, retain the weaker sibling and descend
  through the stronger one to individual keys. Use one softmax
  on the resulting partition. [F236](../00236-forest-paths/README.md)
  tested 32 paths as its primary setting. We registered four.
* **Shift4** moves each starting choice by 64 entries within
  its 128-entry group at the same depth, as in
  [F239](../00239-path-fidelity/README.md). Same head, query,
  depths, splits and score counts. No policy gets a name address.
* **Full** consults every original causal key only in layer four.
  This costs quadratic work if used at all positions. Dense
  below uses all four Dense layers and separate
  [F231](../00231-fold-tune/README.md) checkpoints.

## Wins out of 128

Use all 512 open stories held out of training, four prompt
variants each at 8,192 bytes. [Shift](../00227-fold-placement/README.md)
adds 6,144 prefix bytes. [Scatter](../00228-fold-scatter/README.md)
places first mentions across pages 16–47, four per page per gap.
Medium means 256–511 intervening bytes, far at least 640. For
each earlier spelling, score both complete candidate spellings
by summing causal log probabilities. A pair wins only when
both versions strictly prefer the matching spelling.

Each cell gives **step zero → 5,000**. The target rounds up 80%
of the stronger Dense count. All eight adapted Key4 counts met
the target. Its median half-shift in spelling log odds ranged
from 7.60 to 11.39 bits across those cells, above zero throughout.

| Start | Placement and gap | Dense | Target | Base | Key4 | Shift4 | Key16 | Full |
|---|---|---|---:|---|---|---|---|---|
| 1461 | Shift medium | 120→121 | 97 | 123→123 | 121→123 | 123→123 | 122→123 | 118→111 |
| 1461 | Shift far | 106→100 | 85 | 113→104 | 117→106 | 113→104 | 114→105 | 105→91 |
| 1461 | Scatter medium | 122→120 | 98 | 123→122 | 122→120 | 123→122 | 121→121 | 120→118 |
| 1461 | Scatter far | 109→101 | 88 | 85→81 | 108→102 | 85→81 | 110→102 | 102→93 |
| 1462 | Shift medium | 119→119 | 96 | 117→121 | 118→121 | 117→121 | 118→121 | 116→116 |
| 1462 | Shift far | 103→105 | 84 | 103→105 | 105→107 | 102→105 | 105→101 | 96→88 |
| 1462 | Scatter medium | 124→125 | 100 | 123→125 | 124→125 | 123→125 | 124→125 | 123→118 |
| 1462 | Scatter far | 114→116 | 93 | 87→85 | 108→109 | 87→85 | 110→112 | 107→107 |

Step-zero scattered far counts matched F236 for all four
common readers on both starts. Key16 tied or added three
scattered far wins relative to Key4 at 5,000, while losing
one and six shifted far wins. Neither larger budget consistently
improved all placements.

## Did the search benefit fade?

Compare Key4 to each alternative on the same scattered far
stories after training. Gained / lost counts the pairs won by
just one side. Positive percentage points favor Key4. Negative
changes in mean matching-name cost favor Key4. Brackets are
95% percentile intervals over 5,000 paired whole-story draws
with seed 241, stratified by page on scattered prompts.

| Start | Compare with | Gained / lost | Change in points | Change in bits per name |
|---|---|---|---|---|
| 1461 | Base | 22 / 1 | +16.4 [+10.9, +22.7] | -1.06 [-1.34, -0.80] |
| 1461 | Shift4 | 22 / 1 | +16.4 [+10.9, +22.7] | -1.06 [-1.34, -0.81] |
| 1461 | Key16 | 6 / 6 | +0.0 [-4.7, +4.7] | +0.02 [-0.04, +0.08] |
| 1461 | Full | 16 / 7 | +7.0 [+0.8, +13.3] | -0.20 [-0.33, -0.07] |
| 1462 | Base | 25 / 1 | +18.8 [+13.3, +25.0] | -1.14 [-1.43, -0.86] |
| 1462 | Shift4 | 25 / 1 | +18.8 [+13.3, +25.0] | -1.13 [-1.43, -0.86] |
| 1462 | Key16 | 2 / 5 | -2.3 [-5.5, +0.8] | +0.08 [-0.01, +0.17] |
| 1462 | Full | 6 / 4 | +1.6 [-3.1, +6.2] | -0.23 [-0.36, -0.09] |

Against both Base and Shift4 on both starts, the gain exceeded
five points, the lower bound was positive and matching cost fell.
Key4's gain over Base changed from 23 to 21 pairs on 1461 and
from 21 to 24 on 1462. The paired changes in that gain were
−1.6 [−5.5, +1.6] and +2.3 [−2.3, +7.0] percentage points.
There is no clear evidence of fading or growth over these 5,000
steps. The first reader's absolute scattered far count still
fell by six with Key4.

The medium results show why we keep the medium safeguard.
At 5,000 the net loss stayed below seven pairs in each medium
cell. Matching-name cost increased slightly on all four medium
cells. The last column gives average costs in bits per complete
name with Key4. Matching should cost less than swapped.

| Start | Probe | Gained / lost vs Base | Change in points | Cost change in bits | Match / swap |
|---|---|---|---|---|---|
| 1461 | shift-medium | 1 / 1 | +0.0 [-2.3, +2.3] | +0.01 [-0.00, +0.02] | 2.44 / 13.42 |
| 1461 | shift-far | 4 / 2 | +1.6 [-2.3, +5.5] | -0.23 [-0.40, -0.09] | 4.73 / 13.27 |
| 1461 | scatter-medium | 0 / 2 | -1.6 [-3.1, +0.0] | +0.01 [-0.01, +0.03] | 2.72 / 13.78 |
| 1461 | scatter-far | 22 / 1 | +16.4 [+10.9, +22.7] | -1.06 [-1.34, -0.80] | 4.69 / 12.51 |
| 1462 | shift-medium | 0 / 0 | +0.0 [+0.0, +0.0] | +0.03 [+0.01, +0.05] | 2.34 / 13.35 |
| 1462 | shift-far | 6 / 4 | +1.6 [-3.1, +6.2] | -0.17 [-0.30, -0.05] | 4.36 / 12.49 |
| 1462 | scatter-medium | 0 / 0 | +0.0 [+0.0, +0.0] | +0.01 [-0.00, +0.03] | 2.56 / 13.18 |
| 1462 | scatter-far | 25 / 1 | +18.8 [+13.3, +25.0] | -1.14 [-1.43, -0.86] | 4.25 / 12.55 |

## Work per answer query

At 5,000, average over the same 7,140 answer-byte queries per
start across both placements, gaps and all variants. Counts
are per head in the last layer. The first two numeric columns give
1461 / 1462. Scored includes discarded parents, live counts the
final partition, padded includes inactive child slots.

| Reader | Keys scored | Live keys | Padded scores |
|---|---|---|---:|
| Base | 1,310 / 1,310 | 1,310 / 1,310 | 1,343 |
| Key4 or Shift4 | 1,326 / 1,327 | 1,318 / 1,319 | 1,391 |
| Key16 | 1,377 / 1,382 | 1,344 / 1,346 | 1,535 |
| Full | 5,721 / 5,721 | 5,721 / 5,721 | 6,088 |

Key4 adds about 1.2–1.3% legal scores and 3.6% padded scores
to Base in this layer. At fixed width and path count the
logarithmic cover and descents permit O(n log n) attention.
Selection, indexed loads, archive construction and temporary
tensors incur additional costs. Retaining the full searchable
archive needs linear storage, 31.75 MiB at 8,192 bytes in
the last layer here. A small active cache alone cannot do this.
Repeated use of these prompts limits generalization. Neither
unseen tasks nor contexts beyond 8,192 were tested. The
closed exam remains sealed.

## Checks and reproduction

The [registered checks](../tasks/00229-path-adapt.json) passed
before scoring. We reconstructed 2,080 variants, including the
eight separate pilots. Across 16 Dense controls the minima
were 100 pairs and 7.45 bits of spelling influence. Base and
Full pilot costs matched native readers within 0.000049 bits.
Direct FP64 recomputation checked 160 first-answer rows with
complete, nonoverlapping coverage and maximum error 6.2e−7.
All 1,792 pilot head costs matched between Key4 and Shift4.
Masking unseen suffixes changed 640 scores by at most
1.15e−13 bits. Editing the last visible byte changed at least
one logit by 7.69 or more in every checked case. Nine synthetic
scoring and boundary checks passed.

Across 16,384 report costs, Base and Full matched F238 within
0.000061 bits with identical pair decisions. A fresh process
replayed all 40,960 costs with independent FP64 CPU reductions
within 1e−6 bits. The CPU recount checked decisions, intervals
and work counts. Four dedicated tests and both shared suites
passed. The setup records code, data and checkpoint hashes.

Use the [Makefile](Makefile), the archived input directories,
the F146 cache and original TinyStories JSON. Set `CACHE` to
the absolute cache path. From this directory on the RTX 4090
start with a fresh output directory.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

After passing the setup checks, use the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
