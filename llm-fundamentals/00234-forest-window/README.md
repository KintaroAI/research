# F234 · Does the tree earn its space over an exact window?

**Negative on the name target, positive for ordinary text**
· [Design](../tasks/00222-forest-window.md)
· [Implementation](../dev/forest_window.py)
· [Tests](../dev/test_forest_window.py) · [Audit](../dev/audit234.py)
· Source `6157fc5d` · `exp/00234`
· [Results](/home/user/data/research/llm-fundamentals/exp_00234/001_window/verified.json)

**The tree retained 85 and 87 of 128 far pairs. Dense got
109 and 114.** Neither tree count met the required 80% of
the corresponding Dense count. When the first name itself was
compressed, only 12 and 14 of 46 pairs survived. Yet replacing
all the summaries with a larger exact sliding window roughly
doubled ordinary loss in these frozen models.

## Test and controls

Keep [F228's](../00228-fold-scatter/README.md) two frozen F157
Dense readers, starts 1461 and 1462. Use the same open stories,
four per first-mention page from 16 to 47 per gap. Prefixes
can include other occurrences of the names. Each 8,192-byte
prompt is one of four variants of a story. Sum the log
probabilities for the complete second name. Require both versions
of the first name to induce a strict preference for the matching
completion. Test 128 medium stories with 256–511 intervening
bytes and 128 far stories with 640 or more. The attention
policies have no access to these annotations.

All alternatives read the causal part of the current block,
one previous block in each of the first three layers and four
previous blocks in layer four. A block holds 128 bytes.
With n earlier complete blocks, allow another 128 × bit_length(n)
entries in each head. At zero use none.

* **Recent** uses the [F230](../00230-forest-frontier/README.md)
  fixed tree, recursively opening recent branches. A key and
  value representing w originals receive log(w) extra attention
  bias. All earlier positions contribute exactly once.
* **Window** spends the same budget on the most recent individual
  keys, omitting everything older. This is a direct sliding
  window that grows logarithmically in the number of blocks.
* **Leaves** masks every non-singleton entry of Recent before
  softmax. The visible individual keys occupy exactly the same
  positions as in Recent. The rest of the model is rerun from
  the beginning, so internal states can change in earlier layers.
* **Dense** and **Fold128** use the historical name scores from
  F228. Fold128 groups the older blocks into moving age bands.
  Historical ordinary-text controls use F230 on the 4090.
  Both seeds' Dense and Recent passage losses were rechecked
  on the 3090 within 0.00000019 bits per byte.

Summed across four layers for one head per layer, Recent and
Window each allow 29,589,504 query-key pairs. Leaves has
18,268,160. All three use 35,618,816 rectangle entries including
padding. Reusing the tree kernel even for Window holds layout
construction common. An optimized sliding cache could omit
the unused parents. This comparison establishes no speed ranking.

## Outcomes

BPB averages bits per byte over the same 32 ordinary TinyStories
passages. Lower is better. Far bits measure the full matching
spelling cost. Influence is the median half change in log odds
between the two earlier names, in bits.

| Start | Reader | BPB | Medium /128 | Far /128 | Far bits | Influence |
|---|---|---:|---:|---:|---:|---:|
| 1461 | Dense | 0.75948 | 122 | 109 | 4.67 | 7.45 |
| 1461 | Fold128 | 0.78060 | 122 | 59 | 7.13 | 4.08 |
| 1461 | Recent | 0.78093 | 123 | 85 | 5.88 | 6.70 |
| 1461 | Window | 1.48338 | 97 | 54 | 9.79 | 3.27 |
| 1461 | Leaves | 2.22132 | 62 | 24 | 13.83 | 0.78 |
| 1462 | Dense | 0.74983 | 124 | 114 | 4.11 | 8.78 |
| 1462 | Fold128 | 0.77727 | 122 | 68 | 7.05 | 4.18 |
| 1462 | Recent | 0.77773 | 123 | 87 | 5.68 | 6.90 |
| 1462 | Window | 1.33353 | 102 | 85 | 8.07 | 7.17 |
| 1462 | Leaves | 1.88192 | 68 | 38 | 13.93 | 2.39 |

Only 82 far first names retained individual keys in Recent's
last layer for the first answer query and throughout the candidate.
On those 82, Recent won 73 and 73. On the other 46, Dense won
36 and 38, Fold128 10 and 10, Recent 12 and 14, Window 16 and
26 and Leaves zero and zero. Seven earlier spellings fell
completely outside Window for all candidate queries. Dense won
five and six of those. None of the other methods won any.

### Paired comparisons

Gained and lost pairs are relative to the named comparator.
The interval gives the net percentage point difference on far
stories. All intervals here use 5,000 paired bootstrap draws of
whole stories or passages with seed 234.

| Start | Recent versus | Gained | Lost | 95% interval, pp |
|---|---|---:|---:|---|
| 1461 | Dense | 2 | 26 | -26.6 to -11.7 |
| 1461 | Fold128 | 27 | 1 | +13.3 to +27.3 |
| 1461 | Window | 39 | 8 | +14.8 to +33.6 |
| 1461 | Leaves | 62 | 1 | +38.3 to +57.0 |
| 1462 | Dense | 2 | 29 | -28.9 to -13.3 |
| 1462 | Fold128 | 21 | 2 | +8.6 to +21.9 |
| 1462 | Window | 20 | 18 | -7.8 to +10.9 |
| 1462 | Leaves | 52 | 3 | +28.9 to +47.7 |

Recent needed at least 88 and 92 far pairs to pass. Its
far advantage over Window was clear only on start 1461.
On ordinary passages it improved on Window by 0.70245
[0.68944, 0.71516] and 0.55580 [0.54830, 0.56347] BPB.
The gains over Leaves were 1.44039 [1.42136, 1.45883] and
1.10419 [1.08766, 1.12032]. Both comparisons clear the
0.005 threshold on both starts.

A frozen model can rely on early positions, mass from old
keys or other stable context. Removing the entire remote read
changes all of these. This comparison does not show that the
model can use specific facts in the pooled groups, or tell
us how well a model trained with the shorter window would do.
[F235](../00235-deep-names/README.md) moves every first mention
outside the direct window. [F236](../00236-forest-paths/README.md)
tests whether reopening exact details can repair the loss.

## Checks and reproduction

The native Dense scores matched F228 exactly on both starts.
All 186 layout checks and three CPU tests passed. Maximum
discrepancies were 1.36e−6 for 24 actual attention rows and
6.93e−14 bits for 192 pilot scores. Altering suffix tokens
had zero prefix effect and changed later logits by at least
13.14 at their maximum. A fresh process verified every new
name and ordinary-text score using independent FP64 reductions.
An independent recount checked the decisions. The shared suite
passed before and after the study.

Use the [Makefile](Makefile) and F228's data24 source. Point
CACHE at the F146 cache and use the archived dependencies.
From this directory, keep the same shell and output folder.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

After checking the [numerical gates](../tasks/00222-forest-window.json),
run the main comparison and independent verification.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
