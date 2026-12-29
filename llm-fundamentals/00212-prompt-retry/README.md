# F212 · Reopen all the keys for four queries

**Passed for an explicit request** · [Plan](../tasks/00200-prompt-retry.md)
· [Reader](../dev/prompt_retry.py) · [Tests](../dev/test_prompt_retry.py)
· Code `f85937bc` · `exp/00212`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00212/001_retry/verified.json)

**Four exact reads increased Search from 91 and 93 correct pairs
to 95 and 99.** The largest change came in a secondary control.
The local reader went from zero on both starts to 97 and 99.
Spending the same four reads 64 positions earlier left it at zero.
These readers received a request at precisely the right moment.

## Test

Freeze the same [F157](../00157-story-normalized-long/README.md) Dense models
as in [F210](../00210-span-probe/README.md). Preserve past keys
and values computed under the cheap policy at every layer.
Local uses the causal current and previous 128-byte block. Search
uses the [F189](../00189-search-transfer/README.md) Key reader
with 32-byte tiles, four reopened leaves, outliers and means with
the corresponding multiplicities. This Search is an inference
intervention on frozen Dense weights. The native Key training
experiment [F202](../00202-branch-long/README.md) uses a different
operator with a smaller representation of distant blocks.

Ask gives the position immediately preceding the second name.
In each layer, replace the ordinary attention outputs for four
queries starting there with exact attention over that layer's own
K/V, masking future keys. The previous mention and its location
stay unknown. Higher layers therefore see updates made by lower
layers at these positions. The rest of the past can still differ
from a Dense history. No fresh optimization or retrieval training.

## Results

Scores require both complete names to win under the two different
first mentions. Medium gaps span 256–511 bytes and long gaps start
at 640. Both buckets contain 128 stories, all within 2,048 bytes.
Influence is the median change in log odds favoring the correct
name in bits, averaged across the two contexts. Columns show starts
1461 / 1462. Times are seconds for both buckets together, 1,024
padded candidate sequences in batches of eight on one 4090, including
score extraction. Peak is PyTorch allocated MiB.

| Reader and request | Medium | Long | Medium influence | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Dense | 95 / 98 | 33 / 41 | 8.05 / 10.18 | 1.076 / 1.078 | 276.6 / 276.6 |
| Local Base | 0 / 0 | 0 / 0 | -0.02 / -0.02 | 0.72 / 0.722 | 293.6 / 293.6 |
| Local Ask | 97 / 99 | 29 / 47 | 9.91 / 10.32 | 0.884 / 0.885 | 292.7 / 292.7 |
| Local Stale | 0 / 0 | 0 / 0 | -0.02 / -0.02 | 0.883 / 0.886 | 292.7 / 292.7 |
| Local First | 2 / 7 | 1 / 2 | -0.01 / 0.0 | 0.88 / 0.886 | 292.7 / 292.7 |
| Local Before | 1 / 0 | 0 / 0 | -0.02 / -0.02 | 0.882 / 0.887 | 292.7 / 292.7 |
| Local Late | 91 / 90 | 15 / 34 | 7.99 / 8.17 | 0.885 / 0.889 | 292.7 / 292.7 |
| Local Warm | 74 / 79 | 8 / 19 | 6.13 / 4.87 | 0.889 / 0.893 | 292.7 / 292.7 |
| Search Base | 91 / 93 | 21 / 17 | 7.42 / 8.25 | 4.257 / 4.247 | 1272.3 / 1272.3 |
| Search Ask | 95 / 99 | 35 / 39 | 8.03 / 10.2 | 4.385 / 4.388 | 1272.3 / 1272.3 |
| Search Stale | 91 / 93 | 21 / 18 | 7.42 / 8.25 | 4.383 / 4.383 | 1272.3 / 1272.3 |
| Search First | 92 / 94 | 20 / 23 | 7.39 / 8.35 | 4.398 / 4.379 | 1272.3 / 1272.3 |
| Search Before | 91 / 93 | 20 / 18 | 7.4 / 8.25 | 4.392 / 4.385 | 1272.3 / 1272.3 |
| Search Late | 93 / 97 | 33 / 37 | 8.05 / 10.15 | 4.39 / 4.378 | 1272.3 / 1272.3 |
| Search Warm | 95 / 98 | 34 / 41 | 8.02 / 10.19 | 4.397 / 4.385 | 1272.3 / 1272.3 |

Base never reopens dense attention. Stale starts 64 queries before
Ask. First opens just the first query. Before opens the four just
before Ask and Late shifts all four forward one position. Warm adds
16 preceding exact queries to Ask. It hurt Local. An expanded call
can change the states consumed by the next layer. More exact work
in a partially changed model need not improve the score.

Search Ask met the 80% threshold. Its medium gains over each of
Base and Stale were 3.13 [0.78, 6.25] and 4.69 [1.56, 8.59]
percentage points. Four and six stories changed from miss to hit
and none the other way. The intervals are percentile bounds on
5,000 paired whole-story resamples conditional on the models.
The advantage for Search is small. Both starts use the same open
text. Local Ask gained 75.78 and 77.34 points over its zero controls.
A count slightly above Dense on a probe does not imply that the
outputs match Dense or improve general prediction.

## Work and storage

Costs below are per sequence, layer and head at 2,048 positions.
The ordinary reader always runs. Additional work includes the
rectangle below and a scatter of the new responses. Dense covers
2,098,176 legal scores. Search also scores 1,488 legal beam candidates
among 3,008 allocated. Building its exception tables requires a pass
per level, with O(n log n) total work for fixed width and beam.
Local has linear ordinary work.

| Component | Legal scores, mean | Allocated rectangle |
|---|---:|---:|
| Local | 377,856 | 507,904 |
| Search | 902,144 | 1,540,096 |
| Extra Ask | 2,487.66 | 8,192 |
| Extra Stale | 2,231.66 | 8,192 |
| Extra Before | 2,471.66 | 8,192 |
| Extra Late | 2,491.66 | 8,192 |
| Extra First | 620.41 | 2,048 |
| Extra Warm | 12,278.28 | 40,960 |

These are logical and rectangular scores, excluding the projection
and MLP work. A streaming implementation retaining every FP32
K/V pair needs 16 MiB per 2K sequence at four layers and width 256,
before indices. The measured implementation is batched prefill.
The time measurements are single runs. With O(log n) calls of
bounded width over n arrivals, the exact rectangles add O(n log n)
work. Calling at every position would reintroduce quadratic work.

## Why this might overstate memory

An [independent review](/home/user/data/research/llm-fundamentals/exp_00212/review.md)
identified three limitations. The [recount](../dev/inspect_prompt_retry.py)
uses the [stored scores](/home/user/data/research/llm-fundamentals/exp_00212/splits.json).

* On 124/128 medium stories the earlier spelling ends inside the
  first 256 bytes. Local still has full causal access there.
  Search covers the entire earlier spelling on 126. Even its **last**
  scored query has full coverage on 81. All its gains came on the
  other 47. Move the whole pair later to test a damaged source.
* Local Ask preferred the supplied name more often. Yet the full
  name cost 7.12 and 7.14 bits on average versus 4.14 and 3.83 for
  Dense. The other name became even less likely. This task ranks
  candidates and does not measure uncued generation.
* On 85 medium pairs the competing names share an initial, including
  78 Lily/Lucy stories. That first byte cancels in the comparison.
  Local Late got 77 and 76 of those, but only 14 and 14 of the 43
  different-initial pairs. Later bytes are scored conditional on
  earlier candidate bytes. The caller's exact request signal is
  shared across both contexts and both continuations.

## Checks

Five tests, the shared suite, edits and an independent recount
passed. All 512 Dense paired outcomes agreed with F195. The
maximum difference versus F189 on pilot logits was below 0.000078,
versus direct causal reads below 0.000093. Future edits changed no
tested prediction. Rerunning both readers with independent name
normalization reproduced the verdict. No closed exam.

Use F146, F157, F158 and F195. Check admission before continuing.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify
../dev/venv/bin/python ../dev/inspect_prompt_retry.py "$work" \
  ~/data/research/llm-fundamentals/exp_00158/001_names
```
