# F174 · Searching the distant keys of a trained head

**Negative on the planned margin · 29 December 2026** · Source `exp/00174` · Search and scoring `d2e4bc67` · [Plan](../tasks/00162-search-routes.md) · [Verified head and row results](/home/user/data/research/llm-fundamentals/exp_00174/001_routes/verified.json)

**The tree found the strongest distant block about three quarters
of the time.** Always opening the most recent four distant blocks
found it about two fifths of the time. The remaining attention was
spread widely enough that even the best possible four blocks could
capture only 17–19% of distant probability. Keeping summaries of
skipped branches reduced the error in the head's output by about 70%
relative to dropping them. This measures individual heads while
their inputs still come from the original full Transformer.

[Explore a real search one branch at a time](/home/user/data/research/llm-fundamentals/exp_00174/001_routes/comparison.html)

## What a summary contains

Each head has its own 64-number key and 64-number value for each
byte. Average the 32 keys in a block and separately average the 32
values. Two such pairs can be averaged to summarize 64 bytes, and so
on. The query scores these average keys. Open the four best candidates
at each level until four exact 32-byte leaves remain. Keep the
previous 128-byte block and the available part of the current one
exact as well. [Search code](../dev/search_tree.py) · [Published approaches](../../LONG_CONTEXT.md).

Each skipped sibling can still cast a vote. For a disjoint group of
n keys, use `q · mean(k) / 8 + log(n)` in the same softmax as the exact
positions, with `mean(v)` as its value. If all keys agree, this
reproduces n identical scores exactly, even if the values differ.
A single exceptional key surrounded by unrelated keys can disappear
inside the mean. A parent and its children never vote together.

## Four exact leaves per head, query and layer

The slash separates starts 1461 and 1462. Coverage is the fraction of
remote probability in the four exact leaves, averaged per query.
Hit is the fraction that included the highest-mass remote leaf.
Relative RMS is the Euclidean error over all head outputs divided
by the original output norm. Smaller is better. Both metrics of
retrieval exclude all compulsory local positions.

| Selection | Coverage % | Hit % | Relative RMS |
|---|---:|---:|---:|
| First | 1.19 / 0.87 | 0.60 / 0.14 | 0.800 / 0.784 |
| Recent | 11.41 / 12.41 | 40.26 / 38.38 | 0.717 / 0.695 |
| Rotated query | 3.80 / 3.44 | 6.93 / 7.34 | 0.782 / 0.769 |
| Tree by mean key | 15.97 / 17.07 | 75.45 / 76.89 | 0.647 / 0.628 |
| Tree by coordinate bounds | 14.41 / 15.78 | 65.09 / 63.54 | 0.675 / 0.652 |
| Flat scan of all mean keys | 16.97 / 18.10 | 93.03 / 93.89 | 0.634 / 0.615 |
| Best four by exact mass | 17.46 / 18.62 | 100 / 100 | 0.637 / 0.617 |
| Tree by mean, retain summaries | 15.97 / 17.07 | 75.45 / 76.89 | **0.192 / 0.194** |

Mean gained 4.565 and 4.659 points over Recent. Paired row
bootstrap 95% intervals were 4.493–4.637 and 4.596–4.723 points
(10,000 draws). It captured 91.46% and 91.70% of maximum possible
coverage. The required ten-point margin was out of reach. **Even
exhaustive ranking could gain just 6.06 and 6.21 points over Recent.**
Keep the negative result. This pilot also shows why [F162](../00162-name-landmarks/README.md)'s
margin for copying a particular name transfers poorly to diffuse attention.

The remote region held 51.74% and 53.06% of full probability on
average. At least one first-layer head on each start still had
relative RMS above 0.6 with summaries. The next test should retain
summaries for both Mean and Recent, then use the resulting states
in all four layers and measure ordinary text loss.

## Scope and checks

* [F157](../00157-story-normalized-long/README.md) supplied both frozen
  normalized Dense models. Score 128 positions in the second half of
  each of 32 validation rows of 8,192 bytes, all 16 heads across four
  layers, 65,536 queries per start. Full attention supplies the inputs
  and reference. Validation is open. No updates, no closed exam.
* The bounded path considered 50.22 valid summaries on average across
  all levels versus 186 valid leaves for a flat scan. It retained
  22.84 rejected siblings on average. These counts exclude padding.
  Building the index once costs linear work and memory. A query
  ranks at most nine candidates per depth. The full reference,
  flat controls and original hidden states still require dense work
  in this diagnostic. No end-to-end speed claim.
* The constructed test held memory fixed and queried all 128 locations.
  Both rankings found all 128. Flipping only the high bit left the
  original location in four finalists on 64/128 trials. The stronger
  complement control missed 128/128. We recorded this correction
  before scoring validation. The [independent scalar implementation](../dev/search_scalar.py)
  agreed on 160 actual searches, including the rejected partition.
  Suffix edits left results unchanged. The full reference differed
  from the native output by at most 0.00000275.
* All eight fixture tests and the topic suite passed. Replaying the
  first and last rows reproduced the stored measurements exactly.
  An independent reviewer recalculated the contrasts, output errors
  and bootstrap intervals from the saved rows.

## Reproduction

Use `dev/venv`, the two F157 final Dense weights and their
`verified.json`. The [Makefile](Makefile) accepts `F157`, `OUT` and
`CACHE` overrides. Create a missing F146 cache from the original
TinyStories shards with `../dev/venv/bin/python ../dev/story_corpus.py /tmp/tinystories-f146`.
From here run `make test preflight`, check the setup results, then
`make run verify page`. The [diagnostic](../dev/search_routes.py) checks
corpus and checkpoint SHA-256 digests. One RTX 4090, FP32, TF32 off.
