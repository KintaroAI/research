# F505 · Large old summaries can overwhelm a frozen reader

**Negative. Limiting the weight of old groups helped substantially.**
[Plan](../tasks/00493-recsa-frontier.md) · [Checks](../tasks/00493-recsa-frontier.json)
· [Attention](../dev/recsa_clock.py) · [Study](../dev/recsa_frontier.py)
· [Scoring](../dev/recsa_clockscores.py) · [Fixtures](../dev/test_recsa_frontier.py)
· [Audit](../dev/audit505.py) · Source `af53fb5c` · Tag `exp/00505`
· [Data](/home/user/data/research/llm-fundamentals/exp_00505/001_frontier/verified.json)

The ordinary 16K cost fell from **4.25257 to 2.34960** bits per
subword when all old groups together counted for at most 3,840
original positions. Limiting their apparent age as well brought
the cost to **2.22352**. Omitting them entirely gave **2.14304**.
The best summary configuration lost nine intact pairs against
Local [−16, −3]. Every method missed all interrupted pairs.

## Make the older part of attention logarithmic

Freeze the 4K-trained DenseLong. Use the last complete 128-ID
block and the visible portion of the current block exactly. For
each earlier complete block take 16 averages over consecutive
groups of eight rotated keys and unrotated values. Combine adjacent
blocks by concatenating and averaging neighboring pairs. Each
parent again has 16 summaries. Use the binary decomposition of
the number of older blocks to select one subtree at each occupied
scale. Each query scores that list once. There is no per-query
search of the whole history. This version lacks a path for opening
one of those older summaries on demand.

If 13 earlier blocks precede the local band, the parts cover
eight, four and one blocks. All three contribute 16 keys each.
Raw gives each key of the largest part 64 times a single
word's weight before the dot products. Cap reduces all
multiplicities proportionally once their sum exceeds 3,840.
Bound changes each summary's rotary phase to keep its center
at most 3,840 positions behind the start of the query block.
Several groups can then share a center. Within-group offsets
remain unchanged. Both uses both adjustments. Stored means
remain fixed.

## Same frozen Transformer throughout

| Rule | 16K bits | 65K bits | Intact /128 | Same as 4K /78 | First /256 | Interrupted /128 |
|---|---:|---:|---:|---:|---:|---:|
| 4K reset on matched targets | 2.14265 | 2.09098 | 78 | 78 | — | — |
| Local | 2.14304 | 2.09089 | 74 | 65 | 109 | 0 |
| Raw | 4.25257 | 6.57197 | 33 | 32 | 2 | 0 |
| Bound | 3.53889 | 6.58032 | 44 | 42 | 11 | 0 |
| Cap | 2.34960 | 2.30129 | 59 | 59 | 68 | 0 |
| Both | 2.22352 | 2.18795 | 65 | 64 | 84 | 0 |

The 16K test uses 28 matched windows with 512 targets each.
The secondary 65K column uses every fourth endpoint. The reset
row for names refers to the same 128 F435 intact questions at
4K. First counts vocabulary winners on individual intact edits.
Other name scores require both preferences at 16K. Local missed
the required intersection of 71 despite meeting both ordinary
limits. Both cost .08087 [.06964, .09246] extra bits and .01242
[.00809, .01639] more first-choice errors. Intervals use 5,000
paired bootstrap samples over complete stories or windows.

At 16K and 65K the average visible local counts were 191.50 and
192.25 per query. The additional old counts averaged 55.125 and
71.719, peaking at 96 and 128. The padded tensors score 368 and
400 positions per query, including the 256 local slots. Work
in attention products grows as O(n log n) at fixed width.
The eager implementation materializes intermediate scores.
No latency or equal-quality claim.

## Checks and limitations

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with F146 and the listed archives. Direct means, position shifts,
masking and constant-key tests passed. Dense 4K resets matched.
Fresh replay, CPU checks on every partition and decision, and
both development suites passed. These attention products use
FP32 with BF16 projections. Dense resets use BF16 FlashAttention.

All intact questions fit inside four local layers. Every remote
cue in the interrupted panel fell inside a 512-word mean.
[F506](../00506-recsa-aging/README.md) tests a fixed prior per
scale at two exact window sizes.
