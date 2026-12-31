# F492 · Which readers keep their ordinary predictions in long histories?

**Tree first and Local passed. Tree alone stayed stable but missed the dense reset.**

[Plan](../tasks/00480-recsa-tail.md) · [Checks](../tasks/00480-recsa-tail.json)
· [Histories](../dev/recsa_prefix.py) · [Runner](../dev/recsa_tail.py)
· [Tests](../dev/test_recsa_tail.py) · [CPU audit](../dev/audit492.py)
· Source `64913fc0` · Tag `exp/00492`
· [Data](/home/user/data/research/llm-fundamentals/exp_00492/001_tail/verified.json)

**Local alone scored best.** Starting with two tree layers and
finishing with two local layers beat the 4K dense reference by
.02977 bits per subword at 65K. Local beat that reference by
.03985 bits. Exchanging the distant text changed 154 first
choices for the mixed reader and none for Local. The exchange
showed no clear benefit from the original older text.

## Score the same words

Use the open F257 report stream after the first 65,536 positions.
Score the final 512 next words of each of 28 disjoint 65K blocks.
Recompute from scratch at each length, always keeping the same
query positions. All values are bits per subword. Lower is better.
For 131K use every second endpoint and for 262K every fourth.
These last two columns have different target sets. Compare them
to the matching subset of resets. The archive has all intervals.

| Frozen weights | 1K | 4K | 16K | 65K | 131K | 262K |
|---|---:|---:|---:|---:|---:|---:|
| Targets | 14,336 | 14,336 | 14,336 | 14,336 | 7,168 | 3,584 |
| DenseLong | 2.11956 | 2.14265 | 5.20259 | 6.86117 | 7.14433 | 7.26292 |
| Tree | 2.17636 | 2.19649 | 2.20473 | 2.21087 | 2.12417 | 2.15685 |
| Local then tree | 2.15900 | 2.17067 | 2.18152 | 2.18666 | 2.08859 | 2.12440 |
| Tree then local | 2.11111 | 2.11155 | 2.11183 | 2.11288 | 2.02173 | 2.06686 |
| Local | 2.10267 | 2.10278 | 2.10312 | 2.10281 | 2.00744 | 2.05187 |
| Earlier F420 Dense | 2.07539 | 4.56813 | 6.66230 | 7.10341 | 7.18284 | 7.15859 |
| Earlier F420 Tree | 2.18712 | 2.25979 | 2.33443 | 2.42530 | 2.42005 | 2.54847 |

The five 4K readers come from [F435](../00435-recsa-length/README.md)
and [F480](../00480-recsa-layerwise/README.md). At both 16K and 65K
the four sparse alternatives met the .03 limit against their own 4K
resets. Against Dense reset to 4K, Tree and Local then tree missed
by point estimate. At 65K they cost .06822 [.0570, .0798] and
.04400 [.0320, .0553] extra respectively. Tree then local and Local
passed both tests. F420 readers are diagnostics for the weights in
[F473](../00473-recsa-sampled/README.md). Those earlier timed tests
used a smaller cache precision, generated words and different inputs.

## Change the old words while keeping positions fixed

Exchange the first 61,440 IDs within pairs of 65K blocks, 14 blocks
apart. Keep the most recent 4,096 unchanged. Positive change means
that the original older text helped. Intervals use 5,000 paired
resamples, grouping the two donor blocks together.

| Reader | Changed first choices /14,336 | Mean absolute change | Signed change with 95% interval |
|---|---:|---:|---:|
| DenseLong | 1,658 | .20109 | −.00339 [−.01161, .00506] |
| Tree | 359 | .07249 | +.00077 [−.00364, .00565] |
| Local then tree | 205 | .04334 | −.00343 [−.00894, .00105] |
| Tree then local | 154 | .02715 | +.00012 [−.00108, .00110] |
| Local | 0 | 0 | 0 |

With only the latest 4K present, shifting its rotary positions to
the end of a 65K input changed 88 DenseLong first choices and
lowered its cost by .00028. A common offset cancels in exact
rotary dot products. This measures numerical sensitivity. Longer
relative distances, attention mass and distractors are separate
issues. [F503](../00503-recsa-position/README.md) changes frequencies.
Sequence length can affect arithmetic too. Use the same-shape
exchange above when attributing changes to earlier content.

## Limits and replay

TinyStories consists of short independent stories. Most words
do not require the earlier stories. A successful forecast test
here leaves distant recall unresolved. Earlier histories can
also exceed the range of trained positions. The exact local
layers use the current and previous 128-ID blocks.

Two preliminary checks stopped before comparison. The archived
CPU conversion of nats to bits differed from GPU division by up
to 3.56e−15 bits. The shifted helper initially failed to use the
poolers on the pure tree arm. Both were corrected before admission.
All five archived controls then matched exactly. Run
`make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the listed inputs. A new process reproduced every forecast
and a separate CPU audit checked windows, targets, prices and
decisions. Both development suites passed.
