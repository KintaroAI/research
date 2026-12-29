# F217 · A later request can be too late

**Negative for Local and the additional Search request** · [Design](../tasks/00205-prompt-shift.md)
· [Reader](../dev/prompt_shift.py) · [Tests](../dev/test_prompt_shift.py)
· [Audit](../dev/audit217.py) · Source `4eb9ba07` · `exp/00217`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00217/001_shift/verified.json)

**When both mentions moved 6,144 bytes later, Local Ask dropped
from 97 and 99 paired wins to 11 and 23.** Search alone kept
119 and 118 pairs. Asking Search to reopen everything for four
queries showed no reliable additional advantage. The ability to
request a full read does not guarantee the right information
will be there to recover.

## Same gap, new location

Repeat [F212](../00212-prompt-retry/README.md) in 8,192-byte
inputs on both frozen F157 Dense readers. Every matched set of
four prompts gets the same prefix of ordinary report text ending
in two newlines. Use rows 512–767 in order. Both marked names
shift by 48 full blocks without changing their gap, within-block
position or within-tile position. The medium test has 128 stories
with 256–511 intervening bytes. The far test has 128 with 640+.

Every candidate is scored as a sum of next-byte log probabilities
conditioned on its earlier letters. To win a pair, the complete
correct name must be preferred in both versions of the prompt.
Median is the signed effect in bits averaged over the two prompts
per story. Correct bits is the negative log probability of the
whole matching candidate. Lower is better.

* Local reads the current causal block and one preceding 128-byte
  block. Search adds [F189](../00189-search-transfer/README.md)
  key selection with 32-byte tiles, four reopened leaves and
  count-weighted summaries.
* Base uses only that policy. Ask adds four full prefix reads in
  every layer starting at the query preceding the second spelling.
  Stale spends four reads 64 queries earlier, requiring advance
  notice. The earlier spelling's location is never supplied.
* Use the actual stored keys and values under each cheap policy.
  In pilot checks layer one matched Dense at the earlier spelling,
  layer four differed and the later request left those states intact.

## Results

Starts 1461 / 1462. The original column uses the same stories
in the unshifted F212 test.

| Reader | Medium original | Medium now | Median | Correct bits | Far original | Far now | Far correct bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 95 / 98 | 120 / 119 | 10.93 / 11.27 | 2.63 / 2.53 | 33 / 41 | 106 / 103 | 4.81 / 4.68 |
| LocalBase | 0 / 0 | 0 / 0 | -0.02 / 0.02 | 21.22 / 26.43 | 0 / 0 | 0 / 0 | 21.07 / 23.60 |
| LocalAsk | 97 / 99 | 11 / 23 | 0.36 / 0.80 | 21.73 / 22.99 | 29 / 47 | 3 / 12 | 18.83 / 21.31 |
| LocalStale | 0 / 0 | 0 / 0 | -0.02 / 0.01 | 21.13 / 26.16 | 0 / 0 | 0 / 0 | 21.08 / 23.48 |
| SearchBase | 91 / 93 | 119 / 118 | 12.15 / 11.86 | 3.08 / 2.92 | 21 / 17 | 95 / 86 | 5.64 / 5.81 |
| SearchAsk | 95 / 99 | 122 / 118 | 10.20 / 11.09 | 3.20 / 2.90 | 35 / 39 | 100 / 95 | 6.89 / 5.81 |
| SearchStale | 91 / 93 | 119 / 118 | 11.86 / 12.13 | 3.10 / 2.92 | 21 / 18 | 96 / 88 | 5.60 / 5.70 |

Both Dense controls easily passed the 32-pair admission floor with
positive median influence. Local Ask beat Base and Stale, with
lower 95% bounds of 3.91 and 11.72 percentage points for each
contrast. It missed the 80% Dense threshold on both starts.
Search Ask reached that threshold but failed both improvement
tests. Against Search Base, the gains were 2.34 [−2.34, 7.81]
and 0.00 [−5.47, 5.47] percentage points. Intervals use 5,000
shared whole-story draws. The saved results include gains, losses
and overlaps for each comparison.

**The Dense improvement was unexpected.** Moving both mentions
raised its far score from 33 and 41 to 106 and 103. The position
signal, length of earlier history and competing content all changed.
Holding the gap fixed does not isolate the quality of the stored
source. Give the early prompt the later position vectors before
adding earlier text to distinguish their contributions.

## Possible distractors

Count case-insensitive whole words. In the medium bucket, 34
prefixes had neither name, 76 only the first alternative, 5 only
the second, and 13 both. Far counts were 50, 43, 17 and 18. Keep
all stories. These groups can differ in name and initial as well.

| Medium | Neither /34 | Any /94 | Same initial /85 | Different /43 |
|---|---:|---:|---:|---:|
| Dense | 33 / 33 | 87 / 86 | 83 / 81 | 37 / 38 |
| LocalBase | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| LocalAsk | 0 / 2 | 11 / 21 | 9 / 20 | 2 / 3 |
| LocalStale | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| SearchBase | 32 / 30 | 87 / 88 | 79 / 79 | 40 / 39 |
| SearchAsk | 33 / 31 | 89 / 87 | 82 / 81 | 40 / 37 |
| SearchStale | 32 / 30 | 87 / 88 | 79 / 79 | 40 / 39 |

## Work

Per sequence, layer and head, Local allocates 2,080,768 score
positions with 1,560,576 legal. Search allocates 7,471,104 with
4,964,352 legal plus 16,640 ranking positions and index work.
Dense has 33,558,528 legal. Each request adds 32,768 allocated
positions, 27,064 legal on average for Ask and 26,808 for Stale.
A full four-layer FP32 K/V history is 64 MiB per sequence.
A bounded number of full reads adds linear score work. A full
read for each position would be quadratic.

Single warmed observations for 1,024 padded sequences per reader,
eight at once on a 4090. These include the ordinary forward even
where a requested read replaces its output. No generation timing.

| Reader | Seconds | Peak allocated MiB |
|---|---:|---:|
| Dense | 9.173 / 9.188 | 949.0 / 949.0 |
| LocalBase | 3.191 / 3.190 | 1013.0 / 1013.0 |
| LocalAsk | 3.813 / 3.816 | 1013.0 / 1013.0 |
| LocalStale | 3.814 / 3.817 | 1013.0 / 1013.0 |
| SearchBase | 14.960 / 14.931 | 5746.5 / 5746.5 |
| SearchAsk | 15.582 / 15.583 | 5746.5 / 5746.5 |
| SearchStale | 15.566 / 15.611 | 5746.5 / 5746.5 |

## Verification

Six tests and the shared suite passed. Independently reconstructed
every input, recovered the F195 outcomes and F212 pilot scores,
checked causality, direct sums and source identity, reloaded for
independent scoring and audited all saved counts and intervals.
Reused open stories only. No training or closed exam. Use the
archived dependencies and F146 cache on the 4090.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```
