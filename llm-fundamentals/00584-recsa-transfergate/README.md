# F584 · Does the trigger transfer without recalibration?

**Passed on new stories** · [Plan](../tasks/00572-recsa-transfergate.md) · [Checks](../tasks/00572-recsa-transfergate.json)
· [Runner](../dev/recsa_transfergate.py) · [Source and forecasts](../dev/recsa_transfergate_data.py)
· [Scoring](../dev/recsa_transfergate_score.py) · [Fixtures](../dev/test_recsa_transfergate.py)
· [Independent audit](../dev/audit584.py) · [Policy checks](../dev/audit584_model.py)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00584/001_transfergate/verified.json)
· Source `5cf55542` · Tag `exp/00584`

**Detect retained 89.06% of the gain at 20.19% of Original’s
intact lookups.** The inexpensive Peak rule retained 87.31% at
19.99%. Both passed the 80% requirement here. [F582](../00582-recsa-changeprice/README.md)
had seen encouraging point estimates on a smaller sample, but
the uncertainty there left room for either to miss.

### What does the 89% measure?

Use 2,304 positions in a different open TinyStories shard.
Move the 128 subwords immediately preceding each return
4,096 steps into the past. Start scoring at the **first** returning
token. Compare with an otherwise identical history in which the
earlier passage has been replaced. Compare each policy with Never,
which can still adjust local context and copy exact phrases.
Subtract the improvement with the passage missing to measure
how much it helps to have the source available.

| Schedule | Gain on interrupted text | Gain with source missing | Difference | Kept | Contacts | Calls on interrupted text | Calls on intact text |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.022696 | 0.000113 | 0.022583 | 100.00% | 1,376 | 21,724 | 17,089 |
| Four | 0.010928 | 0.000446 | 0.010481 | 46.41% | 912 | 8,994 | 149 |
| Two | 0.011927 | 0.000491 | 0.011436 | 50.64% | 978 | 9,771 | 383 |
| Positive | 0.013975 | 0.000519 | 0.013455 | 59.58% | 1,079 | 11,720 | 1,803 |
| Tail | 0.011310 | 0.000459 | 0.010851 | 48.05% | 913 | 4,334 | 84 |
| Pace | 0.009454 | 0.000308 | 0.009147 | 40.50% | 710 | 6,739 | 6,111 |
| Never | 0.000000 | 0.000000 | 0.000000 | 0.00% | 0 | 0 | 0 |
| Peak | 0.020491 | 0.000774 | 0.019717 | 87.31% | 1,280 | 12,411 | 3,416 |
| Total | 0.020614 | 0.000709 | 0.019906 | 88.14% | 1,288 | 12,544 | 3,507 |
| Suffix20 | 0.017027 | 0.000525 | 0.016502 | 73.07% | 1,171 | 12,145 | 3,469 |
| Detect | 0.020849 | 0.000736 | 0.020113 | 89.06% | 1,336 | 12,630 | 3,450 |

Gains are bits per subword over the first 128 tokens back. A
contact means that at least one issued read after return overlapped
the earlier passage. Each call column covers all 36,864
opportunities in the corresponding 512-token jobs.

### What changed?

Keep [F575](../00575-recsa-defer/README.md)'s conditional read
and the same [F574](../00574-recsa-warrant/README.md) prior of
95% on the recent context with short phrase votes. Four asks
for at least four bits of cumulative evidence against the long
local context. Detect can also permit an Original request if
the preceding 32 tokens look like a return. Peak tests the
single largest cost in those observations under the 512-token
model. Total sums them. Suffix20 compares the cost under the
96-token model on recent suffixes. The four new permissions use
F582’s saved weights and cutoffs without fitting to this shard.

Detect saved .020113 [.018183, .022201] after the missing-source
subtraction. Its margin over 80% of Original was .002046
[.001296, .002763]. Peak and Total also passed, with margins of
.001650 [.000703, .002578] and .001839 [.001045, .002597].
This test establishes transfer of the cost and retention target.
It does not establish a need for a learned detector.

Detect saved .02319, .03976, .01634 and .00410 bits over Never
in successive 32-token parts of the interrupted target. On
intact targets it cost **.000116 extra** [.000047, .000190]
versus the recent anchor. This is a small measurable loss inside
the .002 limit. The uninterrupted 512-step jobs cost 2.117644
versus 2.117589. On interrupted jobs it spent 12,630 of 21,724
calls. The quarter budget applies only to intact text. Forecast
replay computes even refused lookups for controls and gives no
wall-time estimate.

### Controls and limits

The open shard is separate from the F257 training and reporting
shards. Neither the source nor the target 128-token sequences
matched a full window anywhere in those two streams or any F564
target ending. Shorter overlaps remain possible. A block exchange
can split words and sentences and a target may cross a story
boundary. Test sentence joins separately. Fixed weights, actual
previous tokens, no closed evaluation. Intervals use 5,000 paired
circular resamples of blocks of 64 consecutive jobs because earlier
history overlaps.

Run the [Makefile](Makefile) on an RTX 4090 with the archived
inputs, the local TinyStories JSON files and a fresh OUT. Use
`make test preflight`, inspect the checks, then `make run verify`.
The supplied passage pilot beat displacement by .85862 bits,
the aligned histories matched and perturbing future tokens left
earlier predictions and alarms unchanged.
A fresh run reproduced the results. Independent CPU checks rebuilt
9,000 stories, the token stream, shifts, visible histories, sampled
searches, votes, mixture costs, contacts and all intervals and
decisions. Both development suites passed.

In a [descriptive comparison](/home/user/data/research/llm-fundamentals/exp_00584/contrast.py)
using the same draws, Detect saved .000396 [−.000091, .000884]
over Peak and .000207 [−.000316, .000760] over Total.
**1,562 of 2,304** targets contained a double newline. This makes
a check with entire source and target inside one story important.
