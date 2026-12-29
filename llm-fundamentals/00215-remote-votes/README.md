# F215 · What is lost when the window closes?

**Negative on the joint target** · [Design](../tasks/00203-remote-votes.md)
· [Reader](../dev/offset_attention.py) · [Study](../dev/remote_votes.py)
· [Tests](../dev/test_offset_attention.py) · [Scoring tests](../dev/test_remote_votes.py)
· Source `1e4db712` · `exp/00215`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00215/001_votes/verified.json)

**Eight count-weighted averages recovered 92.92% and 89.42% of the
ordinary loss gap.** They retained 95 and 99 medium pairs. The
second start missed the required 90% recovery. Beyond 640 bytes
both recovered just one pair in 128. General context and specific
evidence need separate tests.

## Which eight entries?

Repeat [F210](../00210-span-probe/README.md) on two frozen Dense
readers. Wide4 retains the current causal block of 128 bytes and
one previous block in layers 1–3, four previous blocks in layer
4. Keep the original positions. For every nonempty excluded prefix
add eight more key/value pairs per head. Unit gives each one vote.
Mass multiplies its vote by the excluded length divided by eight,
by adding the log of that count to the dot product before softmax.

* Mean divides the prefix into eight equal groups and takes each
  group's average K/V using prefix sums. Middle uses the middle
  position from each group. Zero substitutes all zeros.
* First keeps the first eight entries. Recent takes the last
  eight excluded ones. Their weighted versions deliberately give
  a small region all the votes. The [StreamingLLM paper](https://arxiv.org/abs/2309.17453)
  motivated the initial-token check. We test only that intervention
  on these small normalized byte models.
* Only1, Only4 and Lower apply MeanMass to just the first layer,
  last layer or first three layers. All others use Wide4.

## Results

Values show starts 1461 / 1462. Lower bits per byte are better.
Use 32 report passages of 8,192 bytes each, with Edge covering
the first 16 positions of each block. Recovery measures the share
of excess loss above Dense removed from Wide4. Negative values
mean the intervention hurt. A paired win requires both complete
candidate preferences to follow the earlier name. Medium and far
are 256–511 and 640+ intervening bytes, 128 open stories each.
Slots count legal scores across all four layers for one head at 8K.

| Reader | Bits/byte | Edge | Recovery | Medium | Far | Slots |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.7595 / 0.7498 | 0.7706 / 0.7606 | — | 95 / 98 | 33 / 41 | 134,234,112 |
| Wide4 | 2.5752 / 2.3869 | 3.3642 / 3.7923 | — | 92 / 90 | 0 / 0 | 9,240,576 |
| ZeroUnit | 2.2915 / 2.7112 | 3.3258 / 3.7444 | 15.62% / -19.82% | 71 / 39 | 0 / 0 | 9,491,456 |
| ZeroMass | 4.3673 / 4.9571 | 4.5737 / 4.9104 | -98.70% / -157.01% | 51 / 29 | 0 / 0 | 9,491,456 |
| RecentUnit | 2.5574 / 2.3635 | 3.3434 / 3.7742 | 0.98% / 1.43% | 90 / 89 | 0 / 0 | 9,491,456 |
| RecentMass | 4.7142 / 4.6252 | 5.0430 / 4.8963 | -117.81% / -136.73% | 94 / 93 | 1 / 1 | 9,491,456 |
| MiddleUnit | 2.5112 / 2.3561 | 3.3347 / 3.7634 | 3.53% / 1.88% | 95 / 89 | 1 / 2 | 9,491,456 |
| MiddleMass | 4.2721 / 4.1839 | 4.9792 / 4.7826 | -93.46% / -109.78% | 94 / 91 | 3 / 2 | 9,491,456 |
| FirstUnit | 2.5451 / 2.3722 | 3.3610 / 3.7949 | 1.66% / 0.90% | 94 / 91 | 6 / 4 | 9,491,456 |
| FirstMass | 2.4533 / 2.3468 | 3.0972 / 3.0596 | 6.71% / 2.45% | 69 / 91 | 28 / 26 | 9,491,456 |
| MeanUnit | 2.5153 / 2.3621 | 3.3325 / 3.7734 | 3.30% / 1.51% | 93 / 91 | 0 / 0 | 9,491,456 |
| MeanMass | 0.8880 / 0.9231 | 1.2291 / 1.2447 | 92.92% / 89.42% | 95 / 99 | 1 / 1 | 9,491,456 |
| Only1 | 1.3370 / 1.4246 | 1.7018 / 1.7512 | 68.19% / 58.78% | 95 / 100 | 0 / 0 | 9,304,064 |
| Only4 | 2.4431 / 2.1777 | 3.1673 / 3.5811 | 7.27% / 12.78% | 92 / 90 | 0 / 1 | 9,300,992 |
| Lower | 0.9645 / 1.0183 | 1.3029 / 1.3403 | 88.71% / 83.60% | 95 / 99 | 0 / 0 | 9,431,040 |

MeanMass used 7.07% of Dense legal attention scores. Prefix sums,
padded rectangles and data movement also cost work. The number
of summaries and exact neighbors is bounded, giving linear
attention work at fixed width. We did not measure throughput here.

**Content and vote count both mattered.** MeanMass reduced loss
against ZeroMass by 3.4793 [3.4485, 3.5078] and 4.0340 [4.0052,
4.0626] bits per byte. Against MeanUnit the gains were 1.6273
[1.6086, 1.6450] and 1.4391 [1.4228, 1.4553]. Both contrasts
cleared the 0.005 floor with positive lower bounds from 5,000
paired passage draws on both starts. Layer one alone recovered
59–68% of the gap. Neither full MeanMass run came within 0.05
bits of Dense. Both passed the 80% medium recall floor.

FirstMass kept 28 and 26 far pairs, at a substantial cost to
ordinary prediction. A strong opening-position bias is plausible
on this fixture. The [shift test](../00217-prompt-shift/README.md)
moves both mentions deeper in the context.

## Reproduction

Eleven CPU tests and the shared suite passed. Recheck the F210
references, direct FP64 masks and causal edits before running.
Independent scoring after model reload reproduced the measurements.
No training or closed exam. From this directory on the 4090 with
archived F157, F158, F195 and F210, use the F146 cache.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify
```
