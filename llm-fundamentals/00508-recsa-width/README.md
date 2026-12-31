# F508 · Wider content search transferred to other stories

**Standard replacement, width and content tests passed. The stricter overlap test remains inconclusive.**
[Plan](../tasks/00496-recsa-width.md) · [Checks](../tasks/00496-recsa-width.json)
· [Runner](../dev/recsa_width.py) · [Scoring](../dev/recsa_widthscore.py)
· [Tests](../dev/test_recsa_width.py) · [Audit](../dev/audit508.py)
· Source `9f368a47` · Tag `exp/00508`
· [Data](/home/user/data/research/llm-fundamentals/exp_00508/001_width/verified.json)

**Search16 kept 256 of 275 original answers** and gained 22 others.
Recent16 retained 90 and gained six. The extra cost over Dense was
.00936 [.00809, .01062] bits per predicted subword and the excess
first-choice error rate .000889 [.000378, .001415]. Both upper
bounds clear the limits of .02 bits and .005.

## Repeat without changing the model

Keep [F504](../00504-recsa-nearest/README.md)'s frozen 4K DenseLong,
absolute rotary positions, mean keys and values and multiplicity
weights. At each level Search opens the current group and fills
available places by score. Recent16 scores the same candidates and
opens the latest groups. Full uses ordinary dense attention.

Use 384 other open stories and 64 other windows. These were withheld
from F504 within each test. The tasks can share background text and
previous studies used these open examples. Each story has two edits.
Both must prefer the right name to count a strict win. First scores
a single edit against the whole vocabulary.

| Method | Bits | Correct /262,144 | Strict /384 | Same /275 | First /768 | Cue open on both edits /384 |
|---|---:|---:|---:|---:|---:|---:|
| Full | 2.05250 | 168,776 | 275 | 275 | 360 | — |
| Search8 | 2.09750 | 167,180 | 261 | 238 | 373 | 343 |
| Search16 | 2.06186 | 168,543 | 278 | 256 | 372 | 368 |
| Recent16 | 2.08835 | 167,624 | 96 | 90 | 160 | 96 |

Search16 gained **182 [163, 201]** strict answers and saved .02649
[.02442, .02860] bits over Recent16. It saved .03564 [.03398, .03733]
over Search8 and retained 18 more dense wins. Its first-choice count
was one below Search8. The intersection with Full was 93.09%. The
margin over 90% of Full's wins was 8.5 [−.2, 16.3] stories, so the
stronger requirement of a positive lower bound missed. Intervals use
5,000 paired draws of entire windows or stories.

## Where the difference comes from

The following split is **post hoc**. Use the saved Recent16 leaves,
checking whether any head in any layer reached the cue on each edit.

| Direct access by Recent16 | Cue distance | Full | Search8 | Search16 | Recent16 | Search16 kept |
|---|---|---:|---:|---:|---:|---:|
| Yes, 96 stories | 60–127 | 87 | 89 | 93 | 93 | 87/87 |
| No, 288 stories | 152–433 | 188 | 172 | 185 | 3 | 169/188 |

All 19 lost dense wins were in the second group. Retention there
was 89.89%. The gains over recency were also entirely in this group.
This comparison leaves open whether another method that simply
reaches as far would work. Extra text was placed **before** the
story. The longest dependency was 433 subwords, even though the
input was 4,096. No remote-memory conclusion follows.

## Work and verification

Per head across ordinary queries, width eight used a mean of 149.56
valid scores and 60.06 exact values. Width sixteen used 264.63 and
122.63. There were 192 versus 320 padded slots. The wider answer
queries used 317.23 valid scores on average. This excludes pooling,
ranking, projections and gathering overhead. Speed was not tested.

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the listed dependencies. Original F498 dense forecasts, F504
control excerpts, identity separation, explicit recent selection,
causal edits, fresh replay, independent CPU audit of assignments and
scores and both development suites passed.
