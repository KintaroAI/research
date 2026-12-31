# F523 · A better locator recovered 24 more answers and kept all 103 previous ones

**The full scan passed. The tree comparison was inconclusive.**
[Plan](../tasks/00511-recsa-minedread.md) · [Checks](../tasks/00511-recsa-minedread.json)
· [Reader](../dev/recsa_minedread.py) · [Measures](../dev/recsa_minedread_metrics.py)
· [Tests](../dev/test_recsa_minedread.py) · [CPU audit](../dev/audit523.py)
· Source `82e3e6ae` · Tag `exp/00523`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00523/001_minedread/verified.json)

With exhaustive search, the frozen reader solved **127 of 384
interrupted pairs** using a locator trained against hard competitors.
It kept all 103 previous wins. Exactly 266 of 295 original intact
wins survived, the minimum to pass. The cheaper tree solved 98.
It gained 30 and lost 20 against its own baseline.

## What this can tell us

[F520](../00520-recsa-mining/README.md) already knew which
interrupted stories had both a correct locator hit and a reader
win when handed the correct address. That predicts the gains
if no missed address solves a pair. We tested that assumption
by processing both edits through the actual reader. Whether the
new locators would damage intact answers was still unknown.

Use the same 384 [F452](../00452-recsa-unseen/README.md) open
stories at 16K. Lead inserts 15,360 unrelated subwords before
both mentions. Gap puts them in between. Each story has two
versions differing only in the earlier name. A strict pair win
means favoring each name over the other under its own edit.
First counts correct choices over the entire 10,000-wordpiece
vocabulary. Both requires both edits to win that test.

Keep all weights fixed. Base uses the original [F441](../00441-recsa-locate/README.md)
locator. Random and Hard use its two F520 continuations after
2,048 updates, with one random or strong competing mention per
example. Omit the candidate word and mask other detected names
in the search views. Both edits then yield exactly the same
ranking inputs. The question time is supplied. The locator
never receives the answer, correct address or placement flag.

Scan scores all eligible detected mentions at least 512 positions
back. Group uses the [F444](../00444-recsa-index/README.md)
content tree with beam eight. Replay the F520 Gap rankings after
reproducing their first choices. Compute all Lead proposals afresh.
Follow [F516](../00516-recsa-transferage/README.md) at the question
only. In every layer of Age4, replace a pooled summary with the
chosen aligned group of eight real keys and values. Put the keys
128 to 121 positions behind the query, keeping the total prior
unchanged. Keep Age4 unchanged when the group is already local.

## Interrupted answers and the cost to intact stories

| Search | Locator | Gap hits | Gap wins | Gap first /768 | Gap both | Lead wins | Same Lead /295 | Lead first /768 | Lead both |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Age4 | — | — | 0 | 38 | 0 | 295 | 295 | 379 | 154 |
| Scan | Base | 132 | 103 | 131 | 35 | 269 | 268 | 362 | 138 |
| Scan | Random | 137 | 109 | 135 | 37 | 267 | 264 | 365 | 140 |
| Scan | Hard | 157 | 127 | 158 | 47 | 267 | 266 | 362 | 139 |
| Group | Base | 112 | 88 | 118 | 31 | 277 | 274 | 366 | 144 |
| Group | Random | 110 | 83 | 116 | 28 | 270 | 269 | 365 | 141 |
| Group | Hard | 126 | 98 | 129 | 33 | 270 | 269 | 359 | 140 |

All Gap wins occurred on the correct group. Every hit gave exactly
the [supplied-address](../00514-recsa-confirmage/README.md)
scores and first choices. Therefore **every predicted gain and loss
matched**, including across the changed tree searches. This is
specific to these edits. The supplied address solved 297 pairs,
leaving 87 failures even with the correct group.

| Hard against | New hits | New wins | Lost hits | Lost wins | Same wins | Net Gap wins [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Scan Base | 26 | 24 | 1 | 0 | 103 | +24 [15, 34] |
| Scan Random | 20 | 18 | 0 | 0 | 109 | +18 [10, 27] |
| Group Base | 40 | 30 | 26 | 20 | 68 | +10 [−4, 24] |
| Group Random | 41 | 33 | 25 | 18 | 65 | +15 [1.98, 29] |

The Scan gain passed both ten-win floors and both positive lower
bounds. Group reached the point thresholds, but its interval
against Base crossed zero. Intervals are 5,000 paired percentile
draws over entire stories, seed 5231. Counting both full-vocabulary
choices first also favors Hard Scan. It kept all 35 Base pairs
and added 12. Hard Group kept 20, lost 11 and added 13.

On Lead the relevant mention was always local and excluded from
remote search. Hard Scan kept 264/269 Base wins and Hard Group
262/277, clearing the 90% retention requirement for each. Of the
Age4 intact wins previously preserved by Base, they kept 264/268
and 262/274. Compared with untouched Age4, Hard Scan lost 29 and
added one. Hard Group lost 26 and added one. Hard Scan's safety
margin was zero. Each address rule was called on every story,
including intact cases. Hard Scan fell back to untouched attention
on zero Gap and three Lead stories, Hard Group on two of each.

## Work and remaining limits

| Locator | Gap comparisons, Group | Lead comparisons, Group | Same Gap Scan wins | Added vs Scan | Lost vs Scan |
|---|---:|---:|---:|---:|---:|
| Base | 46,194 | 46,180 | 79/103 | 9 | 24 |
| Random | 46,177 | 46,142 | 78/109 | 5 | 31 |
| Hard | 46,157 | 46,138 | 93/127 | 5 | 34 |

Scan always needed 245,130 Gap and 246,003 Lead comparisons. Both
panels matched Group work within 0.1% across locators. Hard Group
used 18.83% of the Gap comparisons but kept only 73.2% of Scan's
wins. No Group rule met F516's separate 80% goal. These costs exclude
embedding, building the tree and reading. A new locator changes the
content partitions as well as the ranking. The tree result cannot
separate those effects.

The question time, detected-name vocabulary and original two-name
contrast make this a specialized test. One seed and reused open
stories cannot establish transfer. The known Gap intersections
informed the decision thresholds. Next test whether stronger
ordering on a fixed list can improve real answers while protecting
intact cases, counting any extra reads and new misses.

## Verification

The first setup check on a 4090 stopped before the comparison.
Base locator scores differed from the archive by up to .0010033,
above the .00001 limit. The failure log is preserved in
`preflight-4090-locator.log`. With the locator on its original
3090 and the reader on its original 4090 all three Gap score
vectors and the Base Lead vector matched exactly. First addresses
and costs matched. Both edits and hidden-answer changes gave the
same search inputs. First-batch reader controls, local fallback,
future isolation, frozen weights and strict ties passed.

Use the [Makefile](Makefile) with a fresh OUT, the F146 cache
and listed archives. Expose the reader GPU first and locator GPU
second. Run `make test preflight`, inspect and admit, then
`make run verify`. Age4 and Base reuse the verified F516 results.
The two continued locators each need 3,072 new reader prompts per
pass. Fresh replay of all predictions and rankings, independent
CPU reconstruction of the searches, decisions and identity counts,
and both development suites passed.
