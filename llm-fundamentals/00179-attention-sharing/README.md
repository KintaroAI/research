# F179 · Share the route for 32 bytes and score every query afresh

**Passed on the recorded report queries · 29 December 2026** · Source `exp/00179` · Replay `259f8b5f` · [Plan](../tasks/00167-attention-sharing.md) · [Scores by layer and span](/home/user/data/research/llm-fundamentals/exp_00179/001_sharing/verified.json)

**The same addresses stayed useful longer than the same weights.**
Using the preceding query for selection and voting gave 0.393 and
0.395 relative output error. Keeping exactly those addresses while
using the current query for voting reduced this to 0.183 and 0.182.
Searching from scratch gave 0.181 on both starts.

## How long can a selection last?

Use the first query of each aligned tile to select four old leaves
and record its skipped siblings. Later queries read those same
addresses and calculate fresh scores. Every byte sees its own
causal recent history. No future query affects a choice.

The table covers report row 32 on starts 1461 / 1462. Each has
8,192 sampled head queries. RMS compares output vectors to Full.
TV is the total variation of the attention row. Smaller is better.
A peak hit means a selected leaf had the greatest full remote mass.

| Selection | Relative RMS | TV | Peak % | Index probes per query |
|---|---:|---:|---:|---:|
| Recent | .2020 / .2024 | .1839 / .1885 | 21.7 / 22.3 | 0 |
| Fresh | .1808 / .1807 | .1690 / .1742 | 73.1 / 76.7 | 46 |
| Preceding route | .1830 / .1825 | .1698 / .1751 | 69.9 / 72.5 | 46 |
| Share 8 | .1839 / .1840 | .1702 / .1756 | 67.7 / 70.2 | 5.75 |
| Share 32 | .1902 / .1902 | .1724 / .1780 | 57.9 / 59.6 | 1.4375 |
| Share 128 | .1964 / .1966 | .1757 / .1811 | 38.1 / 41.7 | 0.3594 |
| Eight summaries, Recent | .1677 / .1705 | .1447 / .1566 | 21.7 / 22.3 | 0 |
| Eight summaries, fresh | .1508 / .1515 | .1339 / .1448 | 73.1 / 76.7 | 46 |
| Eight summaries, share 8 | .1536 / .1544 | .1351 / .1460 | 67.7 / 70.2 | 5.75 |
| Eight summaries, share 32 | .1586 / .1588 | .1370 / .1478 | 57.9 / 59.6 | 1.4375 |
| Eight summaries, share 128 | .1635 / .1655 | .1404 / .1517 | 38.1 / 41.7 | 0.3594 |

With one or eight summaries per skipped node, 32 was the largest
tested tile that kept at least half the RMS improvement over
matching recency while adding at most 0.01 RMS and TV. It reduced
selection probes 32-fold. Every query still used 128 exact distant
positions plus local keys and all summary votes. Measure runtime separately from this count of search work.

**Limit.** The aggregate conceals a larger change in layer four.
Sharing for 32 bytes added .01381 / .01592 RMS there with one
summary and .01164 / .01350 with eight. The descriptive validation
passage also gave .19776 versus .18603 with one summary on start
1462, exceeding the .01 difference. The next test must run all four
layers together, measure actual timings and check retrieval separately.

## Reproduction and checks

Replay [F178](../00178-attention-replay/README.md) with NumPy, eight
workers and no model. Use all 128 queries starting at 4096, 5376,
6656 and 8064 on each of 16 heads, two previously seen open passages
and both starts. No closed exam. This gives 32,768 tested rows per
policy. Scores across heads and nearby positions are dependent.

The maximum native difference was below 0.00000343. Anchor outputs
and scalar addresses matched. Earlier results ignored future edits.
Both lagged methods read identical exact positions. Refresh counts
and exact budgets passed. Three unit tests and the topic suite passed.
The original verifier lacked a JSON import at its last comparison.
We corrected that import, repeated admission checks and the complete
run, and verified byte-identical measurement arrays. A separate
self-check recomputed hashes, TV and output RMS. The final 128
positions per head were also replayed exactly.

Use `make test preflight`, review the controls, then `make run verify`.
Point `F178` at the archived `001_replay` directory or a local copy.
[Stateful selector](../dev/attention_sharing.py) · [Replay guide](../../ATTENTION_REPLAY.md).
