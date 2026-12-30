# F407 · Keep a recent prediction beside the older passage

**Passed on the known edited panel.** [Plan](../tasks/00395-subword-fallback.md)
· [Checks](../tasks/00395-subword-fallback.json)
· [Replay](../dev/subword_fallback.py) · [Policies](../dev/fallback_probe.py)
· [Tests](../dev/test_subword_fallback.py) · [Audit](../dev/audit407.py)
· Source `4d6b5e1c`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00407/001_fallback/verified.json)

**Keeping 160 recent subwords available to the fallback raised
F400 Tree Soft from 53 to 163 wins out of 384 without changing
any retrieved passage.** It kept 114 of Recent's 116 wins and
45 of the 46 older wins that motivated this test. This is 47
more wins than Recent alone, a gain of 12.24 percentage points
[9.11, 15.63]. The literal index got 157 wins. The difference
between indexes remains uncertain.

## Change only the short prediction

Each [F325](../00325-subword-suffix/README.md) story comes in two
versions differing by one earlier name. A win requires strictly
preferring each version's own next name to the alternative,
in both versions. There are 128 pairs per distance band. Neither
short view contains the edited word for the 256 older pairs.

Use two predictions for each search method, learned Tree and
literal Rare. The long view uses the retrieved record
and its immediate predecessors in time. The short view uses only
recent text. **Soft** gives the long prediction 75% probability
weight if accepted and 6.25% otherwise, with the remainder on the
short prediction. This is one next token, so there is no update
to the weights before scoring. **Hard** chooses the long view
on acceptance or the short view on refusal. **Force** always
chooses the long view.

| Long setup | Search query | Long Walk context | Soft with short 96 | Soft with short 160 |
|---|---|---|---:|---:|
| [F400](../00400-subword-backtrack/README.md) Tree | Last 96 | Two predecessors, winner, last 96 | 53 | **163** |
| F400 Rare | Last 96 | Two predecessors, winner, last 96 | 42 | 157 |
| [F404](../00404-subword-protected/README.md) Tree | First 96 of last 160 | One predecessor, winner, last 160 | 60 | 144 |
| F404 Rare | First 96 of last 160 | One predecessor, winner, last 160 | 66 | 145 |

Each row holds the long predictions, selected addresses and
acceptance decisions fixed. Going across the first row adds 108
near wins and three older wins while losing one older win,
+28.65 points [26.30, 30.73]. In the F404 Tree row, shortening
the fallback loses 81 near wins even though its long prediction
always includes those recent subwords. The short view matters
because it receives most of the probability on declined reads.

## Retention and recovery

| Long setup | Short | Soft near / middle / far | Kept / 116 | Recovered / 46 | Force | Hard | Soft live |
|---|---:|---|---:|---:|---:|---:|---:|
| F400 Tree | 96 | 7 / 24 / 22 | 6 | 46 | 73 | 57 | 57 |
| F400 Tree | 160 | 115 / 25 / 23 | 114 | 45 | 73 | 162 | 170 |
| F400 Rare | 96 | 5 / 24 / 13 | 5 | 17 | 67 | 47 | 44 |
| F400 Rare | 160 | 114 / 26 / 17 | 113 | 21 | 67 | 155 | 157 |
| F404 Tree | 96 | 35 / 8 / 17 | 35 | 7 | 150 | 34 | 54 |
| F404 Tree | 160 | 116 / 8 / 20 | 116 | 8 | 150 | 145 | 141 |
| F404 Rare | 96 | 40 / 6 / 20 | 40 | 8 | 152 | 40 | 68 |
| F404 Rare | 160 | 116 / 7 / 22 | 116 | 10 | 152 | 145 | 145 |

The primary test was F400 Tree Soft with short 160. Its 115 near
wins include one new pair and two losses relative to Recent.
The 48 older wins include 23 of the original 24 middle wins and
all 22 original far wins. All three gates passed, requiring 111
retained, 23 recovered and a five-point net gain with positive
lower bound. Tree accepted 91 passages. Among its 163 wins, 105
near and four older came from declined reads. Of 79 Rare
acceptances, 36 led to older wins.

**The recovery gate is asymmetric.** It measures preservation
of Tree's original successes. Rare's 43 older wins included 21
of those 46, missing the threshold by two. Its total gain over
Recent was still +10.68 points [7.55, 13.80]. On total wins Tree
minus Rare was +1.56 points [−2.08, 5.21].

Fixed comparisons use the coin spelling's address and acceptance
for both versions of every pair. Live scores use each spelling's
own route with all 384 coins flipped between banks. A live win
can reflect changes to other stories and tree partitions. In
the primary live comparison 113 near wins and 43 original older
wins survived.

## Controls and limits

With F400 Tree Soft and short 160, the winner alone and the
length-matched unrelated predecessors each won 118 pairs, only
four of them older. The true chronological walk added 44 older
wins against each on 256 older pairs, +17.19 points [12.89,
21.88]. Rare gained 40 older wins against each control. At the
same short length, F400 Tree led F404 Tree by 4.95 points [1.04,
8.85]. That difference combines bank, query, routing and text
changes. Only the within-row fallback comparisons isolate a
single change. Intervals use 5,000 paired story resamples within
bands, holding the banks and decisions fixed.

Candidate pricing costs 920 logical reader positions per query.
Soft Walk with short 160 uses 1,368 total, up from 1,304 with
short 96. Force uses 1,208. F400 Tree Hard with short 160 used
1,110.3 on average, retaining 111 recent and 43 earlier wins
at 162 total. Recent alone uses 160. These counts exclude index
work. The extra 64 recent subwords in F400's short view are
also represented in its bank. Search still uses only the last
96. An exact lookup of the overlapping record would be a
different, especially strong control where available.

This was an offline replay on previously studied edited stories,
with exact recent text supplied for each query. It establishes
neither ordinary language-model gains nor performance on fresh
stories. A useful independent test would use unseen stories
and compare Hard with Soft under the same recent-text access.

## Reproduce

Use the verified F400 and F404 inputs with their open upstream
archives. Set `OUT` to a fresh directory and run `make test
preflight`, then `make run verify` after admission. Both original
audits passed. Setup reproduced all 72 original policy and
routing combinations for the shared controls, including the
corrected count of six shared wins between F400 and Recent. Exact CPU
replay and the independent probability-space audit verified
all 144 score arrays, costs, intervals and decisions.
