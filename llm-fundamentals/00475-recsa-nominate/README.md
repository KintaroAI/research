# F475 · Asking for one word lost useful information

**All four joint tests failed. All four personalization controls passed.**
[Plan](../tasks/00463-recsa-nominate.md) · [Checks](../tasks/00463-recsa-nominate.json)
· [Votes](../dev/recsa_vote.py) · [Study](../dev/recsa_nominate.py)
· [Tests](../dev/test_recsa_nominate.py) · [Independent audit](../dev/audit475.py)
· Source `c211b425` · `exp/00475`

With the same gate inputs, voting for the word at the center of
the retrieved passage gave 109 correct first guesses after
interruption. Using the retrieved distribution gave 133 and
cost less on ordinary words. Neither met the ordinary cost
allowance or solved enough interrupted pairs.

## Four controlled corrections

Take the same frozen forecasts and 12,288 training histories as
[F465](../00465-recsa-permit/README.md). Train a network to blend
Recent with a suggestion at weights from 0 to .9. The suggestion can
move the probability assigned to 404 eligible IDs. Their total and
all other probabilities stay constant. This guarantees extra loss
at most log₂(10) bits on any word for the same history.

Whole distributes that mass using Copy. Single puts it all on
the canonical form of the central word. Broad and Vote do the
same respectively with seven extra features for probability,
agreement and occurrence of the nomination in recent text.
Each gate starts with identical outputs. No ground truth enters
the decision.

| Gate | Lead 4K | Gap 4K | Lead 16K | Gap 16K | Top one | Top ten | Ordinary cost | Eligible cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole | 275 | 139 | 274 | 111 | 111 | 427 | .00627 | .16389 |
| Single | 281 | 99 | 284 | 81 | 62 | 363 | .00388 | .10129 |
| Broad | 276 | 136 | 270 | 106 | 133 | 417 | .00655 | .17116 |
| **Vote** | 280 | 113 | 275 | 84 | 109 | 368 | .00715 | .18690 |

Each of 384 stories must answer both edits correctly to count.
Top one and ten use the full vocabulary for the 768 Gap 4K
edits. Recent alone had 40 and 216. Vote's first-choice gain was
69 [49, 91] with 2.310 [1.867, 2.753] bits saved. Yet its 113
paired wins fell short of 162. The central nomination itself was
right on 281 of 768 at Gap 4K, 217 at Gap 16K, 63 at Lead 4K,
66 at Lead 16K and 97 of 588 ordinary eligible targets.
A passage can support a different word from the one nominated.

Ordinary costs are excess bits on 15,360 positions under
teacher forcing. Vote cost .00715 [.00503, .00952] overall
and .18690 [.13623, .23976] on eligible targets. Twenty-five
ordinary answers lost over two bits. Using the actual gate
instead of rotating the permissions by half the panel saved
.49852 [.37991, .61900] on eligible ordinary targets. This
shows dependence on local evidence. The .002 and .05 cost
limits compare to Recent and still failed. Even Single, with
the lowest cost, missed both. Intervals use the F465 whole
window and story resampling. Repeated development panels
and an exhaustive locator limit transfer to deployment.

## Verification

Run `make test preflight run verify OUT=/fresh/path` with the
archives in the [Makefile](Makefile). Fresh CPU replay matched
all arrays. An independent audit reconstructed the nominations,
probabilities, ranks, bounds and decisions. See
`~/data/research/llm-fundamentals/exp_00475/001_nominate/`.
