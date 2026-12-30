# F450 · Near and distant relevance preserved both kinds of recall when blended

**Hard selection missed. Relative blending passed retention. Its extra value was inconclusive.**
[Plan](../tasks/00438-recsa-near.md) · [Setup](../tasks/00438-recsa-near.json)
· [Rule](../dev/recsa_relevance.py) · [Experiment](../dev/recsa_near.py)
· [Tests](../dev/test_recsa_near.py) · [Audit](../dev/audit450.py)
· Source `e7a1f27f` · `exp/00450`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00450/001_near/verified.json)

**Relative preserved at least 90% of the stronger single view in
all four conditions.** It gained five combined wins at 4K against
averaging. The 95% interval of −2 to +12 leaves that gain uncertain.

## Keep retrieval, change the decision

Use the same masked [F441](../00441-recsa-locate/README.md) locator
for eligible mentions 56–511 positions back and those at least
512 back. Take the maximum cosine in each set. Local uses the recent
reader if its best local match equals or beats the distant one.
Otherwise it uses [F445](../00445-recsa-reread/README.md)'s copy of
a 49-token remote passage. Relative blends the two vocabulary
distributions using the two maximum scores and the original
contrastive temperature of .07. The inputs to the locator are the
same under both edits. No answer or placement label enters the rule.

| Placement | Recent | Copy | Equal | Shift | Local | Relative | Local chose Copy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before, 4K | 85 | 62 | 82 | 80 | 79 | 80 | 31 |
| Between, 4K | 0 | 60 | 48 | 46 | 54 | 55 | 102 |
| Before, 16K | 85 | 63 | 78 | 76 | 74 | 77 | 51 |
| Between, 16K | 0 | 38 | 28 | 33 | 37 | 36 | 112 |

First six scores count both edits correct out of 128 stories.
Shift rotates the hard decisions by half a panel. Relative gained
nine combined wins [−1, 20] against Shift and five [−2, 12] against
Equal at 4K. At 16K the gains were four [−5, 13] and seven [0, 15].
Resample a story with both placements together, 5,000 draws, seed 4412.
Local missed the intact 16K floor of 77 wins.

## Interpretation and limits

The correct intact mention was eligible locally all 128 times. No near
sets were empty. Relative almost missed the 16K intact guard as the
larger distant pool drew the hard gate away more often. Both views
cost a separate short read. Complete candidate scans plus the new
2,008 to 2,251 near comparisons per panel preclude a general speed claim.
Shift is a displaced hard gate. The blended method still needs a
matched displaced blend and new interruption cases.

Use the [Makefile](Makefile), F448 inputs, F146 CACHE and GPU 0 with
a fresh OUT. Run `make test preflight`, inspect and admit, then
`make run verify`. Reproduced all earlier rankings and verified recent
positions, masks, disjointness, ties and synthetic outcomes. Full
fresh-process replay matched. Independent CPU checks confirmed
eligibility, routes, probability mixtures, comparisons and thresholds.
Both development suites passed. No training, reused development set.
