# F462 · A small risk budget helped the correct name without changing the first guess

**Primary negative.** [Plan](../tasks/00450-recsa-limit.md)
· [Checks](../tasks/00450-recsa-limit.json) · [Probabilities](../dev/recsa_budget.py)
· [Experiment](../dev/recsa_limit.py) · [Tests](../dev/test_recsa_limit.py)
· [CPU audit](../dev/audit462.py) · Source `9aa38ff3` · `exp/00462`

A .04-bit cap raised the geometric mean probability of the correct
name across 4K interruptions from **.050% to .211%**. It added
144 correct top-ten predictions. Yet either way, just **40
first choices were correct in 768 edits**. Even the strict paired count
of 92 fell short of the required 162. These metrics answer
different questions.

## A real per-word bound

Keep [F459](../00459-recsa-ordinary/README.md)'s frozen locator,
1,024-token reader and 404 name-like vocabulary entries. Let
r denote the recent forecast. Rescale the retrieved forecast on
the subset to have the same total mass as r there. Preserve r
everywhere else. Mix this alternative with r at the earlier
Relative weight, capped at 1 − 2⁻ᵇ. For b = .04 this allows
at most 2.735% weight on the alternative. For every possible
next ID the new probability is at least 2⁻ᵇ times the original.
Thus the new loss can increase by at most b bits. This guarantee
requires the same observed history. Diverging generated prefixes
do not share that bound.

## How much advice to accept

All curves use the same 384 histories with both names at each
placement, and 15,360 ordinary report targets including 588
name-like IDs. The ordinary columns are changes in bits against
Recent. The four paired columns require both edits correct out
of 384. The last three columns apply to 768 interrupted 4K
questions scored against the full vocabulary. Gain is the
reduction in true-name loss in bits. Only .04 was the primary cap.

| Cap, bits | Ordinary | Names | Lead 4K | Gap 4K | Lead 16K | Gap 16K | Gain | Top 1 | Top 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | 0 | 0 | 283 | 0 | 284 | 0 | 0 | 40 | 216 |
| .01 | .00008 | .00217 | 283 | 69 | 284 | 52 | 1.413 | 40 | 299 |
| **.04** | **.00033** | **.00849** | **284** | **92** | **285** | **70** | **2.067** | **40** | **360** |
| .10 | .00078 | .02027 | 284 | 105 | 284 | 81 | 2.566 | 40 | 404 |
| .25 | .00190 | .04955 | 285 | 122 | 284 | 89 | 3.082 | 41 | 427 |
| .50 | .00364 | .09496 | 285 | 132 | 283 | 97 | 3.448 | 48 | 442 |
| 1 | .00666 | .17403 | 279 | 154 | 272 | 104 | 3.755 | 104 | 457 |
| 2 | .01128 | .29465 | 272 | 165 | 265 | 116 | 3.937 | 166 | 460 |
| Typed | .02364 | .61756 | 273 | 169 | 263 | 117 | 3.941 | 166 | 464 |
| Relative | .18380 | .69670 | 270 | 170 | 264 | 118 | 4.362 | 207 | 466 |
| Copy | .43330 | 2.12071 | 198 | 179 | 192 | 122 | 4.451 | 229 | 472 |

## Decision and checks

For .04 the interrupted 4K gain was 2.067 [1.774, 2.367] bits
and intact gain .0446 [.0112, .0859]. Ordinary cost .000325
[.000233, .000411] and name-like cost .00849 [.00620, .01054]
passed both upper limits. The largest ordinary cost was .0399999
on a single target. But interrupted paired recall failed at **both**
lengths. The top-one gain was zero [0, 0]. The 1 and 2 bit caps
passed the separate top-one threshold and missed cost. No fixed
cap tested solved the complete tradeoff. The intervals resample
384 stories (both edits together) or 120 ordinary windows
5,000 times with seeds 4621 and 4591. No threshold was refitted.

The true names were artificially substituted into existing stories.
Both retrieved and local views are forecasts of one reader, and
only a single next ID is evaluated. This says little about whole
generated stories. The locator did a full scan of eligible remote
names. These are open development data.

Run [Makefile](Makefile) with F459 dependencies on GPU 0, the F146
cache and a fresh OUT. Use `make test preflight`, inspect, then
`make run verify`. Full vocabulary logits reproduced all paired
anchors. Replaying the ordinary BF16 logits recovered the earlier
losses. Fresh replay, the per-word checks on every candidate ID,
independent CPU ranks, intervals and verdicts and both development
suites passed. Data are under
`~/data/research/llm-fundamentals/exp_00462/001_limit/`.
