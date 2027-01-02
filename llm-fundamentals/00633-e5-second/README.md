# F633 · Can first-search uncertainty earn a second lookup?

[Plan](../tasks/00621-e5-second.md) · [Evidence and masks](/home/user/data/research/llm-fundamentals/exp_00633/001_second/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The primary rule missed the target.** A low top similarity recovered
56.8% of the extra correct searches available, against 50% for a fair
coin and a 60% target. The **gap** between the top two results was a
more promising secondary signal at 61.2%. Scattering the same targets
cut that to 53.8% or 50.1%. Neither dispersed interval excluded zero
improvement over a coin. Keep both as controls.

## One chance to spend

Use [F632's verified scores](../00632-e5-dual/README.md). Every
arrival gets the same first search. After observing its four scores,
[the policy](../dev/e5_memory/second.py) either uses the remaining call
on the current request or saves it. One additional search is allowed
per consecutive pair. The decision for the first request commits the
second. No request sees the other one's scores in advance. The rolling
window updates after every arrival, including forced decisions.
A second search merges the two top fours, preserving the four best
unique addresses with F632's tie rule.

* **Low** spends on the first request when the top cosine is below
  the median of the previous 64 or fewer top scores. **Small** does
  the same for the gap between the top two. **High** and **Large**
  reverse these inequalities. Strict comparisons. A cold start always
  spends immediately.
* **Coin** chooses independently within every pair. **First** always
  spends on the first request. **Expected** is the exact mean for a
  fair coin. **Never** and **Always** use different budgets.
* **Hindsight** picks the better request in every pair for the
  particular measured subset using all the answers. It bounds the
  results possible with that quota. A real decision does not receive
  the second request, task group, answers, addresses or second path.
  Correctness enters only after [all permissions](../dev/e5_memory/second_run.py)
  are written and hashed.

Each policy replays 64 common permutations (seed 633, coin 634), with
one history shared across all task kinds. Reset between permutations,
archive sizes, placements and first directions. A separate simulation
starts with Near instead of Time. These are counterfactual costs from
already measured lookups. There is no claim about online latency.

## Original order at 131,072 passages

Start with Time and optionally add Near. The first search kept 267
of 580 previous exact hits. Running both searches on every request
kept 381. The incremental denominator is **114**. A coin expects 57
of these, for 324 retained. The mean hindsight limit is 373.78.
All counts shown below average over request orders. The range is
the minimum to maximum count across all 64 permutations.

| Rule | Extra calls on old / 638 | Old hits kept / 580 | Range | Extra hits recovered | Difference vs expected in points [95% interval] | All old / 638 |
|---|---:|---:|---:|---:|---:|---:|
| Never | 0.00 | 267.00 | 267–267 | 0.0% | -9.83 [-12.73, -7.09] | 274.00 |
| Expected | 319.00 | 324.00 | — | 50.0% | +0.00 [+0.00, +0.00] | 335.00 |
| Coin | 318.69 | 324.50 | 312–336 | 50.4% | +0.09 [-0.13, +0.32] | 335.69 |
| First | 319.34 | 324.23 | 313–334 | 50.2% | +0.04 [-0.18, +0.26] | 334.98 |
| Low | 303.84 | 331.73 | 321–342 | 56.8% | +1.33 [+0.36, +2.42] | 342.25 |
| Small | 304.02 | 336.78 | 323–348 | 61.2% | +2.20 [+0.95, +3.59] | 347.52 |
| High | 333.98 | 316.17 | 306–326 | 43.1% | -1.35 [-2.44, -0.38] | 327.62 |
| Large | 333.81 | 311.12 | 300–326 | 38.7% | -2.22 [-3.60, -0.97] | 322.36 |
| Always | 638.00 | 381.00 | 381–381 | 100.0% | +9.83 [+7.09, +12.73] | 396.00 |

Low's gain over the expected coin was 7.73 hits. Its difference
against the actual seeded coin was +1.25 percentage points
[+0.25, +2.36]. Against always spending first it was +1.29
[+0.36, +2.32]. The lower bound versus expectation cleared zero.
The separate 60% rule failed. Small added 12.78 hits versus the
expected coin. It was a prespecified secondary comparison. Across
all policies, a perfect allocator still misses sources that neither
path reaches.

## What survives a different placement?

Each cell counts the same 580 old exact successes. Last moves the
entire initial block to the end. Shuffle disperses all passages, and
Half rotates Shuffle by half the archive length. Compare each policy
with its own direction's expectation.

| Placement | First | Solo | Expected | Low | Small | Always | Hindsight | Low difference in points [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| original | Time | 267.00 | 324.00 | 331.73 | 336.78 | 381.00 | 373.78 | +1.33 [+0.36, +2.42] |
| original | Near | 199.00 | 290.00 | 310.48 | 301.86 | 381.00 | 363.11 | +3.53 [+2.27, +4.89] |
| last | Time | 466.00 | 493.50 | 505.48 | 503.22 | 521.00 | 519.52 | +2.07 [+1.17, +3.08] |
| last | Near | 371.00 | 446.00 | 472.62 | 468.62 | 521.00 | 508.83 | +4.59 [+3.53, +5.73] |
| shuffle | Time | 39.00 | 83.00 | 81.91 | 86.34 | 127.00 | 122.78 | -0.19 [-1.26, +0.79] |
| shuffle | Near | 103.00 | 115.00 | 115.95 | 114.94 | 127.00 | 126.52 | +0.16 [-0.39, +0.62] |
| half | Time | 24.00 | 73.00 | 69.64 | 73.14 | 122.00 | 117.17 | -0.58 [-1.50, +0.24] |
| half | Near | 107.00 | 114.50 | 114.61 | 114.69 | 122.00 | 121.80 | +0.02 [-0.41, +0.37] |

With Time first, Low fell below expectation on both scattered
placements. Small's improvements in the same cases were +0.58
percentage points [−0.13, +1.30] and +0.02 [−0.58, +0.67].
The placement effect is much larger than either policy improvement.
The Near-first schedule happened to keep more in dispersed streams
even with random second calls. Choosing the right index for the stream
merits more attention than a small improvement to this spending rule.

## As the memory grows

These are the original prefix queries, starting with Time. All
requests compete within the same queue. Before the last size
there are 766 requests. The last size adds 168 more. Both the
distractors and the composition of the query stream can affect
the endpoint.

| Windows | Exact | Never | Expected | Low | Small | Always | Extra recovered by Low |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 632 | 604.00 | 617.00 | 622.92 | 622.86 | 630.00 | 72.8% |
| 2,048 | 631 | 547.00 | 587.00 | 606.83 | 606.34 | 627.00 | 74.8% |
| 4,096 | 628 | 473.00 | 542.00 | 575.69 | 571.95 | 611.00 | 74.4% |
| 8,192 | 624 | 401.00 | 488.00 | 528.05 | 522.39 | 575.00 | 73.0% |
| 16,384 | 616 | 354.00 | 439.00 | 473.42 | 469.03 | 524.00 | 70.2% |
| 32,768 | 606 | 305.00 | 388.50 | 417.47 | 415.77 | 472.00 | 67.3% |
| 65,536 | 596 | 296.00 | 360.50 | 382.12 | 380.84 | 425.00 | 66.8% |
| 131,072 | 580 | 267.00 | 324.00 | 331.73 | 336.78 | 381.00 | 56.8% |

## Other effects of a second search

The later panel shows total single-source successes, independent of
the exact scan. The multi-source columns count all / any supports.
The last three columns classify complete outcomes of all **paid**
second searches against Time alone, across all groups.

| Rule | Later / 168 | Two / 64 | Three / 32 | Four / 32 | Improved | Worse | Same among second searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Never | 7.00 | 9.00 / 37.00 | 2.00 / 20.00 | 0.00 / 14.00 | 0.00 | 0.00 | 0.00 |
| Expected | 22.00 | 10.00 / 43.00 | 2.50 / 19.50 | 0.00 / 17.00 | 79.50 | 2.00 | 385.50 |
| Low | 24.75 | 10.27 / 45.34 | 2.16 / 19.30 | 0.00 / 17.94 | 89.17 | 1.75 | 376.08 |
| Small | 24.06 | 10.08 / 44.77 | 2.69 / 19.23 | 0.00 / 17.39 | 93.97 | 1.62 | 371.41 |
| Always | 37.00 | 11.00 / 49.00 | 3.00 / 19.00 | 0.00 / 20.00 | 159.00 | 4.00 | 771.00 |

A result can get worse when the second route supplies higher-scoring
distractors that evict a correct response from the original four.
A flat top-four success cannot lose a single target already present
in a subset. On multi-source questions even a complete scan here
misses most evidence sets.

## Cost, verification and limits

Each selective policy uses exactly 934 first and 467 second calls
of 1,010 comparisons at the endpoint. That costs **1,415,010** per
pass, 25% below using both every time and 50% above one. The mixed
schedule can shift calls between task groups. Every policy except
Never requires maintaining both trees. The archived implementations
use 1,625 MB of occupied rows and over four million construction
similarity evaluations. Changing only the reading policy saves neither.

Pair whole articles in 20,000 draws, seed 624, on the mean outcome per
question across permutations. Preserve the exact eligibility denominator
within each draw. Intervals describe the 43-article sample conditional
on all schedules. Requests in adjacent pairs and the rolling histories
can influence each other. Repetitions share passages. The intervals
cannot represent independent reruns of the archive or policy learning.

[Qualification](../dev/e5_memory/second_gate.py) checked 18 requirements.
It pinned a timing-independent digest, rescored 18,196 narrow paths,
recreated all 9,098 unions, exercised the planted payoff in both
directions, checked isolated history prefixes and changed hidden inputs.
We repeated the complete run with added score-order reversal and exact
tie tests. Qualification, all 132 permission arrays and the scored
summary were byte-identical. [Independent recount](../dev/e5_memory/second_audit.py)
verified choices, charges, groups, comparison intervals and the
decision against [the scorer](../dev/e5_memory/second_score.py).

Verified 1 January 2027 · Tag `exp/00633`. Policy `2cbeb4e4`,
simulation `f0ec6092`, scoring `963a3ae2`, controls `8165f92c` and audit
`afaea080`. CPU only, no fitting, no answer model or closed exam.

```sh
make -C llm-fundamentals/00633-e5-second all OUT="$(mktemp -d)"
```
