# F541 · A probability floor kept 64% of the saving and three of 25 extra first choices

**Protection, retention and allocation passed.**
[Plan](../tasks/00529-recsa-floor.md) · [Checks](../tasks/00529-recsa-floor.json)
· [Protected forecasts](../dev/recsa_protect.py) · [Run](../dev/recsa_floor.py)
· [Tests](../dev/test_recsa_floor.py) · [CPU audit](../dev/audit541.py)
· [Precision check](../dev/audit541_precision.py) · Source `dccc428e`
· Recount `0eb2a586` · Tag `exp/00541`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00541/001_floor/verified.json)

**Giving up at most .05 bits on any ID still saved .519 bits
per target [.386, .659] across 384 interrupted stories.**
The largest safe query-specific blend saved .244. Unprotected
retrieval saved .810 but sometimes lost over four bits.
The protection comes at a price for choosing one word. Correct
first choices rose from 40 to 43, well short of 65 without protection.

## Where the probability goes

[F534](../00534-recsa-words/README.md) gave us two distributions
over 10,000 possible next IDs. A is the Age4 reader's ordinary
forecast. R is the same reader after opening the best earlier
match from the adapted Hard locator. Neither forecast changes in
this comparison. Set a budget of b bits and write t = 2^(−b).
At .05 bits, t is about .966.

* **Fixed** mixes t of A with 1−t of R. This spends 3.41% on
  retrieval. A larger fixed coefficient could violate the bound
  if R assigned nearly zero probability to an ID supported by A.
* **Tight** moves from A toward R as far as this particular pair
  allows. The maximum coefficient is the smaller of one and
  (1−t) divided by the largest fractional fall 1−Rᵢ/Aᵢ.
  Use one if they agree. On transfer it averaged 18.17%.
* **Floor** gives each ID the larger of t Aᵢ and c Rᵢ. Choose c
  so the result sums to one. If R already satisfies the constraint,
  this leaves R intact. On transfer the constraint bound 2,003,836
  of 3,840,000 probabilities. The others retained their relative
  ratios from R.

A scalar must protect even the rarest ID by limiting movement
everywhere. Floor can protect that ID directly and still make
a large change elsewhere. None of these methods uses the target,
another question's scores or a fitted threshold.

## Why the guarantee holds

Each construction gives a normalized Q with Qᵢ ≥ t Aᵢ. For
**every** realized ID i at this history,

    additional cost = log₂(Aᵢ / Qᵢ) ≤ −log₂(t) = b.

For Floor, the sum of max(t Aᵢ, c Rᵢ) is continuous, starts
at t when c is zero, reaches at least one when c is one, and
increases strictly once it exceeds t. Positive forecasts and
b > 0 give a unique scale. Sorting by decreasing Rᵢ/Aᵢ places
all coordinates above their floors in a prefix. For any prefix S,
c R(S) + t (1−A(S)) ≤ 1. Equality holds for the free prefix, so
the smallest of these upper bounds gives c.

This also minimizes KL(Q ‖ R) among feasible forecasts. In the
gradient of this strictly convex objective, log(Qᵢ/Rᵢ) + 1 is
constant on free coordinates and at least that constant on the
floor. A feasible displacement sums to zero and cannot reduce
the floor coordinates. Its inner product with the gradient is
therefore nonnegative. This proves optimality for that divergence.
It does not establish the smallest expected loss on real words.

## What survived

We replayed every reporting row from F534. On transfer the
required minimum was half of .810 bits, positive lower confidence
bound, and no negative mean within any class. Floor saved .765
on nouns, .145 on verbs and .646 on adjectives. Its paired lead
was .297 [.232, .365] versus Fixed and .274 [.213, .339] versus
Tight, clearing both .10-bit floors.

| Transfer forecast | Bits saved per target | Correct first /384 | Worse than Age4 | Lost over .05 bits | Worst loss in bits |
|---|---:|---:|---:|---:|---:|
| Unprotected R | .810 [.584, 1.053] | 65 | 127 | 76 | 4.306 |
| Fixed | .222 [.137, .313] | 41 | 127 | 0 | .047 |
| Tight | .244 [.158, .337] | 41 | 127 | 0 | .050 |
| Floor | .519 [.386, .659] | 43 | 155 | 0 | .050 |

The ceiling limits severity. It does not limit how often a
small loss occurs. On 384 questions with the source removed,
Floor lowered the correct word's probability **216** times,
up from 182 without protection. It also replaced one correct
first choice with a mistake while correcting another.

| Other panel | Unprotected saving | Floor saving | Lost over .05 bits, original → Floor | Worst loss, original → Floor | Correct first, Age4 → Floor |
|---|---:|---:|---:|---:|---:|
| Familiar, 192 | .912 | .588 [.413, .780] | 31 → 0 | 2.143 → .050 | 25 → 25 |
| Source removed, 384 | .058 | .052 [.026, .084] | 99 → 0 | .950 → .050 | 40 → 40 |
| Single mention, 96 | .010 | .012 [.003, .020] | 12 → 0 | .238 → .050 | 18 → 19 |

Intervals resample 16 target words within each of three classes
5,000 times with seed 5411. Each word's stories stay together.
The tests are separate. Other budgets below are descriptive.

## How much caution to use

| Bound in bits | Fixed saving | Tight saving | Floor saving | Floor first /384 | Worst Floor loss on transfer |
|---:|---:|---:|---:|---:|---:|
| .01 | .100 | .107 | .330 | 40 | .01 |
| .02 | .144 | .155 | .408 | 41 | .02 |
| **.05** | **.222** | **.244** | **.519** | **43** | **.05** |
| .10 | .298 | .335 | .601 | 43 | .10 |
| .25 | .425 | .489 | .698 | 51 | .25 |
| .50 | .537 | .615 | .754 | 59 | .50 |
| 1 | .651 | .722 | .789 | 65 | 1 |

The same .05-bit guarantee applies to a missing source as to
a correct one. It requires both reader distributions for the
same history and protects one decision. Repeated use can still
accumulate losses. Changing the chosen word may change the whole
future. The original stories also supply the time to consider a
repeat. A deployment test should score every position of a
continuous passage and include intact stories.

## Verification

Run the [Makefile](Makefile) on CPU with the F534 archive, using
a fresh OUT. Use `make test preflight`, inspect and admit, then
`make run verify`. Original costs and first choices matched,
as did the fresh score and array replay. The [first independent
audit](/home/user/data/research/llm-fundamentals/exp_00541/original-verify.log)
normalized 10,000 logits through successive log additions.
One target cost differed by 4.37 × 10⁻¹¹ bits. The
[recount](/home/user/data/research/llm-fundamentals/exp_00541/recount.log)
used extended precision for this independent normalization alone.
The iterative projection check, original comparisons and tolerance
of 2 × 10⁻¹¹ stayed unchanged. All 221,760,000 individual
constraints passed, with maximum normalization error below
7 × 10⁻¹⁴ in the original calculations. Both development suites
passed. No training, new model calls or closed exam.
