# F527 · Which part of learned trust earns its keep?

**Per-question weighting passed at both budgets. The linear replacement passed
with three forecasts and was inconclusive with two.**
[Plan](../tasks/00515-recsa-assignment.md) · [Checks](../tasks/00515-recsa-assignment.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00527/001_assignment/verified.json)
· [Rules](../dev/recsa_assignment_rules.py) · [Scoring](../dev/recsa_assignment_stats.py)
· [Runner](../dev/recsa_assignment.py) · [Tests](../dev/test_recsa_assignment.py)
· [CPU audit](../dev/audit527.py) · Source `56d9e815` · `exp/00527`

Two questions can have the same best source but deserve different
amounts of trust. With the preferred passage held fixed, [F524](../00524-recsa-utility/README.md)'s
learned rule saved **.00257 extra bits per future subword** over the
best constant weights fitted on training stories. Exchanging just the
amount given to older text between questions cost **.00300 bits**.
These gains come from adapting the weights to the question.

**A 43-parameter linear score retained 96.86% of the 1,601-parameter
attention scorer's average savings** when both older passages and
the recent text contributed. With only one older passage the estimate
was 96.23%, but the interval includes retention below 95%. The larger
scorer still had the best average log score at both budgets.

## Same recent text, same retrieved passages

Use [F376](../00376-subword-width/README.md) to fit and
[F386](../00386-subword-confirm/README.md) to test, each with 3,840
different stories. Save 64 subwords from a story, skip 96, show the
next 96, then score 32 continuations one subword at a time. Each
question has one 24,576-record bank with the source and one without.
The two banks differ by a group of stories. Take the two candidates
from the frozen search and use F524's saved language model forecasts.
Every policy sees both candidates' costs on the visible words.

* **Three** mixes forecasts from Recent, the preferred passage and
  the runner-up. **Two** gives all older weight to the preferred
  passage. Every policy starts with at least .25 on Recent. For each
  subword, predict, observe the true subword, then multiply each
  weight by that view's likelihood and normalize. Start fresh on
  the next trial. Only the initial weights differ between policies
  at a given budget.
* **Utility** uses F524's attention score trained on future likelihood.
  **Fixed** keeps Utility's ranking and fits a constant allocation
  to maximize the likelihood of complete training continuations.
  **Price** uses the lower visible cost to pick a favorite, then
  fits its own constants. The optimizer enforces the Recent floor
  and gives the preferred passage at least the runner-up's weight.
* **Reassign** swaps sorted Utility weights between randomly paired
  questions. Preserve each recipient's ranking. **Mass** swaps only
  the sum on both passages, keeping each recipient's relative split.
  They coincide under Two. These controls preserve the distribution
  of weights or total trust within each bank, shard and availability
  condition. They use the same pairs of stories across both source
  conditions, seed 5271. They are diagnostic controls only.
* **Linear** flattens F524's six blocks of seven features per candidate
  and maps them to one score using shared weights and a bias. Mix
  the scores with zero for Recent by softmax, allocate .75 this way
  and give the remaining .25 to Recent. Reuse the Utility objective,
  fit-only standardization, seed 5241, AdamW schedule and 600 batches
  of 128. Both learned rules train with all three views and collapse
  to Two at inference.

| Fitted weights | Recent | Preferred | Runner-up |
|---|---:|---:|---:|
| Three, Fixed | .666795 | .272427 | .060778 |
| Three, Price | .669290 | .264748 | .065962 |
| Two, Fixed | .707795 | .292205 | 0 |
| Two, Price | .714445 | .285555 | 0 |

## Primary results

Positive savings mean lower log loss than Recent, which cost 2.41551
bits per future subword. Balanced savings weight the two conditions
equally. Pairs of numbers show present / missing. Harm counts trials
where a whole continuation cost more than Recent. First measures
savings on the first subword alone, before observing any new outcomes.

| Budget | Weights | Balanced | Savings | First | Harm |
|---|---|---:|---:|---:|---:|
| Three | Price | .011589 | .019577 / .003601 | .019717 / .006479 | 2,072 / 2,518 |
| Three | Fixed | .011910 | .020208 / .003612 | .021846 / .007798 | 2,053 / 2,525 |
| Three | Reassign | .010522 | .017871 / .003172 | .016786 / .006377 | 2,065 / 2,506 |
| Three | Mass | .011479 | .019387 / .003571 | .018818 / .007606 | 2,034 / 2,499 |
| Three | Linear | .014027 | .023707 / .004348 | .026511 / .008570 | 2,038 / 2,504 |
| Three | Utility | .014482 | .024317 / .004647 | .027078 / .009538 | 2,034 / 2,499 |
| Two | Price | .010516 | .018616 / .002415 | .019133 / .003828 | 2,146 / 2,616 |
| Two | Fixed | .011178 | .019880 / .002477 | .022471 / .006218 | 2,100 / 2,611 |
| Two | Reassign | .010166 | .018473 / .001859 | .018838 / .004661 | 2,100 / 2,611 |
| Two | Linear | .012970 | .023182 / .002758 | .026792 / .006806 | 2,114 / 2,621 |
| Two | Utility | .013477 | .023797 / .003158 | .027714 / .007640 | 2,100 / 2,611 |

The true source made the shortlist 1,283 times. Linear preferred it
1,243 times, Utility and its three ranking controls 1,232 times and
Price 1,183 times. Initial trust in old text averaged 38.38% / 27.00%
for Utility and 36.71% / 27.45% for Linear. Even the best average
rule made a majority of the continuations more expensive. Recovery
on the remaining questions outweighed those costs.

### Decision margins

Use 5,000 percentile bootstrap draws of donor pairs within each
source bank and shard, retaining both availability conditions and
all methods together, seed 5272. Values are point estimates and 95%
intervals in bits per subword. Both budgets use the same questions.

| Comparison | Three | Two |
|---|---:|---:|
| Utility over Fixed, balanced | .002572 [.002239, .002899] | .002299 [.002009, .002590] |
| Utility over Reassign, balanced | .003961 [.003496, .004437] | .003311 [.002923, .003719] |
| Utility over Mass, balanced | .003003 [.002612, .003400] | .003311 [.002923, .003719] |
| Utility over Linear, balanced | .000455 [.000301, .000606] | .000508 [.000236, .000777] |
| Linear minus 95% of Utility savings, balanced | .000269 [.000113, .000429] | .000166 [−.000101, .000437] |
| Linear minus 95% of Utility savings, present | .000605 [.000394, .000818] | .000575 [.000224, .000935] |
| Utility extra cost vs Recent, missing | −.004647 [−.005676, −.003657] | −.003158 [−.004169, −.002207] |
| Linear extra cost vs Recent, missing | −.004348 [−.005372, −.003374] | −.002758 [−.003773, −.001797] |

Both Utility comparisons against Fixed and Reassign had positive lower
bounds. Both scorers cleared the missing cost limit of .005 including
the upper bound. Linear needed positive lower bounds on **both** 95%
retention margins. Only the balanced margin at Two was uncertain.

### Transfer and work

[F478](../00478-subword-lexbank/README.md) uses RareKeys and 49,152
records per bank. It prices the last 64 subwords of each record and
predicts from all 128. These 3,072 stories give a descriptive check.
The ranking and length both change. Balanced savings are relative to
Recent's 2.41133 bits.

| Budget | Utility | Linear | Fixed | Reassign | Mass | Price |
|---|---:|---:|---:|---:|---:|---:|
| Three | .021398 | .021038 | .018547 | .016768 | .018026 | .018170 |
| Two | .019914 | .019816 | .017333 | .016166 | .016166 | .016287 |

Linear retained 98.32% and 99.51% of Utility's transfer savings.
It preferred the right record 1,033 times, against 1,024 for Utility
and 988 for Price, from 1,052 opportunities.

Every policy at Three uses 1,429 logical language model positions
on F386 and 1,557 on F478. Two uses 1,238 and 1,302, respectively,
the same as F391 Soft. Counts include 920 positions to price visible
text. They exclude search, index construction and the small score.
The forecasts were already available. Shrinking the scorer alone
does little to address the cost of reading passages.

## Checks and limits

Use the [Makefile](Makefile) with F524 and its input archives under
`DATA` and a fresh `OUT`. Run `make test preflight`, check the setup
against the admission criteria, then `make run verify`. Reproduction
is CPU-only. All pinned hashes and 154,112 document identities checked.
The old Utility and One weights and predictions matched exactly.
Supplied-source savings of .079205 and .109490 exceeded the .02 floor.
The training solver passed interior and boundary cases, with all
directional derivatives at the fitted constants below 1e−8 toward
every feasible vertex. Candidate reversal, causal scoring, donor
pairing, training order, gradient and decision checks passed.

Initial weights on both panels were saved before scoring the test
continuations. A fresh training process reproduced the results.
The independent CPU calculation shares F524's archive loader and
audit routines. It checked terminal scores, solver certificates,
donors, individual predictions, bootstrap bounds and decisions.

The experiment uses one seed, one reassignment, previously studied
open questions and teacher-forced continuations. The sources were
selected for each question in advance. We have yet to establish
latency, behavior with an evolving bank or autonomous triggering
on ordinary text. Keep both fitted scorers frozen and time the full
reader against Soft and a single-pass baseline on a changing bank.
The closed exam stayed sealed.
