# Open research questions

The [research plan](REUSABLE_PREDICTORS.md) sets the order of work. The [decision history](DECISIONS.md)
explains the choices. These are proposed tests as of 27 December 2026. The [toolbox](TOOLBOX.md#other-open-questions)
also holds ideas that have yet to enter the plan.

When a result changes an answer, link the report here and narrow the remaining question. Mark resolved
questions with the date and answer. Record any change of direction in the decision history.

## Can a generated examination identify a useful parent early?

**First priority.** [F96](llm-fundamentals/00096-early-branch/README.md) retrospectively
separated all 18 labels by the copy’s recent advantage. On 27 December
[F98](llm-fundamentals/00098-rolling-backup/README.md) tested that signal prospectively.
It identified 2/4 useful parents with 4/8 false alarms at the first decision. The generated
exam identified none. Repeated decisions passed 9/12 and 7/12 deployment cases respectively.

When should a dormant backup start voting? Keep its original weights while learning
continues. Compare continuous voting against periodic checks on the same stream.
Measure new learning, short returns, extra forecasts and storage separately. The
always-stored backup spent capacity on all six benign cases. A later decision to
delete a backup needs its own evidence.
[Protocol](REUSABLE_PREDICTORS.md#1-temporary-branching)

## Which conflicts need more than a change of interface?

**Second priority.** [F97](llm-fundamentals/00097-branch-size/README.md) found an exact i/o
exchange in the trained map. [F99](llm-fundamentals/00099-lock-map/README.md) answered the
projection question on 27 December. Locking the stable permutation improved all four swaps.
Adding private biases and normalization values met the full copy’s quality limits on swaps,
but missed on plain stories. The held-out gain from adding vectors cleared 0.03 in one order.

How much of the short-return penalty comes from the probability carried into a new visit?
Compare the same frozen forecasts with the carried prior and an equal-family diagnostic reset.
A deployable alternative must also pay for its mistakes on uninterrupted text and receive
no boundary signal. Measure assignment separately from capacity.
[Branch size comparison](REUSABLE_PREDICTORS.md#2-smallest-necessary-branch)

## Can learned neighbors improve predictions after a shortcut fails?

**Third priority.** Combine [local competition](column/00031-repeated-patches/README.md) with a
[check for shared background activity](thalamus-sorter/00033-discount-activity/README.md). Break the
shortcut independently of the shared rhythm. Does the receiver find a useful connection?

Require lower error on visible inputs at matched coverage and compute against fixed links, shuffled
links of the same degree and competition alone. Count refusals and fallback wins separately.
[Learned connections protocol](REUSABLE_PREDICTORS.md#3-learned-connections)

## Can a learned route become a reusable operation?

**Fourth priority.** [Task-specific wiring](column/00007-composition-wiring/README.md) helped on simple
relations. Can a selector assemble familiar operations in an unfamiliar order without further training?

Use asymmetric tiles where rotation then reflection differs from reflection then rotation. Freeze the
skills, hold out one order and swap intermediate outputs to test whether the answer follows the substituted
state. Then freeze a learned pair and test it inside a longer route. [Recursive composition protocol](REUSABLE_PREDICTORS.md#4-recursive-composition)

## Which parent updates can we skip safely?

**Follow-up.** In [F92](llm-fundamentals/00092-fresh-returns/README.md), updating once every four wins
saved optimizer steps but exceeded the allowed loss on two of three fresh returns. At the same budget,
compare updating on unusually high errors with periodic and random timing. Does it save elapsed time while
preserving each returning skill? [Earlier controls](TOOLBOX.md#skipping-wins-by-an-established-learner)

## Would better routing protect shared endings without adding experts?

**Deferred.** [F62](llm-fundamentals/00062-private-transformers/README.md) found more interference on
endings shared by Shakespeare and stories in the larger bank. Hold the bank fixed, vary how much context
selects a predictor and score shared endings separately in both orders.
[When to revisit scale](DECISIONS.md#defer-larger-expert-banks)

## Would a second teacher preserve a skill the student can use?

**Deferred.** In [V432](visual-motor-agent/00432-long-teachers/README.md), the strongest student on
familiar games still missed all 72 vertical forced detours. First identify a skill that the student
actually acquired and later lost. At equal total teaching strength, compare one slow teacher with two
and test the student alone on old skills and a new rule.
[When to revisit teacher timescales](DECISIONS.md#defer-additional-teacher-timescales)
