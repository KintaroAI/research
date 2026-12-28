# A network of reusable predictors

**Research plan · 28 December 2026** · [Toolbox](TOOLBOX.md) · [Branching](BRANCHING.md) · [Earlier routed prediction plan](RESEARCH_PLAN.md)

> Can a network of predictors learn continuously if each predictor can decide when to participate,
> when to learn, when to preserve an existing computation and which other predictors to connect to?

**The goal is cumulative learning.** Given a continuous stream of experience, the network should discover
useful computations, keep them available and combine them to solve unfamiliar problems. It should add capacity
when sharing causes damage and release capacity when the extra computation stops helping. Ultimately it should
do this without task names, announced switches or a human specifying how to divide up the problem.

## Where to resume

[C96](column/00096-unfamiliar-messages/README.md) discovered
the C91 wiring with no labels or addresses on 560/560 independent
streams. Error fell to 11.40% versus 13.64% with random wiring
at equal cost. Walks reached 404/560 at 32 observations. Try
novel distractors among the input messages.
[Inspect the choices](/home/user/data/research/column/exp_00096/001_unfamiliar_messages/comparison.html).

[C62](column/00062-vote-age/README.md) reduced
reversals by delaying eligibility. Transfer fell on both fresh
streams and seven of eight first wins came later. Keep ordinary
voting. Pause the admission and voting comparisons. [Inspect the
delays](/home/user/data/research/column/exp_00062/001_votes/comparison.html).

[C67](column/00067-demoted-pairs/README.md) showed that
switching when all pairs lose priority did not track lost leaders.
Keep Count as reference and pause this comparison.
[Compare schedules](/home/user/data/research/column/exp_00067/001_demoted_pairs/comparison.html).

[C69](column/00069-supported-pairs/README.md) protected 63/64
stationary XOR rules but learned only 17/64 changed rules by 640.
[C70](column/00070-rule-reset/README.md) recovered
55 with three more revisions and 59 after clearing sender counts.
Erasing votes alone helped no additional receivers.
[C77](column/00077-remembered-guesses/README.md) separated
stored guesses from observations. It kept all 337 early corrections
on intact returns. On 26 accepted partial returns mistakes fell from
467 to 99. Only one such case was fresh. Keep this for clean feedback.
Test first-report errors before using it under noise.
[Inspect the first correction](/home/user/data/research/column/exp_00077/001_remembered_guesses/comparison.html).

[C95](column/00095-second-check/README.md) sent one of two checks
to a strong candidate short of evidence. With trained upper
XOR readers, all 224 lower rules froze correctly. Fresh upper
test errors fell from 1,532 to zero, a gain on three layouts.
Test reopening practice when a hidden connection changes.
[Compare checks](/home/user/data/research/column/exp_00095/001_second_check/comparison.html).

[C90](column/00090-hidden-logic/README.md) made grouping
matter with nonlinear hidden rules. [C93](column/00093-ready-pairs/README.md)
waited for four informative changes, finding 192/192 sets
of inputs. Five readers missed an output example. Direct still
led 191 to 187. Test releasing senders when their rule is unique.
[Inspect the waits](/home/user/data/research/column/exp_00093/001_ready_pairs/comparison.html).

[C86](column/00086-shared-pairs/README.md) learned both
layers from scratch on one-bit walks. All 48 readers and every
control were exact. Two different groupings achieved the same
minimum eight senders on layout 8602. [C88](column/00088-transfer-pairs/README.md)
selected between these solutions after eight reports and
reduced error on unseen combinations from 24.12% to 17.76%.
[C91](column/00091-crossed-pairs/README.md)
composed the third grouping for every eligible reader, reducing
error to 11.40%. We supplied the wiring. [C94](column/00094-asking-once/README.md)
then chose one extra question by disagreement and cut error
to 7.50% versus 9.40% at random. Where no route could express
the answer, it hurt. Test requesting another input when all
routes conflict.
[Compare the choices](/home/user/data/research/column/exp_00094/001_asking_once/comparison.html).

[C76](column/00076-held-messages/README.md) held out
half the vectors. Unique pairs passed 16,384/16,384. With two
valid explanations every cell learned both but half chose the
one that failed on new inputs.
[C78](column/00078-first-disagreement/README.md) repaired all
16 wrong choices with one distinguishing report. A false report
there displaced every correct route. Confirm when this is costly.
[Inspect both routes](/home/user/data/research/column/exp_00078/003_routes/comparison.html).

[Shakespeare parent messages](DECISIONS.md#pause-shakespeare-parent-messages)
remain paused.

[F116](llm-fundamentals/00116-prefix-agreement/README.md) kept both
predictors until the reader that won on the prefix led by
eight bits in the suffix. This saved 24% of cached predictions
with worst loss under 0.005 against full mixing on new text.
Test the same rule with three forecasts.
[Compare early release](/home/user/data/research/llm-fundamentals/exp_00116/comparison.html).

[F113](llm-fundamentals/00113-protect-return/README.md) detected each
exchange within 24–27 passages and protected ordinary stories.
[F115](llm-fundamentals/00115-wake-parent/README.md) trained the
better copy on each completed passage. Only one return update
went to moving. The changed spelling lost at most 0.00027, but
final ordinary loss trailed Always by 0.03127–0.03919. Compare
two readings of the same learner and test unfamiliar changes.
[Inspect the split](/home/user/data/research/llm-fundamentals/exp_00115/001_wake/comparison.html).

[F108](llm-fundamentals/00108-every-vote/README.md) kept the
same half of backup calls and let every call vote. Old stories
improved at the expense of new ones. Periodic votes still led
on spelling returns. If revisiting access, compare four calls
per 64 targets with two per 32.

## Research priorities

| In order | Decision to learn | What would count as progress |
|---|---|---|
| [1. Temporary branching](#1-temporary-branching) | When is a skill worth protecting? | Keep useful parents, learn the new stream and release unnecessary copies. |
| [2. Smallest necessary branch](#2-smallest-necessary-branch) | How much has to change? | Match a full copy's acquisition and retention with fewer private parameters. |
| [3. Learned connections](#3-learned-connections) | Who should exchange information? | Improve downstream predictions over fixed and shuffled wiring at equal cost. |
| [4. Recursive composition](#4-recursive-composition) | Can a learned combination become a reusable skill? | Solve unfamiliar combinations while the constituent skills stay frozen. |

## Independent decisions inside a predictor

A predictor might be a local cell, a layer, a whole Transformer or a group of predictors with a common
interface. Start with the smallest unit on which a question can be answered. A predictor should be able to
give a good answer without changing its weights. An idle predictor should occasionally get to try a forecast
without having to win a training update first.

| Decision | Question for the predictor | Evidence to try |
|---|---|---|
| Activation | Is this input relevant to me? | Similarity, cue order, recent activity in neighbors |
| Prediction | What do I expect next? | Local history and messages from active neighbors |
| Competition | Does my answer help the group? | Error with and without my contribution, compared with a cheap fallback |
| Plasticity | Should I learn from this observation? | Whether an update improves predictions on later observations |
| Protection | Would that update damage a useful computation? | A short trial and a self-generated examination |
| Branching | Can a small variation handle the conflict? | Gain from a private change compared with continued sharing |
| Connectivity | Whose information helps me predict? | Improvement beyond common background activity |
| Resources | Am I still worth keeping active or in memory? | Benefit on returns, redundant predictions, bytes and time |

For example, a familiar input can activate a confident predictor that learns very little. During a conflict
the same predictor could keep answering while a copy learns. A neighbor might learn from those answers while
the source stays fixed. Measure who predicted, who influenced the answer and who changed on each trial.
Start with explicit controls for these choices. Then test which choices predictors can make from local
evidence under a shared resource budget.

## 1. Temporary branching

[F85](llm-fundamentals/00085-second-window/README.md) found that a copy could follow the original learning
trajectory while a parent remained available. In [F87](llm-fundamentals/00087-smaller-shifts/README.md)
swapping **i** and **o** damaged old story predictions in both training orders without triggering the alarm
in 512 updates. [F94](llm-fundamentals/00094-dream-check/README.md) caught all eight large losses with
generated passages at 512 updates, but flagged every case at the smaller cutoff.
[F95](llm-fundamentals/00095-dream-order/README.md) missed all eight after shuffling the same letters.
[F96](llm-fundamentals/00096-early-branch/README.md) tested the first four
clocks below and acted at 128. The decision at 64 identified nine of ten useful parents with
no false alarms. Starting a backup in time was critical.
[F98](llm-fundamentals/00098-rolling-backup/README.md) tested the simpler signal
on 32 returns per skill. At the first decision it missed two useful parents and kept
four others. Repeating the trial protected both missed swaps. The generated exam lost
both swaps in one order. Preserve the early checkpoint when testing later decisions.
[F100](llm-fundamentals/00100-backup-access/README.md) found that the backup voted
on 499 of 512 i/o returns across phases and later stopped voting on 226. Separate delay
in first activation from time spent asleep after it has joined.
[F105](llm-fundamentals/00105-backup-patience/README.md) reduced the second
cost to 0.00354 by waiting for two failures. The first still cost 0.02878.
The additional votes broke the budget on eight streams.
[F106](llm-fundamentals/00106-earlier-checks/README.md) used half the backup
forecasts on every visit as well as stream H. Advancing checks after recent errors
helped the first vote arrive sooner. Later gaps while eligible to vote
cost 0.10160 of the 0.13732 excess bits per character after a spelling swap.
[F108](llm-fundamentals/00108-every-vote/README.md) allowed every
paid call to vote. All six schedules still missed all four spelling
cases. Only an answer-aware choice tailored to each visit reached
the margin with two votes in every four blocks.

[F101](llm-fundamentals/00101-frozen-tree/README.md) used preserved parents as
detectors for finer competition. All four sibling pairs beat both shuffled routes
and each parent's best single child. The tree lost to direct competition. Separate
the value of the new predictors from the value of restricting access to them.
[F102](llm-fundamentals/00102-flexible-routing/README.md) recovered access with
a cheap selector and extra competition on uncertain inputs.
[F107](llm-fundamentals/00107-learning-routes/README.md) passed during
mixed practice too. [F109](llm-fundamentals/00109-long-absence/README.md)
lost four old tests in each order during a long absence. The
damage persisted even when keeping the old winners.
[F111](llm-fundamentals/00111-one-learner/README.md) preserved the
originals and let a single copy learn. Acquisition improved over
competition. Letting the new copy answer caused the remaining losses.

### First comparison and replication controls

Use the same pretrained pairs and incoming excerpts across conditions. Include a familiar Shakespeare return,
ordinary new stories, the previously detected **a/e** exchange and the missed **i/o** exchange. Start small
and repeat promising comparisons in the reverse training order and on fresh documents by another author.

| Condition | What it tells us |
|---|---|
| Continue sharing | How much damage and acquisition occur without extra capacity? |
| Keep a permanent copy at the alarm | What does keeping every proposed branch cost? |
| Try a temporary copy at the alarm | Can an examination reject unnecessary branches? |
| Try a temporary copy periodically | How much does requiring surprise cause us to miss? |

Give temporary policies the same allowance for trial starts and one spare at a time. Set the periodic schedule
in advance, vary its phase and keep it independent of source changes. Carry routing and alarm history across
switches. Report actual trials, missed changes and delay from each change as well as time since the fork.

1. At a fork, select the parent by recent prediction error as in [F82](llm-fundamentals/00082-copy-window/README.md).
   Preserve the parent and copy its weights and optimizer state. Have the pre-fork learners generate a fixed
   examination following F94. Use these passages only for scoring. Keep real earlier examples out of the decision.
2. At **16, 32, 64 and 128 updates** after the fork, compare the same system with both available, with the parent
   removed and with the copy removed. Keep the other learners fixed for each comparison. Score incoming text
   before learning from it. Use the same generated passages and identical starting conditions for the router.
   For each old skill, subtract loss with both present from loss without the parent. A positive difference
   measures the benefit of keeping the parent. Record the parent's standalone score separately.
   Follow [the matched routing check](llm-fundamentals/tasks/00083-return-access.md#records-and-controls)
   on the same ordered targets. Measure both branches on both skills. [F58](llm-fundamentals/00058-fast-opening/README.md)
   showed why their roles cannot be assumed.
3. Try a three-way decision. Release a copy that adds no predictive value. Replace the parent when the copy
   improves incoming predictions and preserves earlier ones. Keep both when the copy helps on new input and
   removing the parent hurts on the examination. Set margins before the comparison and record uncertain cases.
4. First score all four decision times on identical trajectories. Then run the chosen rule online so its
   decisions affect later learning. Independently evaluate the worst increase in bits per character on the
   earlier open probes at each checkpoint and at 512 updates. Measure the first real return **before relearning**.

**What would change the plan?** A parent earns its place if removing it hurts actual routed predictions at
comparable new learning. Compare with simply storing a frozen backup. If the parent scores well alone but
the deployed network still fails, investigate access to the skill. If periodic copies catch damage the alarm
misses, keep periodic trials in contention. If the exam repeatedly keeps copies on familiar material or misses
severe damage, fix the decision rule before scaling.

## 2. Smallest necessary branch

An [80-weight command adapter](visual-motor-agent/00481-second-rule/README.md) preserved two reversals.
[Private vectors](visual-motor-agent/00295-packed/README.md) came close to three full predictors, yet one
misrouted episode caused severe damage. In [F27](llm-fundamentals/00027-private-path/README.md) the only
language path meeting both quality limits added 28.5% more weights. These were different tasks.

[F97](llm-fundamentals/00097-branch-size/README.md) held the assignment fixed. The map led at 128
on i/o, then trailed full by 0.02539 and 0.07298 bits per character at 512. Reversing words
left the best smaller option at least 0.6785 behind. Frozen originals guaranteed that the old
probe losses stayed within the margin.
[F99](llm-fundamentals/00099-lock-map/README.md) tested new stories. Storing 27 indices
and 3,072 private values met both learning limits on i/o and r/s in both orders. Only Full
passed on plain stories. Both Full and the small branch still lost over 0.03 on the average
first return after each swap. [F100](llm-fundamentals/00100-backup-access/README.md)
lowered the gap on all eight comparisons by adjusting the priors. With the switch
hidden, both learned branches still missed both exchanges in SG.

Hold the conflict, starting checkpoint, examples and fork time fixed. First isolate capacity by giving each
candidate the same routing decisions. Then let the network choose. Compare routing alone, a learned input
or output mapping, private parameter vectors, a private attention or feedforward block, one duplicated layer
and a full copy. Freeze the shared computation during this comparison. Give each option the same small budget
for learning-rate selection.

Measure acquisition speed, immediate retention, first-return performance, extra weights, optimizer memory
and runtime. Choose the smallest option that meets both quality limits set against the full copy. Try a
change of underlying rule alongside a symbol remapping. A cheap solution to a spelling change may only
have learned the alphabet. Eventually test whether the learner can escalate to a larger branch on its own.

## 3. Learned connections

[C32](column/00032-learned-neighbors/README.md) tested the design below on two seeds.
The shortlist beat fixed and shuffled links without relying on refusal. Raw and
adjusted scores kept all 32 useful pairs and tied on fresh fair scenes. [C34](column/00034-four-links/README.md)
reduced the list to four. Both rankings still kept all useful inputs.
[C61](column/00061-noisy-links/README.md) flipped one input
and its copy together during discovery. At 25% Adjusted cut live
errors from 3,552 to 348 with equal pair checks. Raw won live with
hidden inputs. [C63](column/00063-noisy-practice/README.md)
removed clean practice before separation. Adjusted retained its
visible advantage on all six seeds. [C64](column/00064-waiting-pairs/README.md)
improved average errors with faster rechecks but missed the
per-seed target. Distinguish additional exits from faster returns.

[C65](column/00065-parity-links/README.md) showed that even
a previous scene can reveal XOR inputs if the regime persists.
[C66](column/00066-single-partner/README.md) removed the
rhythm and all copies. Open won against the permanent shortlist
at two pair checks, with higher memory and CPU cost.
[C68](column/00068-reopen-links/README.md) beat both
by revising the shortlist using all observations. The initial
peak of 276 pairs remained. [C72](column/00072-six-from-start/README.md)
cut that peak to six by maintaining all individual sender counts.

Use the simpler **Reserve** rule from [C31](column/00031-repeated-patches/README.md). A leader and a
rotating challenger preserve slow votes but react quickly to contradictions. Add the background comparison
from [S33](thalamus-sorter/00033-discount-activity/README.md). It rejected shared-rhythm decoys, yet its
measured prediction gain came entirely from falling back to a constant guess.

Give receivers a useful pair, a shared rhythm and a perfect shortcut that later breaks. Vary feedback noise,
hide inputs and test the original rule again before relearning. Compare learned wiring with fixed wiring,
shuffled learned links of the same degree and competition alone. Match pair checks and messages, charge for
sorting and background estimation, and repeat at equal total compute.

Require better predictions on visible inputs at matched coverage. Report errors during acquisition, recovery
time, false refusals, fallback accuracy and hidden-input performance separately. If the only gain is safer
refusal, record that capability and keep the connection-learning question open.

## 4. Recursive composition

[C74](column/00074-frozen-messages/README.md) trained two
layers in sequence using a local correctness bit at each level.
The top layer discovered disjoint pairs of messages to solve
four-bit parity. [C76](column/00076-held-messages/README.md)
generalized perfectly to unseen combinations on the unique split.
On the ambiguous split both tables were present in every cell,
leaving a selection problem.

[C33](column/00033-frozen-tiles/README.md) tested the sequence below. The learned
symbol assignment worked and every intermediate swap redirected the answer.
The extension supplied two pairs with the first always correct. [C35](column/00035-balanced-groups/README.md)
varied both the assignment and the order. Both seeds passed. [C36](column/00036-discover-groups/README.md)
then recovered groups without a list. The balanced schedule makes recovery
easy to explain. [C37](column/00037-uneven-exploration/README.md)
retained exact recovery with random sampling but missed the planned early lead.
[C38](column/00038-limited-memory/README.md) matched full memory at the end
with four slots but took longer to admit useful operations.
[C60](column/00060-early-admission/README.md) accelerated
admission, with a gain at 256 on just one of four streams.
[C62](column/00062-vote-age/README.md) reduced reversals
but delayed first wins with a 64-trial minimum age.
[C39](column/00039-recursive-actions/README.md) used the unrestricted C37
winners for a second round of discovery. Both seeds recovered all three
effects at both lengths. [C40](column/00040-group-boundaries/README.md)
held group count fixed. Shuffled lengths slowed discovery but preserved
enough alignment to leave the final advantage of original boundaries
unresolved. [C41](column/00041-shifted-cuts/README.md) displaced all five
cuts. The result fell below individual moves. [C42](column/00042-learned-cuts/README.md)
inferred cuts from recurring pieces and sped up discovery at fixed
piece count. [C43](column/00043-unknown-count/README.md) retained
perfect transfer after hiding that count despite many split errors.
[C44](column/00044-variable-count/README.md) varied true counts and
exposed residual errors when applying an operation within a parsed
sequence. [C45](column/00045-matched-moves/README.md) matched primitive
move totals and confirmed sensitivity to order. [C46](column/00046-split-effects/README.md)
tested two rules for combining scores. Different cuts sometimes
preserved even the edited outcome. [C47](column/00047-ambiguous-context/README.md)
allowed both groupings and found that preceding context helped on
conflicts. [C48](column/00048-cue-reliability/README.md) found that
estimates of cue reliability transferred inconsistently.
[C49](column/00049-practice-selection/README.md) improved forecasts
by asking where likely explanations disagreed.
[C50](column/00050-family-balance/README.md) found that balancing
families recovered part of the gain.
[C51](column/00051-borrowed-curiosity/README.md) found a modest
average benefit of matching questions to a learner's own feedback
with full access. [C52](column/00052-fresh-pairs/README.md)
replicated the average gain on fresh pairs, with a smaller gain
on excluded families. [C53](column/00053-shared-questions/README.md)
reduced distinct requests by sharing choices, at some cost to
full-pool forecasts. [C54](column/00054-cell-curiosity/README.md)
found that disagreement among competitive cells could miss common
patterns. [C55](column/00055-random-exploration/README.md)
recovered the missed pattern with random exploration. Keep measuring
previously learned patterns because some later predictions regressed.
[C59](column/00059-practice-timing/README.md) showed why
tracking individual examples matters. Random recovered most
of the cases that only guided practice got right initially.

Start with asymmetric tiles. Independently learn **A** to rotate a tile a quarter turn, **B** to reflect it
and **C** to locate a marked feature. Freeze all three. Choose examples on which order changes the answer.

| Test | What may learn | What it establishes |
|---|---|---|
| Supply the route A → B → C | Nothing | The learned interfaces work together. |
| Learn to select routes from cues on familiar combinations | Connections and selector only | Existing computations can support new behavior. |
| Hold out B → A → C and A → A → C | Nothing during evaluation | The selector can recombine known operations and reuse a step. |
| Expose A → B as one callable predictor and use it in a longer unseen route | Freeze the group and its internal routing | A learned combination can itself serve as a building block. |

Use new tiles and compare with shuffled connections and a direct predictor at matched cost. Swap intermediate
outputs between examples and check whether the answer follows the substituted state. Check the skills in
isolation afterwards. A supplied route tests compatibility. Claim independent composition only when the network
chooses the right route on unseen combinations.

This extends the [neighboring-cell example](BRANCHING.md#start-with-two-neighbors). As in dynamic programming,
the aim is to solve small problems once and reuse their solutions. Computations can share inputs, branch,
merge and send feedback. A strict tree would prevent some of that reuse.

### Simplify a learned network

[Two later tests](BRANCHING.md#when-can-we-remove-or-share-a-predictor) follow growth.
Bypass a parent left with one child after pruning. Try one shared Transformer where
two branches often fire together. In both cases compare rare returns and continued
learning before retiring the original nodes.

## How to keep the goal in view

- Run small comparisons, change one mechanism at a time and set success and stopping criteria before training.
  Use open probes for development. Keep the closed exam sealed.
- After each decisive result, update **Where to resume** and link the report beside the question it answers.
  Put reusable methods and negative results in the [toolbox](TOOLBOX.md).
- Defer larger expert banks and additional teacher timescales until these four questions are clearer.
  Revisit scale when a measured capacity limit justifies it.
- The eventual test is one continuous stream where old skills return in unfamiliar combinations. Measure
  what the network can do immediately, how quickly it learns what is missing and how its memory and compute
  grow. A useful system should need progressively less new learning for problems built from familiar parts.
