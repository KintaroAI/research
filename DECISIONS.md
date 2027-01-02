# Research decisions

These choices come from the [reusable predictors plan](REUSABLE_PREDICTORS.md) of 27 December 2026.
The linked experiments explain the rationale. Conditions for revisiting each choice are proposals.
See [open questions](OPEN_QUESTIONS.md) for the unresolved tests.

When a decision changes, append a dated entry with its evidence and the condition for revisiting it.
Link the previous entry to its replacement so a later reader can trace the change.

## Test temporary branches on a schedule as well as on surprise

**27 December 2026 · First comparison.** A copy absorbed nearly all updates in
[F85](llm-fundamentals/00085-second-window/README.md). In
[F87](llm-fundamentals/00087-smaller-shifts/README.md), exchanging **i** and **o** hurt earlier stories
in both training orders while the alarm stayed silent for 512 updates. A test that starts every trial
at an alarm would exclude those failures.

Give periodic and surprise-triggered trials equal opportunities to start. Keep the schedule independent
of source changes. Use generated passages only for scoring. Shuffling the same letters destroyed the
signal in [F95](llm-fundamentals/00095-dream-order/README.md). Reconsider periodic trials if the alarm
catches the same damage as early with fewer unnecessary copies.
[Full comparison](REUSABLE_PREDICTORS.md#1-temporary-branching)

## Compare branch sizes on the same conflict

**27 December 2026 · Second priority.** [V295](visual-motor-agent/00295-packed/README.md) came close to
full predictors with private vectors, yet one wrong assignment erased much of a skill until its return.
The only private language path meeting both targets in [F27](llm-fundamentals/00027-private-path/README.md)
needed 28.5% extra weights. Results across tasks cannot settle which branch to use.

Separate the effects of capacity and routing. Prefer a smaller option for a given conflict if it matches
the full copy's learning and retention with the same routing and remains useful under learned routing.
[Comparison design](REUSABLE_PREDICTORS.md#2-smallest-necessary-branch)

## Separate better connections from safer refusal

**27 December 2026 · Third priority.** Start from Reserve. It matched Supported's recovery speed with
116 fewer acquisition errors across the held-out tests in [C31](column/00031-repeated-patches/README.md).
In [S33](thalamus-sorter/00033-discount-activity/README.md), the gain after the shared rhythm ended came
entirely from a constant fallback. Credit learned wiring only if it also improves the predictions made
with visible inputs at equal coverage and cost. Otherwise keep the fallback as a separate tool.
[Connection controls](REUSABLE_PREDICTORS.md#3-learned-connections) · [Result](#count-acquisition-when-learning-neighbors)

## Test composition with frozen skills

**27 December 2026 · Fourth priority.** A downstream cell struggled even with perfect input codes in
[C6](column/00006-composition/README.md). Choosing the operation by hand helped in
[C7](column/00007-composition-wiring/README.md). First check whether a supplied route works. If it fails,
inspect the interfaces. Require the network to select a valid route for unseen combinations before
claiming independent reuse. [Composition tests](REUSABLE_PREDICTORS.md#4-recursive-composition) · [Result](#separate-using-a-group-from-discovering-it)

## Defer larger expert banks

**27 December 2026 · Deferred.** [F62](llm-fundamentals/00062-private-transformers/README.md) found
better overall results with 20,000 Transformers than with 200. The reduction in forgetting came from
endings absent from the second source, and 6,385 models never trained. Revisit growth after the
[four priorities](REUSABLE_PREDICTORS.md#how-to-keep-the-goal-in-view) clarify whether a measured capacity
limit remains when useful predictors are reachable and correctly assigned.

## Defer additional teacher timescales

**27 December 2026 · Deferred.** A slower average bought time before a split in
[F86](llm-fundamentals/00086-average-drift/README.md), yet three of four tests crossed the damage
threshold after 128 excerpts without a split. In the cursor game, shifting a wall one cell changed
the frozen student's performance sharply in [V433](visual-motor-agent/00433-detour-context/README.md).
Both delay and unfamiliar layouts can affect apparent retention.

After the [four priorities](REUSABLE_PREDICTORS.md#how-to-keep-the-goal-in-view), revisit the
[extra teacher](MASKED_PREDICTION.md#does-the-extra-teacher-help-the-student) if a learned skill
reliably degrades with time away and the existing teacher cannot preserve it in the student.

## Preserve a pre-change checkpoint in the next comparison

**27 December 2026.** Keep the [scheduled control](#test-temporary-branches-on-a-schedule-as-well-as-on-surprise).
In [F96](llm-fundamentals/00096-early-branch/README.md) the alarm missed i/o twice. Saving after
16 excerpts protected both spelling conflicts in both orders. At 80 the parent already showed
damage. Test a rolling backup against a live spare, charging both for storage. Revisit the
extra cost of generated examinations if they distinguish benign learning from interference
on fresh material better than the simpler incoming signal. A single returning passage and
two fixed phases cannot settle either comparison.

## Separate the cost of a spelling change from access to the old spelling

**27 December 2026.** Use the locked map with private biases and normalization as a small
baseline for letter swaps. [F99](llm-fundamentals/00099-lock-map/README.md) met the
acquisition and long-probe limits in both orders on two exchanges. Keep the full branch
as a control for changes in the text itself. It alone passed on plain stories. Require a
short return check before adopting either path for continual learning. Both exceeded
the 0.03 mean first-return margin on every swap. Revisit the small baseline when the
assignment is learned or the spelling rule varies with context.

## Keep the first backup while testing when it should vote

**27 December 2026.** In [F98](llm-fundamentals/00098-rolling-backup/README.md) the
generated check missed all four valuable i/o backups at the first decision. Subsequent
trials recovered two. Its 35 exams added 573,440 generated targets and 1,720,320 scores.
Use the simpler incoming rule and the dormant backup as controls. Separate activating
a stored predictor from deciding to erase it. Reconsider the exam for deletion if a
later check retains protection with fewer idle backups at a measured total cost.

## Keep continuous voting as the access control

**27 December 2026.** [F100](llm-fundamentals/00100-backup-access/README.md) rejected both
sparse voting schedules for general use. Periodic checks saved 58.47% of backup forecasts
on the incoming stream but missed all four i/o return margins. Test the deactivation rule
separately. Reconsider sparse voting if it clears the same 0.03 loss margin within half
the backup forecast budget in every case. Keep the boundary-aware reset diagnostic only.
[Follow-up](#keep-the-backup-budget-on-ordinary-streams)

## Separate specialization from the choice to grow deeper

**27 December 2026.** [F101](llm-fundamentals/00101-frozen-tree/README.md) found that
every child beat its sibling on its own new continuations. Direct competition among
four also protected the old skills and beat the frozen hierarchy in both orders.
Use Flat as the control. Do not add another level under the same exclusive gate.
Revisit depth if the parent decision earns the planned quality margin, or if a
separate cost comparison shows similar quality at a lower total cost. See the separate
[backup timing result](#keep-the-backup-budget-on-ordinary-streams).

## Keep a cheap first choice and allow challenges

**27 December 2026.** [F102](llm-fundamentals/00102-flexible-routing/README.md) passed
both frozen comparisons with Table 25 and Table 50. Use Table 25 as the cheaper
baseline. Inviting all four on close calls saved 17–20% of batch time versus
running all four every time. Keeping the full parent detectors used more forecasts
than direct competition. Retain the [depth decision](#separate-specialization-from-the-choice-to-grow-deeper)
until continued learning confirms that selective updates preserve skills. Revisit
the selector if ordinary returns deteriorate or the savings disappear on a live stream.

## Stop the Shakespeare tree at four leaves

**27 December 2026.** [F103](llm-fundamentals/00103-writing-tree/README.md)
missed the 0.03 improvement over continuing either a single writer or the pair.
Neither sibling pair showed a two-way advantage on its own continuations. The
more frequent switches did not yield more meaningful passages. Reopen growth
when a smaller collaboration improves both prediction and writing against
continued single and averaging controls. Separate the value of averaging from
competitive training first. Keep one output per prompt per reader when judging
context to prevent repeated sampling patterns giving away the prompt.

## Separate use of a message from its training benefit

**27 December 2026.** In [F104](llm-fundamentals/00104-writing-together/README.md)
muting a trained parent link cost 0.11448 bits per character. Adding that
link over training without it saved only 0.00986. Both planned comparisons
missed their prediction margins and neither improved writing. Keep a trained
no-link control alongside the muted intervention. Continue to defer more tree
levels until the connection demonstrates useful information transfer and
a writing gain. The one-seed result leaves other ways to communicate open.
The [follow-up is paused](#pause-shakespeare-parent-messages).

## Pause Shakespeare parent messages

**27 December 2026.** Matching only the last eight characters of the parent's
history in [F104](llm-fundamentals/00104-writing-together/README.md) came
within 0.00152 bits per character of the full history. Local word completion
could explain much of the benefit. Set this line aside. If we return to it,
use the [missing fact test](OPEN_QUESTIONS.md#can-a-parent-pass-a-missing-fact-to-its-children)
where the same local context requires different answers.

## Keep the backup budget on ordinary streams

**27 December 2026.** In [F105](llm-fundamentals/00105-backup-patience/README.md)
waiting through one failed check improved all four spelling returns. Only
two met both limits. The other eight streams overspent. Keep continuous voting
as the control. Reconsider sparse access if an earlier signal reduces the
initial delay and fits both limits across every stream.
[Equal-cost follow-up](#compare-earlier-checks-with-periodic-votes).

## Count acquisition when learning neighbors

**27 December 2026.** [C32](column/00032-learned-neighbors/README.md) supports
a learned shortlist for recovery under a two-pair limit. Keep raw association
as the simpler control. Removing rhythm decoys tied its final accuracy. Revisit
the correction when useful senders are lost to decoys. Retain wide early search
as the lifetime control when extra calls are available.
[Four-link result](#keep-ties-out-of-the-wiring-comparison)

## Separate using a group from discovering it

**27 December 2026.** [C33](column/00033-frozen-tiles/README.md) supports reuse
with a supplied grammar. Keep the intermediate swap test. Both seeds rewarded
the first pair, and three target transformations were unavailable to whole-string
retrieval. Require a balanced choice with distinct answers before attributing
success to learning which group to call. Automatic grouping remains open.
[Balanced result](#require-balanced-choices-before-discovery)

## Keep ties out of the wiring comparison

**27 December 2026.** [C34](column/00034-four-links/README.md) found that
the fourth sender always outranked the fifth on visible inputs. Cutting below
four could separate originals from indistinguishable copies by identifier.
Keep four as a control. Test correction when raw scores genuinely lose a useful input.

## Require balanced choices before discovery

**27 December 2026.** [C35](column/00035-balanced-groups/README.md) met the
balanced criterion. Fixed choices scored half and the learned bindings were
exact in all eight conditions. Proceed to discovery. Keep the balanced
choice as a control when comparing cues with known alternatives.
[Discovery result](#test-action-discovery-without-exhaustive-coverage)

## Test action discovery without exhaustive coverage

**27 December 2026.** [C36](column/00036-discover-groups/README.md) recovered
every target group. Under exact balance the per-path reward rate is proportional
to the count of matching windows. Keep separate scores as a control and withhold
a preference for pooling until the earlier advantage survives uneven exploration.

## Keep the separate-count control

**27 December 2026.** [C37](column/00037-uneven-exploration/README.md) found
all four operations on both seeds with pooled evidence. The early advantage
over separate scores in C36 failed to repeat at both planned checkpoints.
Use pooled maps for the subsequent tests because they recovered every cue.
Check strongly biased or incomplete exploration before preferring them generally.

## Separate admission from retention

**27 December 2026.** [C38](column/00038-limited-memory/README.md) matched
22 slots with four at the end, yet at 256 trials it had found only half
the groups. Its weakest-first rule never evicted a correct operation.
Track first sighting, first admission, first win and eviction when testing
competition. Keep the unrestricted control until the delay is resolved.

## Check alignment before adding a third level

**27 December 2026.** [C39](column/00039-recursive-actions/README.md)
solved 4,608/4,608 when inherited boundaries matched the simulator, versus
2,688 for the same actions without boundaries. The half turn accounted
for the only target absent from both action lists. Keep the primitive
actions and feedback fixed and vary segmentation at equal group count.
Revisit a deeper hierarchy after separating the benefit of short histories
from knowing which steps belong together.

## Measure residual alignment in grouping controls

**27 December 2026.** [C40](column/00040-group-boundaries/README.md)
matched six calls and 21 windows per trial when shuffling lengths. The
original cuts helped at 256 but both grouped histories finished with
perfect transfer. Shuffling preserved 5,807 of 15,360 hidden spans at
the right token count. Nearly all the observed correlation came from
that subset. Keep the original and flat controls. Test zero shared
interior cuts before treating arbitrary grouping as sufficient. Track
changes to end pieces, token counts and available one-call shortcuts.

## Test learned boundaries with the spellings withheld

**27 December 2026.** [C41](column/00041-shifted-cuts/README.md) moved
every interior cut. Transfer fell to 384/4,608 against 2,688 ungrouped
and 4,608 under both earlier groupings. Keep individual moves as a control.
Try inferring boundaries before adding another level. Withhold the four
original spellings in a discovery test because none is a prefix of another.
Knowing that dictionary would make the original split directly readable.
Measure boundary recovery and transfer separately before attributing a
gain to discovered operations. [C42 tested this proposal](#measure-learning-speed-with-inferred-boundaries).

## Measure learning speed with inferred boundaries

**27 December 2026.** [C42](column/00042-learned-cuts/README.md)
recovered every cut on 2,141/2,147 first-seen ambiguous paths versus
187 with uniform random cuts. Keep the early checkpoints. The 12/12
versus 7/12 gap at 256 trials disappeared at 640, and both transferred
perfectly. Keep random grouping as a control because it preserved 755
of 2,070 successful spans. Revisit how much of the early lead survives
once the parser must infer the piece count. A claim about final gains
needs a test where the control has room to improve.
[C43 removed the hint](#separate-inferred-counts-from-useful-local-spans).

## Separate inferred counts from useful local spans

**27 December 2026.** [C43](column/00043-unknown-count/README.md) hid
the count. The learner inferred 1,756/2,205 first-seen counts and 1,369
exact splits, preserving 1,621/2,070 successful spans across all trials.
It solved all 4,608 transfers versus 1,536 with uniform counts and cuts.
Keep measuring local span recovery alongside exact splits. On the weaker
seed, incorrect splits with the relevant span intact contributed 0.1503
to a mean winning correlation of 0.3324. A constant count of six would
be perfect on the current data. Revisit content-based counting when
different true counts are equally likely at each raw length.
[C44 balanced those counts](#test-the-parser-during-transfer).

## Test the parser during transfer

**27 December 2026.** [C44](column/00044-variable-count/README.md)
solved 4,608/4,608 longer tests once the operation had been selected.
Using that operation at a given index in the parser's own split exposed
ten errors across 2,304 substitutions. Keep both tests. The frozen
parser got 382/384 counts right versus a retrospective ceiling of 338
for rules using only the totals of A and B. Revisit how much order helps
on unfamiliar strings matched for both letter totals. The current
substitution test still supplies the replacement position and width.
[C45 matched those totals](#compare-orders-on-unseen-strings).

## Compare orders on unseen strings

**27 December 2026.** [C45](column/00045-matched-moves/README.md)
found that matching A and B totals and even all four adjacent-move
totals still let the frozen parser recover both counts in 11,226 of
11,366 pairs. Keep the individual strings as the unit of evaluation
and report partner reuse. Just three errors on one seed caused 1,032
failed pairs in the full comparison. All three repeated the same merge
as C44, where averaging over 20 possible six-group patterns favored
five triples. Keep the current rule until a comparison on untouched
strings can measure any new errors across counts.
[C46 checked all group counts](#score-equivalent-outcomes-together).

## Score equivalent outcomes together

**27 December 2026.** [C46](column/00046-split-effects/README.md)
found that two groupings can lead to the same result even when the
requested edit replaces different moves. Keep boundary recovery as
a diagnostic and give full credit for equivalent maps. Of the 972
requests on fresh strings where the rules disagreed, 26 passed with
different offsets. The strongest split fixed 922 requests with no
losses on seed 1. Seed 0 was already perfect. Retain averaging as
the baseline and keep the strongest split as a comparison. Revisit
the choice when both rules have room to improve, and distinguish
uncertainty about an unseen dictionary from genuine ambiguity.
[C47 allowed both readings](#measure-when-context-helps).

## Measure when context helps

**27 December 2026.** [C47](column/00047-ambiguous-context/README.md)
allowed two readings of identical moves and scored the same edit on
both. Keep conflicting effects separate from the 9,404 of 22,089
requests that work either way. The order of earlier events raised
conflict accuracy from 50% to 67.99% on both seeds, yet changed the
answer on every uninformative string too. Check probability estimates
on neutral cues before relying on a switch as evidence of useful
context. Revisit generalization with unfamiliar differences in word
counts and with candidate rank balanced against cue meaning.

## Keep fixed confidence as a control

**27 December 2026.** [C48](column/00048-cue-reliability/README.md)
beat fixed 75% confidence on only one of two seeds when testing
unfamiliar word-count patterns. Keep that baseline and defer adopting
the estimator. With the neutral family removed, all 205 usable
examples per seed supported the same association between more `BAB`
and fewer `BA`. Test whether selecting examples that separate likely
explanations improves forecasts over random practice with the same
feedback budget. Revisit adoption if the gain holds on both seeds
and the learner distinguishes neutral from informative cues.
[C49 tested that choice](#keep-disagreement-as-an-option-when-feedback-is-scarce).

## Keep disagreement as an option when feedback is scarce

**27 December 2026.** [C49](column/00049-practice-selection/README.md)
beat random practice on both logs at 32 and 64 useful bits. At 64 it
beat fixed 75% confidence and passed the confidence checks with all
families available. Use it as a benchmark when candidate screening
is cheap and feedback scarce. It needed 429 inspections versus about
103 and only one log supported halving feedback. On excluded families
the overall gain hid worse neutral forecasts. Retain the fixed control
and compare with a policy that simply spreads practice across families
before attributing the gain to the learner's changing beliefs.
[C50 tested balanced sampling](#keep-disagreement-as-the-practice-benchmark).

## Keep disagreement as the practice benchmark

**27 December 2026.** [C50](column/00050-family-balance/README.md)
found that selecting the least sampled family beat Random but lost
to Disagreement at 32 and 64 observations on both logs with full
access. Keep Novelty as a control for coverage. Both screened all
429 candidates. Novelty could determine its schedule in advance.
The ranking was mixed with whole families unavailable. Revisit
the value of adapting to the learner's feedback after comparing
the same selector driven by independent simulated answers.
[C51 swapped question schedules](#keep-the-reciprocal-comparison).

## Keep the reciprocal comparison

**27 December 2026.** [C51](column/00051-borrowed-curiosity/README.md)
paired two question schedules with each of two independent outcome
streams. With the full pool, choosing one's own questions reduced
mean error for both pairs at 32 and 64. On seed 1 both learners
did better with the original learner's questions at those budgets.
Retain both the pair mean and each recipient's comparison. Revisit
the benefit of individual selection after redrawing both streams,
especially when entire families are unavailable.
[C52 repeated the swap](#keep-individual-selection-as-the-baseline).

## Keep individual selection as the baseline

**27 December 2026.** [C52](column/00052-fresh-pairs/README.md)
found lower mean error with own questions on 32 fresh pairs at both
later budgets with full access and with test families excluded.
At 64 with full access, 10 of 64 learners did better borrowing.
Retain individual comparisons and use the pair for uncertainty.
The two lists shared 78.75% of their questions under common
tie-breaking. Reconsider separate selection if a joint sequence
preserves forecast quality for both learners while reducing the
number of distinct questions requested.
[C53 tested joint selection](#separate-question-cost-from-answer-cost).

## Separate question cost from answer cost

**27 December 2026.** [C53](column/00053-shared-questions/README.md)
reused C52's 32 pairs. With full access, sharing 56 choices saved
10.2% of distinct requests while both learners still supplied
64 answers each and performed slightly more variance calculations.
The mean Brier increase was 0.000608. Its interval crossed our
0.0005 tolerance and 31 of 64 learners exceeded it. Keep independent
choice as the baseline. Revisit sharing when acquiring new inputs
is costly and test whether earlier private choices preserve quality.
Report both individual losses and distinct requests.
[C54 moved to learning cells](#retain-random-practice-for-learning-cells).

## Retain random practice for learning cells

**27 December 2026.** [C54](column/00054-cell-curiosity/README.md)
moved disagreement from fixed explanations into eight competitive
cells. Random practice beat both joint and independent disagreement
on Brier for both seeds after 32 and 64 updates. With equal feedback
one group received just one example of a pattern available in 61
batches. All its prototypes were still active. Use random practice
as the baseline here. Revisit selective practice if it preserves
coverage and improves frozen network scores. The C53 comparison
on fixed explanations remains a separate result.
[C55 tested the timing of random choices](#space-random-choices-when-using-disagreement).

## Space random choices when using disagreement

**27 December 2026.** [C55](column/00055-random-exploration/README.md)
used the same streams and 64 requests as C54. Both schedules
recovered a previously missed pattern. One random choice in four
beat 16 at the beginning on final joint Brier on both seeds.
Use Periodic for selective comparisons and retain Random as the
forecast baseline. Random had the lowest Brier. Reconsider the
action policy if Periodic's small accuracy gain holds on fresh seeds.
Track losses on previously correct examples as well as coverage.

## Check acquisition when repairing lost answers

**28 December 2026.** [C56](column/00056-prototype-swaps/README.md)
showed that the votes at step 16 recovered much of a lost pattern
at step 64 while losing most new joint successes on the same run.
Keep live votes as the control. Before testing a lock, ask whether
adjusting for practice frequency helps the neglected patterns
without hurting joint accuracy or forecast quality. The swaps alone
cannot resolve what would happen under a changed learning rule.

## Test the correction in Shared first

**28 December 2026.** [C57](column/00057-practice-frequency/README.md)
improved frozen joint Brier over intact votes and the mean of 81
wrong assignments on all eight C55 states. Warmup lost five correct
pairs on seed 43, failing the combined test despite repairing the
selected failure on seed 42. Only Shared passed both seeds. Test
whether changing practice decisions adds anything to changing
votes at test time. Keep Random as the strongest Brier control.

## Keep random practice for long stationary streams

**28 December 2026.** [C58](column/00058-live-practice/README.md)
found more correct pairs under Periodic at 64 on two fresh seeds,
repeating C55. Random reached higher final accuracy and lower
joint Brier at 4,096 under both readouts. Selection with adjusted
votes hurt at 64. Test the timing of a fixed number of guided
choices before investing in a more complex selection policy.

## Compare earlier checks with periodic votes

**28 December 2026.** [F106](llm-fundamentals/00106-earlier-checks/README.md)
held access to half of both the stream and each visit. After the spelling
swap, acting on recent errors shortened the wait by about four characters
relative to fixed checks. Mean G loss rose by 0.00131 bits per character.
Clock cost 0.02123 less than acting on recent errors. Keep Clock as an
equal-cost comparator and Always as the quality reference. Revisit early
checks if using the paid slots better also meets the +0.03 limit on each
stream and return in all twelve cases.

## Evaluate short practice schedules by time to competence

**28 December 2026.** [C59](column/00059-practice-timing/README.md)
found that a 64-step dose of guidance improved accuracy at 256,
then trailed fully random practice by three and four pairs at
4,096. Most early successes survived. Retain Random for long
stationary streams. Revisit guidance for short budgets or a
changing distribution, tracking both calibration and lost wins.

## Use conditional competition as a mixed training baseline

**28 December 2026.** [F107](llm-fundamentals/00107-learning-routes/README.md)
passed the learning comparison on both orders. Keep Table 25 and
the full four-child control. Both old skills remained in practice.
Test uninterrupted new material before trusting selective learning
to preserve unused skills.

## Keep the periodic vote as a half-access control

**28 December 2026.** [F108](llm-fundamentals/00108-every-vote/README.md)
found that unconditional votes favored old stories and hurt the
incoming stream. Even a shared schedule chosen with future answers
missed the spelling margin starting from Recent's final probabilities.
Revisit timing with greater flexibility or a signal specific to
each visit. Evaluate damage to the new skill alongside recovery.

## Measure what competes with a stored skill

**28 December 2026.** [C60](column/00060-early-admission/README.md)
found faster admission at the same capacity but little evidence of
faster useful performance. Keep Merit every 32 trials as the reference.
Test whether a minimum amount of evidence to win helps, with storage
and replacement unchanged. Reconsider the interval if the gain extends
to actual answers on fresh streams.

## Use activity groups when a common rhythm obscures a weak input

**28 December 2026.** [C61](column/00061-noisy-links/README.md)
found 60 clear cases where decoys displaced useful inputs under
pooled ranking and the adjusted list recovered all four useful
senders. Every predictor answered and errors fell at equal checks.
Keep Raw for comparison. It won live with hidden targets and with
complete signal loss. Test longer observation noise before extending
this choice to settings without a clean practice interval.

## Keep ordinary voting in the four-slot discovery task

**28 December 2026.** [C62](column/00062-vote-age/README.md)
repaired the temporary errors that motivated a 64-trial waiting
period. Credited transfer rose on all four previous histories,
then fell on both fresh ones. The cost came from late first wins.
Pause this direction until a task justifies paying for fewer
reversals at the expense of early discovery.

## Keep corrected wiring when noise lasts until separation

**28 December 2026.** [C63](column/00063-noisy-practice/README.md)
extended noise through 384 without changing the wiring. Adjusted
still beat Raw in every visible setting on live and final tests.
Keep measuring the hidden control because shared activity carries
useful information there. Investigate whether the pair check policy
can recover displaced leaders before spending more checks.

## Keep counting prior checks as the reference

**28 December 2026.** [C64](column/00064-waiting-pairs/README.md)
found lower aggregate errors when challenging by time since the
last check, including on fresh seeds. Three individual seeds had
more live errors and displaced leaders were more common. Keep
both schedules for comparison. A single extra check repaired
none of the three earlier losses from C63.

## Use previous activity as a control for current grouping

**28 December 2026.** [C65](column/00065-parity-links/README.md)
found all XOR pairs under persistent rhythms with either rule.
Lag kept none without the rhythm. A partner can influence the
current grouping even when the candidate and its copy abstain.
Keep that control when testing conditional association. Use
independent copies to check the effect of duplicate votes.

## Keep unrestricted competition for independent XOR when memory permits

**28 December 2026.** [C66](column/00066-single-partner/README.md)
recovered pairs faster when both were shortlisted, but 22/32
lists lacked at least one input. Open used the same number of
pair checks and made 528 versus 2,788 final errors with greater
memory and CPU cost. Test reversible selection before relying on
a hard cutoff for weak signals.

## Stop changing the challenger schedule

**28 December 2026.** [C67](column/00067-demoted-pairs/README.md)
found a local switch stayed on after past noise and failed to
respond immediately to any of 67 losses. Wait still had the best
pooled result after long noise. Keep Count as the reference and
focus on access to the right inputs.

## Prefer cumulative rewiring on stationary independent XOR

**28 December 2026.** [C68](column/00068-reopen-links/README.md)
revises the C66 recommendation. Retaining six pairs after discovery
beat both permanent and unrestricted competition on both cohorts
at two calls per scene. Costs include a full initial bank and sender
counts through 512. Test protecting a leader against eviction and
check whether that delays adaptation on a changed rule.

## Separate protection of stationary rules from adaptation

**28 December 2026.** [C69](column/00069-supported-pairs/README.md)
prevented seven evictions, with no threats on either fresh layout.
Unconditional protection tied on the final static test. Limit the
claim to these stationary data. After a change, even the better
schedule lacked the required pair on 47 of 64 lists. Test how to
discard obsolete evidence.

## Keep pair votes when a clean change invalidates a rule

**28 December 2026.** [C70](column/00070-rule-reset/README.md)
identified more chances to revise as the largest source of recovery.
Resetting sender counts added four solutions. Clearing votes alone
drove out stale forecasts but also useful answers. Keep Senders as
the reference for a clean change. Test later returns and the cost
of accidental alarms separately.

## Preserve the identity of a useful connection

**28 December 2026.** [C71](column/00071-pair-recall/README.md)
found that restoring a saved pair helped immediately. Restoring
the addresses with an empty ballot after the same test caught up
by 32 scenes. Check whether the early lead requires the original
computation and what happens with a different rule on return.

## Start the XOR bank with six pairs

**28 December 2026.** [C72](column/00072-six-from-start/README.md)
preserved all final solved sets with at least 94.36% less sampled
learner storage. The price was 299 early mistakes. Keep measuring
all individual senders and revising the list. The test used clean
feedback, 24 inputs and a supplied clock.

## Preserve originals during a long absence

**28 December 2026.** [F109](llm-fundamentals/00109-long-absence/README.md)
showed loss on the original predictors even when we fixed the
choice to the old winner. Conditional competition at every
step was insufficient. Separate which versions are available
to answer from which copies need to learn.

## Test directing practice to one copy

**28 December 2026.** [F110](llm-fundamentals/00110-one-challenger/README.md)
retained the new story gain with a single challenger but missed
one retention target. Test one actual learner after 64 decisions
and check how much evidence to require for a change of winner.

## Restore the old rule on a verified return

**28 December 2026.** [C73](column/00073-borrowed-votes/README.md)
showed that a wrong high-confidence ballot could prevent later
learning even when the inputs were right. Relearning from empty
caught up to the correct ballot by 32 scenes. Keep checking before
reentry. The evidence against automatic restoration on novel rules
was concentrated in four cases.

## Use learned messages to test composition

**28 December 2026.** [C74](column/00074-frozen-messages/README.md)
recovered the intended upper pairs and confirmed their influence by
changing only the messages. The upper cells practiced every joint
pattern. Hold out combinations and count alternate valid rules
before interpreting failures. Charge for both layers.

## Keep a sign per entry for clean returns

**28 December 2026.** [C75](column/00075-one-vote/README.md)
matched every full recall prediction on intact returns. Even low
confidence in a wrong vote could invalidate a later protection test.
Separate evidence about this encounter from the old rule's guesses.

## Give credit to every route consistent with the evidence

**28 December 2026.** [C76](column/00076-held-messages/README.md)
established that the unseen half could distinguish two routes
that were equally good on every familiar input. Count both as
valid on familiar cases. Report transfer separately and check if
the alternative can be used without retraining.

## Use remembered guesses without counting them as observations

**28 December 2026.** [C77](column/00077-remembered-guesses/README.md)
preserved the early advantage when the original rule returned.
Replacing each guess on first observation recovered faster after a
one-entry change. Reserve this recommendation for clean feedback.
Only the forced wrong-sign test exposed an eviction difference.

## Prefer informative disagreements when both solutions already exist

**28 December 2026.** [C78](column/00078-first-disagreement/README.md)
showed that one reliable disagreement can settle a tie between
two stored readers. Confirm when a single false displacement is
expensive. Ordinary updates caught up after four disagreements.
Updating both readers repeatedly let the older one erase the
choice even though neither changed its predictions.

## Track both observation and update budgets for simultaneous learning

**28 December 2026.** [C79](column/00079-concurrent-messages/README.md)
solved 32 paths when both layers trained from scene one, but
only 19 at equal updates. Every error at the earlier frozen
test came from missing inputs. Keep staged training as a cost
control and try allocating updates using local readiness.

## Use local readiness for stationary, fully supervised rules

**28 December 2026.** [C80](column/00080-local-readiness/README.md)
reached stable paths earlier on every layout. Moving stop times
to another layout failed even with matching aggregate resources.
Count the extra reads and mistakes from starting earlier. The next
test should change a rule and withhold the lower correctness bit.

## Test access before adding another story learner

**28 December 2026.** [F111](llm-fundamentals/00111-one-learner/README.md)
showed that a single learner after 64 decisions improved the new
test against continued four-way competition. Most led early but
lost its advantage over Least in one order. Compare the preselected
two-bit hurdle on development and new text. Keep the supply of a
start time explicit.

## Use the full mixture as a retention reference

**28 December 2026.** [F112](llm-fundamentals/00112-guarded-access/README.md)
missed both fresh retention limits with the planned two-bit
hurdle. Updating two forecast weights after each character
bounds regret against the chosen original by one bit per
excerpt. This protected both orders and all challengers.
Test earlier commitment with measured costs on fresh passages.
The bound concerns serving and says nothing about training.

## Measure the internal messages when teaching from output errors

**28 December 2026.** [C81](column/00081-reader-feedback/README.md)
matched direct supervision through every update on one changed
sender with reliable learned readers. Three errors can mimic
one and leave every output correct after the wrong repair. Score
both levels and test abstention under simultaneous changes.

## Distinguish restart errors from training errors

**28 December 2026.** [C82](column/00082-ambiguous-feedback/README.md)
recovered every one of 192 changed senders by skipping ambiguous
reports. Blind withholding at matched counts failed on adjacent
senders but matched Relay on opposite ones after the same restart
rule. Keep these controls separate. This relies on exact initial
readers, reliable reports and at most two faults on a four-cycle.

## Count every source of supervision

**28 December 2026.** [C83](column/00083-learning-from-anchors/README.md)
learned all lower rules using one direct anchor per component
of a pretrained reader graph. Moving the same anchors together
left half the network idle. Use this where direct lower feedback
is scarce. Counting all reports and live errors favors Direct.

## Test which copy should learn after a detected change

**28 December 2026.** [F113](llm-fundamentals/00113-protect-return/README.md)
detected all four changes using only frozen winners. The periodic
control kept identical snapshots. Keeping one protected ordinary
stories but did not prevent losing the exchanged spelling on
return. Change update assignment while holding access fixed.

## Keep both forecasts through brief reversals

**28 December 2026.** [F114](llm-fundamentals/00114-early-commitment/README.md)
saved work but violated the old-skill limit. The first 32
characters often favored the reader dropped later. Test agreement
with that evidence against waiting for a similar duration.

## Credit common sign choices on a learned component

**28 December 2026.** [C84](column/00084-relative-messages/README.md)
learned 32 relative rules from one-bit changes. Four of eight
components ended up with every sign reversed, yet all upper
forecasts were correct. Keep sign calibration separate from
finding the rules. Test earlier agreement and multiple changes
before relying on a running estimate of the target.

## Fit uncertain changes without propagating a wrong toggle

**28 December 2026.** [C85](column/00085-transition-votes/README.md)
showed how a 4.4% change error can spoil nearly half the
accumulated labels. Prefer direct transition evidence when
multiple changes are likely. Keep early sign agreement and
accumulation for clean single changes. Test abstaining when
the two readers disagree.

## Test reuse after a tie in accuracy and cost

**28 December 2026.** [C86](column/00086-shared-pairs/README.md)
learned all 48 upper rules using request counts to share eight
senders per layout. A different solution on 8602 used just as
few. Both were correct everywhere. Credit both and compare
transfer to new combinations. Keep a direct four-input control
because it made fewer live errors at half the total lookups.

## Withhold ambiguous changes but keep checking

**28 December 2026.** [C87](column/00087-agreeing-readers/README.md)
improved performance on every multi-flip layout during practice.
At two flips, errors raising every candidate's cost equally
prevented readiness despite exact recovery. Keep agreement
when several inputs change. Measure a rule against alternatives
before freezing and count false stops separately.

## Credit transfer to either grouping and track missing alternatives

**28 December 2026.** [C88](column/00088-transfer-pairs/README.md)
reduced error on unseen rows from 24.12% to 17.76% after eight
reports. Protect both solutions when the cost is justified.
A perfect practice fit can still hide a missing representation.
Test a third pairing by reusing frozen computations.

## Require evidence for both inputs and their rule before freezing

**28 December 2026.** [C89](column/00089-margin-stop/README.md)
stopped 188 cells correctly, despite errors on many of their
lessons. Preserve the two margins as a comparison. Do not
interpret stopping as fixing a wrong leader. Both new four-flip
layouts failed transfer. Test the other table already present.

## Keep a trained winner as the retention comparison

**28 December 2026.** [F115](llm-fundamentals/00115-wake-parent/README.md)
kept both recent spellings and beat skipping on return. One
learner continuing throughout the change still did better on
ordinary stories. Test whether sharing through a small interface
can keep more of that improvement. Include unfamiliar changes
where the previous specialists may miss the signal.

## Check both parts of the passage before dropping a reader

**28 December 2026.** [F116](llm-fundamentals/00116-prefix-agreement/README.md)
met the retention and computation tests in both orders. Use
prefix agreement as the two-reader cost reference. Keep full
mixing when a worst-case loss bound matters. The CPU timing
sample does not measure GPU training speed.

## Separate the choice of a grouping from merging its senders

**28 December 2026.** [C90](column/00090-hidden-logic/README.md)
found the only viable grouping each time discovery succeeded.
Private copies with the same grouping matched every answer.
Keep Direct as the baseline. It solved one more task and made
fewer live errors. Test how much discovery time to allow
before spending the remaining scenes learning the rules.

## Keep alternative solutions available as inputs to one another

**28 December 2026.** [C91](column/00091-crossed-pairs/README.md)
reused frozen readers on overlapping messages. All 70 new
messages worked. Error fell even against the same number of
calls on the old connections. We supplied a parity-specific
rule. Test how to resolve ambiguity among the new forecasts
before trying to discover the wiring itself.

## Count how many corrections persist

**28 December 2026.** [C92](column/00092-ranked-stop/README.md)
made six successful replacements but the control caught up on
five. Keep both as baselines and inspect where the second check
goes. Three remaining failures got only one accepted check
between them on their top pair in the last 256 scenes.

## Use the fourth informative change as the discovery threshold

**28 December 2026.** [C93](column/00093-ready-pairs/README.md)
found all inputs and beat every reassignment of the same
stopping times. Keep Direct as the stronger reference.
All five missing keys occurred while sender practice was
still running. Test whether unique rules can unlock earlier
output practice.

## Distinguish uncertainty about the answer from missing information

**28 December 2026.** [C94](column/00094-asking-once/README.md)
used agreement to pick one more observation. On representable
tasks error fell from 3.53% at random to 0.64%. When every
available route lacked information, it rose from 36.04% to
38.64%. Try requesting another signal if all routes conflict.

## Direct the second check toward an overlooked pair

**28 December 2026.** [C95](column/00095-second-check/README.md)
froze 224/224 correct rules. Keep testing the leader too.
The gain over the old schedule persisted at equal cost.
Three new layouts supplied the fresh transfer gain. Test
whether these rules can reopen locally when inputs change.

## Vary the input before judging a proposed connection

**28 December 2026.** [C96](column/00096-unfamiliar-messages/README.md)
discovered the C91 wiring from unlabeled signals alone. At
32 scenes every independent case passed but 156 walks still
lacked enough information. Compare by distinct observations
as well as elapsed time. Introduce novel distractors before
assuming novelty alone is useful.

## Share practice through two readings when a reversible map is available

**28 December 2026.** [F117](llm-fundamentals/00117-shared-spelling/README.md)
recovered the exchange in all four streams. Despite raw
forgetting, the mapped and unmapped readings exchanged roles
and improved both final spellings against two learning bodies.
Keep full mixing. Faster commitment exceeded 0.01 twice.
Test unfamiliar changes before treating this as a general
choice of how much capacity to preserve.

## Check the winning loss even when the winner stays the same

**28 December 2026.** [F118](llm-fundamentals/00118-frozen-alarms/README.md)
found opposite failures of winning identity and winning loss
on two exchanges. Test either alarm when the original forecasts
are already available. Use a separate measure of retention. All
onsets used overlapping stories and both signals missed a return.

## A useful interface can leave a second problem unsolved

**28 December 2026.** [F120](llm-fundamentals/00120-map-residual/README.md)
caught all 16 partial repairs by comparing loss after mapping
with earlier ordinary loss. A fixed allowance tied. The
partial map itself saved 1.06 bits per character on untouched
passages. Test keeping it while allocating further practice.

## Test whether disjoint wires can produce the same message

**28 December 2026.** [C97](column/00097-distracting-wires/README.md)
showed that a distractor could cancel in the old answer yet
change the next task. Requiring a second derivation recovered
every eligible pair on independent scenes. Try a distracting
task that has two valid derivations of its own.

## Ask neighbors before reopening when two readers fail

**28 December 2026.** [C98](column/00098-reopen-practice/README.md)
found no benefit for one change per cycle. With two opposite
changes, checking two other reports prevented 153 false starts.
Test whether a saved rule can return on evidence, and charge
for the reports. Three simultaneous errors remain ambiguous.

## Separate the benefit of an extra signal from the cost of waiting

**28 December 2026.** [C99](column/00099-borrowed-pair/README.md)
borrowed one bit after all routes contradicted practice. Early
access was stronger. Random borrowing and a redundant bit also
helped, but less. Keep both controls. A useful next step is
learning to identify crossing signals without supplied addresses.

## Keep one local memory for returns and score the next practice

**28 December 2026.** [C100](column/00100-rule-return/README.md)
cut live errors from 14,422 to 466 on returns. Queries on
demand preserved C98's alarms at far lower communication cost
with synchronous replies. On fresh rules only one comparison
of four passed. Evaluate future checks on subsequent live
errors as well as incorrect restorations.

## Keep direct readers with independent starts as a control

**28 December 2026.** [C101](column/00101-unique-rule/README.md)
closed C93's gaps and beat all rotations of the same waits.
Readers using raw inputs and starting locally made zero final
test errors and fewer live mistakes on every layout. Keep
this control in the next comparison. Allow unresolved ties
more time before freezing.

## Check task ownership when two circuits can each reconstruct a signal

**28 December 2026.** [C102](column/00102-rival-messages/README.md)
recovered 960/960 on independent scenes with dual support and
old-answer validation. Keep the cost of validation visible.
Declining more ambiguous connections could worsen prediction
even as precision improved. Require both measures on walks.

## Compare across practice budgets before choosing a stopping point

**28 December 2026.** [C103](column/00103-wait-for-evidence/README.md)
erased the known deadline error. The only fresh sender needing
the extension would have guessed right. Local made fewer live
mistakes everywhere. The frozen advantage at 640 failed to
repeat. Keep Direct and measure how much time is lost when
one reader delays the whole group.

## Separate surprise from who should get practice

**28 December 2026.** [F121](llm-fundamentals/00121-teach-residual/README.md)
found that a fixed surprise threshold sent 27 or 28 further
ordinary updates to a reversal specialist, enough for losses
of 0.119–0.155 bits per character. Winner sent none. Keep
competition as the first control on real writing styles.
This result supplied the split and used a sharp exception.

## Keep practice timing open on returning rules

**28 December 2026.** [C104](column/00104-fixed-start/README.md)
retained most of C100's observed timing penalty at either
starting pair. The sign reversed on a fresh walk with the
same layouts. Do not choose a fixed delay from this result.
Retest timing decisions on independent walks.

## Compare a permanent pair with deciding when to split

**28 December 2026.** [F122](llm-fundamentals/00122-natural-practice/README.md)
separated ordinary writing styles nearly as well as knowing
the true labels. Single predicted the returning stories more
cheaply and slightly better. Winner also passed and needs
no reference distribution for practice assignments. Test
whether a temporary snapshot can recognize when to join and
measure which groups need to become private.

## Require evidence that a silent reader could have responded

**28 December 2026.** [C105](column/00105-visible-changes/README.md)
accepted only trustworthy silent lessons with four context
bits per sender. Direct prediction still led on live and
held errors. Price the last observation per context before
removing the supplied grouping.

## Check the same signals more frequently before changing thresholds

**28 December 2026.** [F123](llm-fundamentals/00123-notice-style/README.md)
caught both Early mixtures on rising loss and missed both Late
ones. The temporary copy comparison missed all four despite
additional forecasts. Compare checks after every passage while
keeping backup creation every 64. Include a new permutation
and unchanged controls.

## Keep the first connection provisional on mixed streams

**28 December 2026.** [C106](column/00106-distinct-witnesses/README.md)
confirmed the walk result at 32 and showed why it works
when inputs change one at a time. When inputs could change
together, every mistaken commitment happened at eight scenes.
Test a fresh confirmation block against an equal delay and
a simple minimum wait. Preserve the separate test of benefit
to prediction.

## Keep acquisition speed in the cost of a smaller branch

**28 December 2026.** [F124](llm-fundamentals/00124-private-style/README.md)
kept Shakespeare loss nearly flat on return in all seven
groups. Feedforward alone finished within 0.03 of Full but
lagged by 0.037 on live Shakespeare in GS. Keep live criteria
and test the smallest additions while letting each pair
decide which copy learns.

## Test reuse before spending more to resolve rare ties

**28 December 2026.** [C107](column/00107-context-bits/README.md)
solved 371 of 384 readers versus 344 comparing adjacent
observations at matched cost. Full records tied the fresh
forecasts and Direct solved 383. Price the memory explicitly.
Try transferring the detectors to unfamiliar combinations
before adding a second teacher for the remaining ambiguities.

## Update the statistic at every observation and copy less often

**28 December 2026.** [F125](llm-fundamentals/00125-rolling-loss/README.md)
closed the timing gap in F123 with no additional monitoring
forecasts. Keep the 64-passage backup schedule and rolling
loss as the reference on language. Stress gradual changes
and first exposure before treating it as a general solution.

## Test partial snapshots with moving shared weights

**28 December 2026.** [F126](llm-fundamentals/00126-choose-style/README.md)
passed both prior orders with private feedforward layers plus
embeddings and final normalization, or plus attention at one
depth. Try the smallest passing group and the one with the
smallest worst gap under F125's rolling promotion. Count
memory before as well as after a split.

## Reconsider the explanation after collecting evidence

**28 December 2026.** [C108](column/00108-provisional-wires/README.md)
lost 70 right connections even when the exact same wires
still worked. The first supporting pair could fail while
others remained. Recompute support before declining. Compare
with even deadlines and include changes after the deadline.

## Resolve ties separately from missing signals

**28 December 2026.** [C109](column/00109-recombine-detectors/README.md)
found 1,092 failures due to perfect ties and 168 tasks
without a correct candidate. Shuffled tables solved only
424 versus 7,956 intact at equal search cost. Ask for a
distinguishing example before retraining the lower layer.
Keep Scratch as a check because it won by 64 reports.

## Test repeated surprises on gradual change

**28 December 2026.** [F127](llm-fundamentals/00127-gradual-style/README.md)
missed both arrivals when ordinary practice was interleaved
more gradually. By the time 22 of 32 examples came from
Shakespeare, 109 of the reference 256 did too. Check
individual unusual passages before paying for another pair.

## Distinguish a question that breaks a tie from an audit

**28 December 2026.** [C110](column/00110-request-examples/README.md)
kept 8,971 exact functions with just 2,350 extra answers.
Contradictions among all leaders revealed 136 of the 168
impossible tasks at opening. Disagreement never exposes
the first contradiction. Price a fallback to raw pairs
when all existing candidates make mistakes.

## Include readers who have never seen the new style

**28 December 2026.** [F128](llm-fundamentals/00128-first-shakespeare/README.md)
learned Shakespeare on two new starts and held it after 4,124
stories. Keep these as a separate first-contact check. The two
seeds still saw identical passages and order. Change the order
and test unrelated ordinary material as well.

## Separate storage savings from saved predictions

**28 December 2026.** [F129](llm-fundamentals/00129-compact-split/README.md)
succeeded with partial backups of a moving model. Interface
saved 29.4% in training after the split but came within
0.00101 of failing on live Shakespeare. Keep full promotion
as the reference on more difficult streams.

## Require both parts of two difficult passages

**28 December 2026.** [F130](llm-fundamentals/00130-rare-passages/README.md)
found two unusual passages in the first 32 of both gradual
streams. A single one appeared too soon on all 14 traces.
Try Twice unchanged with real promotion, keeping selection
data separate from new initializations and fresh stories.

## Count the history needed to change inputs

**28 December 2026.** [C111](column/00111-request-input/README.md)
cut held errors from 4,146 to 1,486 by requesting raw
experience for tasks with no perfect candidate. Starting
the next reader empty instead cost 6,298 errors. Test
shorter memories before treating these rare switches
as cheap. Only three fresh layouts triggered.

## Let either copy become the new specialist

**28 December 2026.** [F131](llm-fundamentals/00131-twice/README.md)
confirmed live learning after the second difficult passage.
The backup took the new style on both gradual arrivals.
Keep identity free and treat the ten successes as evidence
on shared materials. Vary both order and ordinary texts.

## Separate acquisition from recalling previous training

**28 December 2026.** [F132](llm-fundamentals/00132-first-gradual/README.md)
passed on first exposure. The backup inherited only one
Shakespeare update and went on to learn the new material.
Keep the arrival schedule as a possible confound. Check
new timing and different ordinary texts together.

## Keep elapsed time and exposure as distinct checks

**28 December 2026.** [F133](llm-fundamentals/00133-quiet-stories/README.md)
detected eight of twelve gradual streams by 128 passages and
all twelve by the seventh new example. None of the twelve
matched controls fired. Keep the four timing failures and
test actual learning on every schedule before recommending
a new deadline.

## Choose questions using the records still available

**28 December 2026.** [C112](column/00112-recent-history/README.md)
fixed the request times and number of answers. Given
the first 21 records, asking questions from its own
uncertainty solved 207 tasks versus 159 using the
full reader's questions. Keep adaptive questions in
the next comparison. No evidence to favor one end of
the history across both question policies.

## Retain the always-trained learner as a transfer control

**28 December 2026.** [F119](llm-fundamentals/00119-own-progress/README.md)
detected eight changes from progress against the last copy.
Near-perfect separation protected spelling, yet the ordinary
control on r/s did better by more than the allowed margin.
Keep an explicit transfer test and report the price of
inviting earlier readers separately.

## Carry forward shared attention as the smaller baseline

**28 December 2026.** [F134](llm-fundamentals/00134-partial-twice/README.md)
passed both story-only starts with both partial pairs.
Interface used less storage and its two copies exchanged
roles between seeds. Compare it to full copies on identical
new schedules. Count both forecasts after activation.

## Separate infrequent use from loss of value

**28 December 2026.** [F135](llm-fundamentals/00135-live-arrivals/README.md)
kept Shakespeare in twelve gradual arrivals, four outside
the time limit. Neither the identity of the backup nor a
low recent update share tells us which reader to discard.
The Shakespeare specialist took just 5–15 of the last 4,124
updates. Omitting it on the final Shakespeare test would
have cost 0.669–0.724 bits per character. Measure selective
access before considering removal.

## Keep rare returns visible in the decision

**28 December 2026.** [F136](llm-fundamentals/00136-wake-style/README.md)
saved about 30% of cached forecasts with little excess
loss by letting either reader stop early. Immediate choice
also passed. Omitting the inactive reader throughout would
look acceptable at one Shakespeare passage per 32 but cost
around 0.7 bits per character on the rare style. Score
both separately and count prefix work.

## Separate starting a second forecast from stopping one

**28 December 2026.** [F137](llm-fundamentals/00137-rouse/README.md)
started the second reader on high prefix loss alone.
All twelve pairs passed. Blind invitation at the same cost
lost about 0.31 bits per character on Shakespeare. Compare
early release on the same inputs before choosing a rule.

## Keep the two-prefix decision as the cost baseline

**28 December 2026.** [F138](llm-fundamentals/00138-invite-release/README.md)
tested selective invitation followed by agreement on all
twelve final pairs. It saved 38.60% of cached forecasts.
Both prefixes and immediate choice also passed at 37.50%.
The cheaper combination lost too much on two Shakespeare
tests. Measure time on a stream with unannounced returns
before choosing between the passing rules.

## Keep both readers available for the first return

**28 December 2026.** [F139](llm-fundamentals/00139-sparse-return/README.md)
found the quiet reader better on 95 of 96 first Shakespeare
continuations, including 77 of 78 after no new updates.
Keep mixing as the quality reference. Both cheaper policies
failed the first-return criterion on seed 2702. The two
missed invitations accounted for Invite's failure. The next
32 characters were difficult in both cases. Reconsider a
cheaper policy if a second opportunity to call the reader
preserves the first return on fresh streams at a measured
time saving after paying for catch-up.

## Use a second check when the first return matters

**28 December 2026.** [F140](llm-fundamentals/00140-second-chance/README.md)
met the first-return margin on both seeds and cut mixed CPU
forecast time by 49.82% against always mixing. Keep Second
as the reference for protecting rare returns. Keep Invite
for judging average loss and time. Its single check avoided
2,976 late calls on ordinary stories and had lower mixed loss.
All four first improvements came on one seed. Reconsider the
second check if an earlier invitation at the same expected
budget preserves both seeds with less cost on stories.

## Separate first access from reopening competition

**28 December 2026.** [F141](llm-fundamentals/00141-reopen/README.md)
kept F140’s Second as the only rule passing both seeds on
natural passages. Keep continuous Error as the comparison
for changes inside passages. It reduced loss in both directions
on joined text, though the story reader stayed inactive on 23
of 96 reverse changes. Do not adopt the calibrated entropy rule
based on four early warnings. It delayed 19 first calls.
Reconsider continuous access if revised starting shares on
reentry can preserve ordinary first use and recovery together.
[Replay decision](#confirm-the-reentry-rule-on-new-material-before-adopting)

## Confirm the reentry rule on new material before adopting

**28 December 2026.** [F142](llm-fundamentals/00142-reentry/README.md)
addresses [the earlier reentry decision](#separate-first-access-from-reopening-competition).
A 90% incumbent share passed retrospective checks on both seeds.
Keep Second as the reference until fresh streams and measured
time support a change. Count genuine reentries by direction.
The 96 switches toward Shakespeare contained just six that
needed a previously released challenger.

## Qualify the setup before autonomous research

**28 December 2026.** [V450](visual-motor-agent/00450-paired-vision/README.md)
read every command but lost the cursor in every shifted pair.
[V451](visual-motor-agent/00451-paired-vision-tuning/README.md)
repaired that failure on matched inputs. Use [lab prerequisites](LAB.md#before-spending-the-budget)
on each distribution before interpreting downstream changes.
Recheck the actual checkpoint, groups and readout when any
interface changes. A failed setup calls for a separate diagnosis.

## Separate readable visual messages from learned wiring

**28 December 2026.** [C113](column/00113-patch-logic/README.md)
showed that two small cells can communicate enough for visual XOR.
All controls with the correct endpoints eventually solved the task.
Retain the linear sender as a baseline. Test changing the requested pair
before adding planes. Reconsider a more complex sender if restricted
or noisy inputs separate the two approaches.

## Use the hierarchy where the measured context warrants it

**28 December 2026.** [F143](llm-fundamentals/00143-crossed/README.md)
reduced RTX 4090 update time at 16,384 and 32,768 bytes. At the
training shape it took 44% longer. Keep Dense as the short-context
speed reference and Tree as a long-context cost control. Use Cross
to study reduced parameters and long access. Revisit a short-context
default only after matched end-to-end timings improve. Confirm precise
retrieval before using the hierarchy for rare-event recall.

## Capture both readers for longer story training

**29 December 2026.** [F144](llm-fundamentals/00144-graph/README.md)
passed input, rate, causality and displacement checks. Use matched
graphs on both arms. Only Cross saved at least 10% at the training
shape. Recheck on real batches and count data staging. Keep wall
time and equal data as separate comparisons.

## Do not infer a pooling failure from a failed exact reader

**29 December 2026.** [F145](llm-fundamentals/00145-rare-cue/README.md)
missed the acquisition gate for choosing the first of two digits.
Keep order as a separate task. Only compare isolated retrieval where
the same dense baseline can learn it.

## Score the route as well as its answer

**29 December 2026.** [C114](column/00114-cue-endpoints/README.md)
achieved perfect restricted side performance with only half the
individual addresses right on one start. Test the unrestricted list and
swap requests on identical images before freezing a selector for reuse.

## Separate late acquisition from loss of information

**29 December 2026.** The weak [F147](llm-fundamentals/00147-typed-cue/README.md)
16-copy reader was improving near the endpoint. Test matched additional
practice and a cue curriculum before changing memory architecture.

## Keep the full choice set during visual practice

**29 December 2026.** [C115](column/00115-all-endpoints/README.md)
restored every missing address on the weaker start with matched
candidate costs. Reuse this selector for the third reader. Reconsider
if candidate costs grow too large or new visual families fail.

## Protect visual routing while learning a new relation

**29 December 2026.** In [C116](column/00116-recursive-reuse/README.md)
the frozen route worked early on both starts. A fitted selector updated
from the beginning collapsed on one. Use frozen rollout as a control
when testing delayed release, and require adaptation before recommending
a permanent freeze.

## Test a fivefold rate reduction on the matched story fits

**29 December 2026.** [F148](llm-fundamentals/00148-rate-check/README.md)
showed deterioration on both captured and eager high-rate fits. Lower
rates passed both modes within 0.00134 bits/byte. Retain graph replay.
Require fresh long checks before drawing conclusions about quality.

## Reassign the high-rate control budget to stable fits

**29 December 2026.** Both Dense and Cross failed to retain early
learning through 100k steps in [F146](llm-fundamentals/00146-story-depth/README.md).
The high-rate controls would compare against an unstable reference.
Keep the negative result. Requalify the same four controls at the
lower schedule in F149, contingent on both primary starts.

## Check continuity at every update

**29 December 2026.** [C117](column/00117-release-selector/README.md)
matched every final answer after delaying selector learning but lost
routes for 7 to 12 updates on every start. Keep continuous route
retention and final answer accuracy as separate criteria.

## Keep thinning as a way to teach distant copying

**29 December 2026.** [F150](llm-fundamentals/00150-thin-cue/README.md)
solved three distances on two starts. Always measure a singleton
before single-cue practice. Require matched cue counts before
attributing the gain to presentation order.

## Use a slow moving selector as a control

**29 December 2026.** In [C118](column/00118-selector-rate/README.md)
a tenfold lower rate after the freeze eliminated all temporary losses.
Keep the same four starts for a paired change-of-meaning test. Test
old and new addresses separately before recommending the schedule.

## Do not use the lower-rate fits as name readers

**29 December 2026.** [F149](llm-fundamentals/00149-story-rate/README.md)
failed the first-pair rule, so we skipped the second start and extra
controls. Replace the F152 prerequisite before its pilot and lower
the untried 8,192-byte schedule to match F154. Require a healthy
reference in every quality claim.

## Qualify per-head normalization as a fallback

**29 December 2026.** [F151](llm-fundamentals/00151-qk-scale/README.md)
cleared both rescue criteria. Normalization adds 33–35% to update
cost on this short run. If F154 is unstable, carry it forward at
0.0003, at both lengths. Require long training before recommending it.

## Keep an explicit visual remapping control

**29 December 2026.** [C119](column/00119-selector-swap/README.md)
ruled out both selector learning rates as reliable adaptation methods.
Restart worked late at the cost of disrupting untouched routes. Keep
the permutation control and remove knowledge of the change time.

## Separate immediate transfer from final recall

**29 December 2026.** [F155](llm-fundamentals/00155-cue-order/README.md)
favored descending practice for early transfer across starts. A common
480-step suffix erased that gap. There is no demonstrated need for a
particular order at the larger budget. Prioritize names in real stories.

## Preserve the name inputs, withhold scores from unstable readers

**29 December 2026.** [F152](llm-fundamentals/00152-story-name/README.md)
was blocked before the pilot by F154 Dense failing at 30k. Require a
separate registration for normalized attention. Keep the same 544 stories.

## Stop searching for a smaller common step

**29 December 2026.** [F154](llm-fundamentals/00154-story-small-rate/README.md)
rescued Cross on one start but Dense failed earlier than in F149.
Retain it as a learned example. For the direct comparison normalize
queries and keys in both models. Keep the original F149 rate so
the matched 2,048-byte comparison changes one mechanism.

## Separate readiness to change a map from readiness to answer

**29 December 2026.** [C120](column/00120-selector-online/README.md)
recovered every hidden permutation after a median four answers.
Guessing early disrupted untouched addresses. Even so, remaining
permutations unanimously established a different answer in 90 of
the 818 errors. Keep both costs visible and challenge noiselessness.

## Distinguish first acquisition from staying correct

**29 December 2026.** In [C121](column/00121-selector-noise/README.md)
both restarting elimination and keeping a distribution over maps
found every noisy change by 24. Only 214 of 1,104 stayed correct
from then with restart versus all with the posterior rule. Use
interval-level recovery and temporary disruptions on future streams.

## Prefer pooling alone over grouping plus pooling for the next text test

**29 December 2026.** [F156](llm-fundamentals/00156-story-normalized/README.md)
found the smaller grouped reader slower and less accurate even when
restored to full attention. The pooled reader with full channels led
Dense on both starts. Test its cost and quality at native 8,192.
Keep the poor continuity of both sampled primaries visible.

## Keep name interventions alongside natural byte loss

**29 December 2026.** [F158](llm-fundamentals/00158-normalized-name/README.md)
found strong original-name accuracy and chance balanced accuracy
in the same models. Test paired alternatives and strengthen the
positive control before making claims about memory.

## Separate history compression from channel grouping

**29 December 2026.** [F159](llm-fundamentals/00159-normalized-cost/README.md)
found 1.50× the throughput from pooling at 8k. Grouping projections
slowed this configuration. Measure full channels with pooled history
at equal exposure in F161 and reserve the separate F159 timings for
speed comparisons.

## Check native losses on the original class axis

**29 December 2026.** [F157](llm-fundamentals/00157-story-normalized-long/README.md)
failed a strided FP32 log-softmax check. Keep original thresholds,
compare the training layout to an independent FP64 calculation for
every target, and log the strided error separately. Apply the same
independent readout to F161. Keep equal exposure, time and quality
as separate comparisons.

## Keep erasure and unrelated replacements together

**29 December 2026.** [F160](llm-fundamentals/00160-summary-content/README.md)
found that zeroing summaries cost more than replacing them with a
different story on every start. Measure the matching effect explicitly
and reserve claims about facts for a paired intervention.

## Report ordinary loss beside sparse retrieval

**29 December 2026.** [F162](llm-fundamentals/00162-name-landmarks/README.md)
retained nearly the full count of paired names at 256–511 bytes
while validation got much worse. Require a separate loss budget and
matched position count. Include the longer 640+ test even when it
cannot serve as the positive control.

## Check whether fixed keys retain the cue directly

**29 December 2026.** [F163](llm-fundamentals/00163-prefix-keys/README.md)
showed that reserving the first four bytes frequently retained a full
name by construction. Report all registered counts and the overlap
split. Keep the latter descriptive.

## Keep ordinary loss in the decision when varying sparse layers

**29 December 2026.** [F164](llm-fundamentals/00164-sparse-layers/README.md)
retained the medium name count under every layer pattern, including
those with severe validation damage. Require training with the new
visibility rule before making claims about sparse architecture limits.

## Keep full projections in the next efficient text model

**29 December 2026.** [F161](llm-fundamentals/00161-tree-long/README.md)
led Dense on both 8k starts. [F159](llm-fundamentals/00159-normalized-cost/README.md)
isolated the speed advantage of pooled history. Grouping channels
was slower and reduced accuracy in the present implementation.
Keep full channels for the next recall test. Revisit grouping if a
different implementation wins full-update timing without losing
quality. A byte loss lead alone does not qualify a memory mechanism.

## Separate channel scaling from context compression

**29 December 2026.** [F165](llm-fundamentals/00165-channel-cost/README.md)
confirmed both ways of crossing accelerate wide full-attention steps.
Use normal attention for channel tests. Keep a fixed pairing control
since it had the best throughput. Treat structural reach, parameter
count, observed training speed and predictive quality separately.

## Separate a connectivity benefit from an advantage over Dense

**29 December 2026.** [F166](llm-fundamentals/00166-channel-stories/README.md)
found that changing partners beat the identical-weight Fixed
control at both widths, yet all grouped readers missed the Dense
quality tolerance. Check smaller dense readers and elapsed time
before selecting a design from the raw update speed.

## Keep an ordinary smaller reader in the speed comparison

**29 December 2026.** [F167](llm-fundamentals/00167-channel-budget/README.md)
found that narrower Dense won at similar parameter count
and at similar elapsed time. Retain Dense 512 and 1,024 on the
4090 for short 512-byte training. Reconsider if grouping beats
one at matched cost or preserves a useful skill it loses.

## Keep the paired recall margin even when the totals look close

**29 December 2026.** [F168](llm-fundamentals/00168-channel-names/README.md)
found just two fewer successes on each start for Cycle at
2,048, but 24 disagreements on the first. Treat recall as
inconclusive. Require a new prespecified set of stories before
claiming the ten-point margin.

## Use Cycle256 as the next grouped control

**29 December 2026.** [F169](llm-fundamentals/00169-channel-groups/README.md)
found that spending weights on more neighbors per stage
beat Butterfly at equal width and parameter count on both starts.
Favor this grouped control at 2,048. Keep compact Dense for efficient
training. Revisit the schedule if more starts reproduce a clear
difference at 1,024.

## Keep novel spellings as a separate generalization check

**29 December 2026.** [F170](llm-fundamentals/00170-channel-transfer/README.md)
found that Fixed could track 211 familiar names and only
141 invented names on one start. Even the smaller Dense did well
on both. Retain the unfamiliar-name check. Seek confirmation on
new prefixes and spellings before generalizing the rankings.

## Time the cache and the prefix as separate operations

**29 December 2026.** [F171](llm-fundamentals/00171-channel-latency/README.md)
found a 2.76× cached speedup at fixed width, different from
the 3.89× training ratio. Keep the fixed-size cache check alongside
a narrower baseline. Remeasure for another batch or prefix size.

## Keep compact Dense as the default for short TinyStories training

**29 December 2026.** [F172](llm-fundamentals/00172-channel-neighbors/README.md)
found that Dense 768 trained in about 135 seconds, compared
with 226–227 for Cycle256, and won all 16 paired cached timings.
The grouped reader used fewer weights. Revisit the default if a
new layout beats the smaller reader at similar loss and passes
the name interventions or solves a demonstrated memory constraint.

## Match the training clock for decisions about speed

**29 December 2026.** [F173](llm-fundamentals/00173-channel-clock/README.md)
reversed the F166 ranking at the same width on both starts. Use
Cycle for 2,048-wide training under this 743-second budget when
fresh bytes are plentiful. Keep Dense for a fixed 20k-update
budget. Keep the compact choice open at equal time. Compare
synchronized seconds and exposure separately and record when the
learning rate decays. Revisit after a compact equal-time control
or a change of data, context, hardware or task.

## Include a coverage ceiling and retain skipped siblings in the next test

**29 December 2026.** [F174](llm-fundamentals/00174-search-routes/README.md)
found widely distributed attention. The ten-point gain from
a named-cue test exceeded the best available coverage gain.
Keep the failed margin. Revisit selection budget if a larger
budget recovers more useful output at measured cost.

## Preserve disjoint summaries as the default frozen search baseline

**29 December 2026.** [F175](llm-fundamentals/00175-search-reader/README.md)
found that dropping the skipped regions gave 44–57% error under
search. Retaining them lowered it to about 18%. Require a matched
recency control and measure the late positions. Reopen dropping
summaries if a trained reader can compensate at lower cost.

## Keep the first-layer search and target layer two

**29 December 2026.** [F176](llm-fundamentals/00176-search-layers/README.md)
found that repairing layer two recovered half the gap to full
attention. Grouping layer one by byte removed exact access and
degraded predictions. Revisit first-layer grouping if it preserves
temporal detail and exact leaves.

## Keep contiguous subdivisions as a control for clustering

**29 December 2026.** [F177](llm-fundamentals/00177-search-groups/README.md)
found no consistent advantage from training key centers over
keeping eight adjacent groups. Revisit learning when it improves
error on both starts and on actual text at equal read budgets.

## Keep capture and evaluation separate

**29 December 2026.** [F178](llm-fundamentals/00178-attention-replay/README.md)
reproduced full attention on a new CPU-only path. Reuse the
capture to screen competing selectors. Confirm downstream predictions
before changing full readers. Recapture if the weights, normalization,
input history or positional transform change.

## Advance 32-byte route sharing to a whole-model comparison

**29 December 2026.** [F179](llm-fundamentals/00179-attention-sharing/README.md)
passed the output error threshold at 32 bytes with fresh scores.
Treat this as a screening result. Drop it if the assembled model
loses ordinary prediction, recall or speed.

## Retain time groups when testing query-directed search

**29 December 2026.** [F180](llm-fundamentals/00180-search-tiled/README.md)
helped all passages with more groups in skipped regions. Match
their number in recency controls. Sharing the search was fast
relative to the per-byte prototype. Full remained faster at 8K.

## Preserve native Full as a speed and memory control

**29 December 2026.** [F181](llm-fundamentals/00181-search-speed/README.md)
found a narrow speed crossover at 32K. Quality was measured at
8K and missed the target. Require a joint comparison at a supported
length before replacing the reader.

## Keep expansion possible when budgeting attention

**29 December 2026.** [F182](llm-fundamentals/00182-attention-budget/README.md)
recovered dense attention by keeping all underlying keys and
values. Replacing leaves permanently requires a separate storage
test, especially for [rare visual changes](LONG_CONTEXT.md#still-scenes-and-rare-changes).

## Keep a strong fixed allocation in budget tests

**29 December 2026.** [F183](llm-fundamentals/00183-attention-allocate/README.md)
did not justify adaptive splitting of a fixed budget across
four heads. Keep varying the total effort by question open as
a [different decision](ATTENTION_BUDGETS.md).

## Require a competent dense reader on swapped remote records

**29 December 2026.** [F184](llm-fundamentals/00184-search-bind/README.md)
failed before any sparse intervention. Changing the question
rarely changed the predicted answer. Check local binding before
blaming remote access.

## Use two fully qualified readers for access tests

**29 December 2026.** [F185](llm-fundamentals/00185-search-shift/README.md)
passed the association gates in both one-byte runs. Delay two
also passed on one start. Preserve the input hook and avoid
generalizing these results to natural language.

## Measure the limit of reopening the last read

**29 December 2026.** [F186](llm-fundamentals/00186-search-lookup/README.md)
showed that restoring the exact final query recovered all groups
on one start and only 71/96 on another. Do not equate exactness on
one fixed history with exactness through earlier layers.

## Retain causal suffix recomputation as a recovery control

**29 December 2026.** [F187](llm-fundamentals/00187-search-suffix/README.md)
cleared the recall gate at 32 positions. Account for the initial
sparse pass. A high-confidence answer was insufficient to exclude
errors or establish trustworthy stopping.

## Carry exceptional keys into a language transfer test

**29 December 2026.** [F188](llm-fundamentals/00188-search-exception/README.md)
passed all association gates without marker labels or dense
fallback. Charge the work of detecting exceptions and keep
random and time splits as controls.

## Keep exception retention as a quality control

**29 December 2026.** [F189](llm-fundamentals/00189-search-transfer/README.md)
transferred the F188 result to ordinary text. Keep the
implementation as a reference for lossy aggregation. Full
remains the latency and quality baseline.

## Separate memory reconstruction from a shared language

**29 December 2026.** [F190](llm-fundamentals/00190-latent-message/README.md)
recovered most of the ordered representation from one vector.
Keep the sender fixed and test another recipient on different
material before claiming reusable messages.

## Charge the message in bits before calling it compact

**29 December 2026.** [F191](llm-fundamentals/00191-latent-recipient/README.md)
let a new supervised recipient read the message. Keep the sender
and recipients frozen and measure both after a real storage round trip.

## Test content reuse separately from storage size

**29 December 2026.** [F192](llm-fundamentals/00192-latent-bits/README.md)
packed contextual states. The smaller payload alone says little
about whether one component of the message has a stable use.

## Require every direct pairing to qualify

**29 December 2026.** [F193](llm-fundamentals/00193-latent-edits/README.md)
stopped before scoring edits. A pooled pass hid a failed source
pair. Declare a replacement and validate it independently of report scores.

## Keep the two failed pairings as diagnostic cases

**29 December 2026.** [F194](llm-fundamentals/00194-latent-pair/README.md)
found the replacement failed on the other noun. Stop substituting
phrases. Compare direct source, restored states and message decoders
before evaluating arithmetic on the message.

## Use the medium gap for paired memory

**29 December 2026.** [F195](llm-fundamentals/00195-tree-recall/README.md)
found a working Dense control at 256–511 bytes. Keep 640+ descriptive until a stronger full reader qualifies.

## Repeat the reference before blaming graph capture

**29 December 2026.** [F196](llm-fundamentals/00196-branch-cost/README.md)
stopped when even the Dense control failed one-step equivalence. Keep that threshold in F199.

## Keep the phrase editing test deferred

**29 December 2026.** [F197](llm-fundamentals/00197-summary-readout/README.md)
rescued big cat. with a replacement probe. Both failed on restored new dog. Direct probes worked before compression.

## Measure order and actual reader utility separately

**29 December 2026.** [F198](llm-fundamentals/00198-summary-recursive/README.md)
passed relative order checks while losing all intact 64-byte groups. Retain child messages or raw history until retrieval is tested.

## Use deterministic reference and replay for the TinyStories comparison

**29 December 2026.** [F199](llm-fundamentals/00199-branch-replay/README.md)
found ordinary eager repeats differed by up to 3.80% in one update. Deterministic eager and graph checks matched exactly.

## Carry every 8K pilot to the original schedule

**29 December 2026.** [F201](llm-fundamentals/00201-branch-pilot/README.md)
qualified all five designs. Carry matched moments and count the pilot in the full training cost.

## Keep the rare overlap cases in the visual study

**29 December 2026.** [V486](visual-motor-agent/00486-cursor-memory/README.md) found a failure that the previous vision benchmark missed. Retain the hard cases. Separate the effect of compression from the effect of the learned input path.

## Count memory slots and actual bytes separately

**29 December 2026.** [V487](visual-motor-agent/00487-cursor-patches/README.md) passed the six-slot test. Full sequences fit within the padded byte budget too. Always count masks, addresses, unpadded lengths and the full reference.

## Charge attention maintenance at its actual time

**29 December 2026.** [F203](llm-fundamentals/00203-attention-idle/README.md)
used identical read counts and the same total refinement work. Idle scheduling freed foreground work, but chronology alone gave better late answers.

## Check which adaptive reads are affordable before fitting a selector

**29 December 2026.** [F206](llm-fundamentals/00206-attention-credit/README.md)
spent the same amount as Time8, but even the best upgrade per four questions lost overall. Include the decision probe in the price.

## Keep chronological grouping for delayed merges

**29 December 2026.** [F207](llm-fundamentals/00207-attention-content/README.md)
found no gain in pooled error from repeated widest-coordinate splits. Revisit if tail protection becomes the priority.

## Use median ranking only with a known duration difference

**29 December 2026.** [V488](visual-motor-agent/00488-cursor-flash/README.md) preserved all mazes with isolated flashes and failed on longer ones. An isolated real event could be lost too. Keep originals until the reader is known.

## Keep interval width as a control for attention allocation

**29 December 2026.** [F208](llm-fundamentals/00208-attention-menu/README.md)
found that width alone after beam search reduced replay error 2.90% and 2.80% at the Time8 allowance. Require a separate gain over this control before crediting additional cues.

## Keep the larger time baseline for projected summaries

**29 December 2026.** [F209](llm-fundamentals/00209-attention-moments/README.md)
found that Moment2 beat Time16 but lost to Time32 and Time128. Charge both index maintenance and reading when adding covariance statistics.

## Separate sparse training, sparse inference and explicit retries

**29 December 2026.** [F212](llm-fundamentals/00212-prompt-retry/README.md)
recovered changed names on frozen Dense models when a caller supplied the time of the request. Keeping all keys makes an exact read possible but earlier approximate states remain.

## Continue the exact layer comparison

**29 December 2026.** [F213](llm-fundamentals/00213-branch-bridge/README.md)
qualified the matched pair and Local4 on the original 6k F201 workload. Continue each with optimizer state intact.

## Retain the calibrated width-only rule as a comparator

**29 December 2026.** [F211](llm-fundamentals/00211-menu-transfer/README.md)
found a small benefit for the per-head allocation. The extra key signal did not improve on it reliably and the proposed generic rule lost on both starts.

## Separate old content from the number of votes it represents

**29 December 2026.** [F215](llm-fundamentals/00215-remote-votes/README.md)
found large gains from each ingredient in frozen readers. Future experiments that change the amount of memory should account for normalization and evaluate full text as well as targeted questions.

## Keep exact-read demonstrations at several positions

**29 December 2026.** [F217](llm-fundamentals/00217-prompt-shift/README.md)
found a strong apparent Local rescue near the opening disappeared after adding a prefix. Test the same gap at multiple positions, and include the routine reader without a request.

## Count what a late read consumes

**29 December 2026.** [V489](visual-motor-agent/00489-cursor-index/README.md) recovered both flash and action exactly. Count metadata and lookup bytes separately. A lower average lookup cost can come from avoiding a few expensive reads.

## Use count-weighted age bands as a fast frozen control

**29 December 2026.** [F220](llm-fundamentals/00220-fold-votes/README.md)
favored the nearer blocks over uniform resolution. Measure real wall time and exact recall separately. This evidence uses whole 8K prompts on frozen F157 weights.

## Keep late placement and a local alternative in attention tests

**29 December 2026.** [F224](llm-fundamentals/00224-last-retry/README.md)
reversed the early benefit of a full final-layer request. Always compare the same gap after a real prefix, limit the read as a control, and measure the cost of the correct spelling. Do not assume that more available keys will help.

## Keep duplicate summaries separate

**29 December 2026.** Keep the [existing position-based grouping](ATTENTION_BUDGETS.md#when-a-phrase-occurs-twice).
Repeated summaries can retain independent locations, children and votes.
Defer deduplication. The visual patch dictionary remains a separate storage result.

## Keep separate loss and access criteria for context models

**29 December 2026.** [F202](llm-fundamentals/00202-branch-long/README.md)
trained faster and predicted ordinary bytes better with the Key hierarchy. Its two starts fell far short of the full reader on medium gaps. Compare against a matched random survivor to identify whether the selection rule itself helps. Verify answer access independently at an early and a later placement.

## Check an information-destroying control before interpreting cost gains

**29 December 2026.** [F226](llm-fundamentals/00226-bridge-blend/README.md)
showed lower far spelling costs even when the full reader saw the opposite earlier spelling. Require both preferences to follow the old mention, plus a correct cost check. The tested fixed probability mixtures failed to preserve local skill and recover distant cues together.

## Keep the trained exact window and test beyond it

**29 December 2026.** [F214](llm-fundamentals/00214-bridge-long/README.md)
passed the primary medium check at lower ordinary loss and higher training speed than Dense. Most of the medium result survived removing remote summaries. Recheck any proposed long-memory gain at distances beyond every exact layer and on a later prompt.

## Preserve completed records in the proposed memory tree

**29 December 2026.** In the [append-only design](LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader),
keep a summary unchanged once written. New parents retain links to
their children. This lets us ask whether a later reader can use the
same evidence. Revisiting the storage policy would require checking
old details, order and retrieval after any rewrite. The design is
under discussion.

## Measure name recall outside individually represented history

**29 December 2026.** [F228](llm-fundamentals/00228-fold-scatter/README.md)
found 122 of 128 medium pairs with both compressed readers on each start. The last layer could still see every medium first name in its exact window. Use the far cases and report which names remain unpooled when testing access to compressed history.

## Keep the live cache separate from archived detail

**29 December 2026.** [F232](llm-fundamentals/00232-forest-stream/README.md)
showed a bounded live cache can reproduce the recent-first parallel predictions. Preserve the option to follow a branch all the way to its original leaves. Account for the extra archive, including the cost to write and read it. A smaller active set alone does not establish smaller total storage.

## Aim additional archive reads at the last layer first

**29 December 2026.** [F233](llm-fundamentals/00233-fold-depth/README.md)
recovered nearly all of the distant-name deficit by replacing the last attention operation while average text loss got slightly worse. Keep a separate ordinary-text guard and retain the earlier-layer control when generalizing beyond this reader.

## Keep ordinary text and counterfactual recall as separate gates

**29 December 2026.** [F231](llm-fundamentals/00231-fold-tune/README.md)
showed that a short adaptation could beat continued Dense on average loss and miss every long-gap retrieval target. Require both metrics at the same checkpoint. Check training throughput independently from prompt throughput.

## Prefer opening individual means to whole branches for a targeted read

**29 December 2026.** [F236](llm-fundamentals/00236-forest-paths/README.md)
found 109 and 110 far pairs against 87 and 88 at equal cost with displaced addresses. Keep the fixed recent cover as the initial state, then follow especially relevant means. Test four paths before budgeting for 32.

## Keep a full-prompt baseline for selective attention

**29 December 2026.** [F240](llm-fundamentals/00240-path-prefill/README.md)
verified last-layer path selection at every byte, including archive construction and gathers. Compare to an optimized Dense baseline at matching precision and report peak memory. Do not transfer a forward-only timing to training.

## Require the earlier detail to be pooled when testing descent

**29 December 2026.** [F242](llm-fundamentals/00242-path-transfer/README.md)
found large gains over two controls on new 800–1,279 byte gaps. Check the legal entries at every scoring position and count initial group sizes. An average across mostly direct reads can conceal a failure of search.

## Continue the affordable tree and reopen detail at inference

**29 December 2026.** [F245](llm-fundamentals/00245-path-combined/README.md)
recovered 124 and 131 spelling pairs relative to trained Recent, losing none. The same deployed reader cleared the ordinary text threshold. Keep the no-search reader as an ablation and match Dense training when comparing adapted readers.

## Benchmark the same incremental kernel on Dense and tree reads

**29 December 2026.** [F247](llm-fundamentals/00247-path-stream/README.md)
cut the Dense baseline from 3,102 to 203 microseconds per byte on one 3090 with a common page reduction. The updated estimate for searchable Key4 is 1.15× matched Dense at 8K. Treat F232 as specific to its original implementation.

## Use trained BF16 Key4 for the next 8K comparisons

**29 December 2026.** [F248](llm-fundamentals/00248-path-deploy/README.md)
cleared ordinary prediction, difficult spelling, throughput and memory goals with one captured implementation. Keep trained Recent as the cheaper control, continued Flash Dense as reference and the 8K limit explicit.

## Allow both children to win the next round

**29 December 2026.** [F250](llm-fundamentals/00250-path-order/README.md)
found that reranking with a wide first round beat the reversed order on both starts at a fixed budget. At eightfold width about 32 initial groups were ever opened. Check whether later rounds can be confined to these groups.

[F253](llm-fundamentals/00253-path-descend/README.md) confirmed this
on the development pairs. Keep all unsplit siblings of those choices
eligible. Restricting eligibility to the most recent children missed
the matching-cost limit.

## Separate selecting an address from testing its contribution

**29 December 2026.** [F251](llm-fundamentals/00251-path-hit/README.md)
retained the original four choices and varied which selected parents could reveal their children. The subset touching the earlier spelling was sufficient for almost all recovered pairs. Preserve second and later answer queries when tracing an entire spelling.

## Keep the values associated with the selected keys

**29 December 2026.** [F255](llm-fundamentals/00255-path-values/README.md)
showed that replacing child values with the parent mean discarded over half the gain from search. Keep the association intact when compressing the archive.

## Keep one value difference per sibling pair for a streaming trial

**29 December 2026.** [F256](llm-fundamentals/00256-path-detail/README.md)
preserved all 512 paired decisions with 13.28% of archived value bytes. Try this in the actual online cache with exact keys. Measure end-to-end time and bytes. Keep uncompressed Key4 as the reference.

## Use subwords for the next text model

**29 December 2026 · User preference.** Use a subword tokenizer to
test learned summaries on the units common in text LLMs. Retain
[F248](llm-fundamentals/00248-path-deploy/README.md) as a byte-level
reference. Recheck token distances and vocabulary costs before
attributing any change to the tree. The [summary format](LEARNED_SUMMARIES.md#from-subwords-to-summary-vectors)
and vocabulary sizes remain open.

## Keep contextual averages and test the hard channel separately

**29 December 2026.** [F259](llm-fundamentals/00259-subword-slots/README.md)
showed no material gain from learned requests on eight-ID reconstruction. Keep Mean in the next level comparison. Require intervention evidence before interpreting distinct hard symbols.

## Keep a direct learning signal to hard symbols

**29 December 2026.** [F262](llm-fundamentals/00262-subword-bits/README.md)
avoided the original collapse with three different updates. Keep the direct table gradient with the mild usage penalty for the rate comparison. Check whole spans and transmitted IDs, since usage alone can mislead.

## Change the retrieval objective after the language-start test

**29 December 2026.** [F261](llm-fundamentals/00261-subword-prior/README.md)
repeated the name-order shortcut in both continuous arms. Test role-relevant predictive keys against order prediction. Count the information supplied by any synthetic environment.

## Separate predictive search from stored detail

**29 December 2026.** [F265](llm-fundamentals/00265-subword-consequence/README.md)
kept every original vector fixed. Predicting who would return an object was sufficient to retrieve paraphrases. Keep a matched future control and require natural transfer before claiming that an analogous relation emerges in stories.

## Keep contextual averaging as a control

**29 December 2026.** [F263](llm-fundamentals/00263-subword-recursion/README.md)
found that a learned reader of contextual half-means retained more exact passages than request outputs at equal size. Always include free expansion, whole-span counts and physical bytes.

## Count independent choices within a slot

**29 December 2026.** [F264](llm-fundamentals/00264-subword-rate/README.md)
reached useful short-span reconstruction with two slots by selecting four row indices per slot. Always report the number of choices as well as the number of slots.

## Separate forecast agreement from exact prediction

**30 December 2026.** [F271](llm-fundamentals/00271-subword-roles/README.md)
found matching predicted consequences could identify an event despite errors in the generated return. Include distractors that change a single role. A post hoc full gallery exposed a failure that a reversal alone can miss.

## Test forecast and search independently

**30 December 2026.** [F273](llm-fundamentals/00273-subword-future/README.md)
beat the temporal controls without improving related-word search. Keep centered variance as well as rank and usage to identify almost constant keys.

## Require vocabulary checks for a readable tree

**30 December 2026.** [F292](llm-fundamentals/00292-subword-integrity/README.md)
A running-token score can hide complete loss of individually common words. Include an equal-type panel and report before-to-after changes on natural examples. Keep the score on ordinary running text as a separate measure.

## Recheck both halves of a stored-message interface

**30 December 2026.** [F284](llm-fundamentals/00284-subword-adapt/README.md)
An updated reader may fail on its old archive even as it becomes better at matching. Evaluate old and new messages with each reader, record the exact serialized bytes and compare to the originally frozen path.

## Keep a separate cross-context category test

**30 December 2026.** [F290](llm-fundamentals/00290-subword-neighbors/README.md)
A better key for finding a supplied synopsis can be worse at finding a related animal in another story. Include shifted training, neutral markers and a collision count. Score complete text separately.

## Test the whole path from a written detail to a changed answer

**30 December 2026.** [F293](llm-fundamentals/00293-subword-prefix/README.md)
A packet can change under each of 512 edits and still fail to move the answer in the desired direction even once. Score paired changes as well as average target loss.

## Include a previous writer in reader training

**30 December 2026.** [F289](llm-fundamentals/00289-subword-preserve/README.md)
When learning to search, write the current training examples twice. Have the live reader recover them from both the frozen and changing formats. Test backward compatibility on old writes. This worked across one change of objective.

## Judge nearby packets by what can be read from them

**30 December 2026.** [F303](llm-fundamentals/00303-subword-samepacket/README.md)
Search and text need separate measurements plus their joint result on every query. Hold the stored representation common to both uses. Compare against the same reader with uniform addresses.

## Compare dictionary coordinates before calling a symbol a word

**30 December 2026.** [F306](llm-fundamentals/00306-subword-symbols/README.md)
A learned product code can retain useful similarities even when most related examples share zero literal field IDs. Preserve identity and intervene on dictionary geometry separately.

## Include arbitrary symbols in the copy task

**30 December 2026.** [F314](llm-fundamentals/00314-subword-dose/README.md)
For the full two-vector recursive tree use four or eight replacements per 64 IDs as a reference. Keep the changed text as the target. Choose separately for copying and downstream use. Measure old bytes before accepting a new writer.

## Control category matching for simple word counts

**30 December 2026.** [F315](llm-fundamentals/00315-subword-countwords/README.md)
Compare supervised and unsupervised addresses with counts from the same offsets. Include neutral markers and changed relationships. Give the method an informed word position only as an explicitly privileged control.

## Practice the old interface during a change

**30 December 2026.** [F320](llm-fundamentals/00320-subword-tworeaders/README.md)
Keep a frozen writer available for training when earlier messages must remain readable. Measure archive and new data separately. Charge for the frozen model and the extra forward passes.

## Keep text reachable and measure the address

**30 December 2026.** [F323](llm-fundamentals/00323-subword-deploy/README.md)
A more reliable writer preserved most decisions once every older passage was opened. Search still failed the comparison with a recent suffix. Keep the original text when feasible and evaluate the index at a fixed total cost before increasing the size of the writer.

## Separate choosing an older passage from reading it

**30 December 2026.** [F325](llm-fundamentals/00325-subword-suffix/README.md)
The frozen reader used supplied cues well. A stricter similarity threshold still lost on names and ordinary prediction. Compare future selectors to recent text, simple anchors and full access.

## Keep literal symbol overlap as a small reference

**30 December 2026.** [F326](llm-fundamentals/00326-subword-lexicon/README.md)
Search can work with plain intersections of an 18-byte set. Compare against both a rotated fit and word co-occurrence. Keep the exact payload separate and break ties fractionally.

## Separate symbols from distances between symbols

**30 December 2026.** [F331](llm-fundamentals/00331-subword-neighborhood/README.md)
Both literal overlap and similarity between dictionary entries transferred across groups. Preserve these baselines when testing a learned tree. Check individual groups and noun replacement.

## Ask the reader which words to look up

**30 December 2026.** [F329](llm-fundamentals/00329-subword-recall/README.md)
Treat the next-token distribution from the suffix as a retrieval query. Keep the guaranteed-repeat test separate from unfiltered stories and price a second reader pass.

## Separate causal use of an ID from a dictionary definition

**30 December 2026.** [F330](llm-fundamentals/00330-subword-referent/README.md)
An ID can affect retrieval and transfer to new examples while still appearing in unrelated contexts. Use counterfactual insertion and frequency-matched deletion to measure both.

## Measure sibling forecasts separately from search

**30 December 2026.** [F327](llm-fundamentals/00327-subword-sibling/README.md)
Predicting a missing branch can work without learning an address that transfers to related words. Check old bytes even after a continuation with unchanged objectives.

## Use distributed readouts when interpreting symbols

**30 December 2026.** [F334](llm-fundamentals/00334-subword-signatures/README.md)
A few IDs transfer more reliably than one. Keep the full prototype, neutral text, frequency-matched deletion and labeled versus label-free distinctions.

## Price parent vectors before claiming efficient search

**30 December 2026.** [F336](llm-fundamentals/00336-subword-beam/README.md)
Grouping similar keys improves selective search on the frozen F331 bank. Full precision is possible without returning identical passages. Count internal memory, offline grouping, vector comparisons and payloads separately.

## Distinguish predictable neighbors from useful addresses

**30 December 2026.** [F332](llm-fundamentals/00332-subword-align/README.md)
Both tasks can improve over copying, yet the strongest forecast can be a worse search key. Check each on both word panels before combining.

## Preserve short details separately in deep trees

**30 December 2026.** [F324](llm-fundamentals/00324-subword-deepcopy/README.md)
Four short packets were substantially better than two or one. Their total is 4096 bytes versus 448 for the 256 original IDs. Use exact leaves as a practical reference.

## Use balanced grouping as a reference for larger searches

**30 December 2026.** [F339](llm-fundamentals/00339-subword-indexscale/README.md)
Keep the last comparisons against a full scan and chronological order. Price interior vectors, leaf access, payloads and any regrouping separately.

## Check the base rate of helpful retrieval

**30 December 2026.** [F333](llm-fundamentals/00333-subword-wordindex/README.md)
A selected-repetition advantage can vanish when scored on every target. Include the cost of disrupting recent context even when a remembered word is plausible.

## Reverse the question before claiming prediction

**30 December 2026.** [F344](llm-fundamentals/00344-subword-direction/README.md)
Give the exact same span and candidates to both requests. A predictor can find a matching topic and still have no reliable signal for what comes next.

## Keep a visible imitation control for masked prediction

**30 December 2026.** [F337](llm-fundamentals/00337-subword-mentor/README.md)
Imitating an association teacher on the visible passage yielded higher hidden-partner recognition than targeting that hidden partner. A shared topic can mimic prediction.

## Compare a larger number of shorter messages at fixed bytes

**30 December 2026.** [F343](llm-fundamentals/00343-subword-breadth/README.md)
Do not select by depth alone. Halving precision and saving both children raised mean token accuracy substantially. Check whole passages and give types equal weight.

## Measure search between background merges

**30 December 2026.** [F341](llm-fundamentals/00341-subword-forest/README.md)
A full power-of-two rebuild flatters an appendable system. Keep a reader open on the previous version and test the version with the most pending merges.

## Test the wrong child as well

**30 December 2026.** [F335](llm-fundamentals/00335-subword-multistep/README.md)
A large gain in similarity to the intended message can coincide with a larger gain in similarity to the wrong one. Score the margin and actual decoded output.

## Measure the transition itself before scaling a search bank

**30 December 2026.** [F342](llm-fundamentals/00342-subword-resume/README.md)
A single observed ID scored under every candidate identified most origins. Verify the window boundaries and test a missing stretch before inferring long-range retrieval.

## Separate identifying a word from discovering its category

**30 December 2026.** [F350](llm-fundamentals/00350-subword-grouping/README.md)
Keep the list of nouns fixed. Withhold categories from grouping and compare matched contexts to natural ones. A hierarchy over word profiles can expose several categories even when one symbol fails.

## Always remove the marker in natural word-group tests

**30 December 2026.** [F351](llm-fundamentals/00351-subword-origin/README.md)
Many occurrences from the same domain let simple counts reveal categories. A coherent tree of averaged natural responses alone does not demonstrate a learned lexicon.

## Require evidence before reading from a large tree

**30 December 2026.** [F352](llm-fundamentals/00352-subword-storybank/README.md)
found that the best of four retrieved passages can still be harmful among 6,144. Require an observed-prefix test against no insertion and check both source-present and source-missing cases. Report extra reader work separately from index comparisons.

## Use two prediction heads when order matters

**30 December 2026.** [F354](llm-fundamentals/00354-subword-relative/README.md)
raised independent recognition of the preceding and following passages to 86.93%. Report both independent decisions and one-to-one assignment separately. Include a displaced request and naturally separated pieces before claiming more than local fluency.

## Separate local continuity from longer event order

**30 December 2026.** [F359](llm-fundamentals/00359-subword-ordering/README.md)
found that the same model can solve 56.73% of complete four-piece orders with neighboring pieces and only 6.15% when 16 subwords are hidden between them. Include gaps and sentence openings, and separate student-only inference from training with a teacher.

## Check the search key even when every word survives

**30 December 2026.** [F364](llm-fundamentals/00364-subword-reencode/README.md)
found a 41-point change in exact-excerpt lookup just by re-encoding the recovered text. Preserve original addresses when possible. Test later queries independently of address reconstruction.

## Use exact passages behind a compact index for the next reader

**30 December 2026.** [F408](llm-fundamentals/00408-subword-payload/README.md)
found that a learned 96-byte record kept 45.65% of the gain from
the original text. A literal tail kept 85.66%. Lossless storage
averaged 76 bytes including offsets and dictionary.
[F414](llm-fundamentals/00414-subword-indexbits/README.md) reduced
the index by 74.30% with four-bit keys and summaries and kept the
prediction benefit on fixed banks. Begin there. Require a matched
time comparison with literal search and recent-only text before
adopting this for a stream.

## Separate the writer, search projection and reader tests

**30 December 2026.** [F388](llm-fundamentals/00388-subword-transferread/README.md)
showed that predicting a hidden neighbor improved the stored
representation for local ordering. [F332](llm-fundamentals/00332-subword-align/README.md)
lost related-word retrieval when adding that objective. Use separate
readouts and test a new reader. Test exact archive reads from fixed
bytes and retrieval against fixed keys after every format change.
[F411](llm-fundamentals/00411-subword-pairpractice/README.md)
divided practice over both frozen writers with the same number
of exercises. If keeping only one writer across these two updates,
prefer the first, as in [F403](llm-fundamentals/00403-subword-generations/README.md).

## Separate long inputs from distant recall

**30 December 2026.** [F431](llm-fundamentals/00431-recsa-distance/README.md)
shows why prefill speed and successful local answers inside long inputs are insufficient. Pair extra text before the story with the identical text between clue and answer. Preserve the unmarked case as a stress control for explicit requests to resume.

## Separate useful predictions from recovery of the original text

**30 December 2026.** [F440](llm-fundamentals/00440-subword-courier/README.md)
found that Predict alone gave slightly lower continuation costs. Joint gained roughly 30 percentage points on ordered source readback at a price of about .012 bits per target. Keep both variants until the application specifies which property is needed. Test raw full-context competence before making syntax claims.

## Measure the location and apparent distance of a retrieved group separately

**30 December 2026.** [F516](llm-fundamentals/00516-recsa-transferage/README.md)
gave the same reader the same earlier keys and values. It recovered zero
remote pairs at the true positions and 88 at a fixed apparent distance of
128. [F514](llm-fundamentals/00514-recsa-confirmage/README.md) recovered
297 when given the address. Keep this task-specific age as a control
while improving search. Revisit it when changing the reader, context,
position encoding or placement of the question. Charge each lookup
and check first choices across the full vocabulary.

## Check both names against every alternative

**30 December 2026.** [F521](llm-fundamentals/00521-recsa-trigger/README.md)
preserved 87 of 88 interrupted preferences with equal mixing but only 16 of 31 both-first successes. Require both criteria when deciding whether to keep a retrieval rule.

## Measure retrieval by the prediction it enables

**30 December 2026.** [F524](llm-fundamentals/00524-recsa-utility/README.md)
trained two identical scorers. Predicting the source favored 1,240 correct passages, against 1,232 when training on predictive utility. Utility improved balanced log loss by .002216 bits. Keep source hits as a separate diagnostic.

## Measure how much to trust retrieval separately from ranking

**30 December 2026.** [F527](llm-fundamentals/00527-recsa-assignment/README.md)
showed that a preferred record can stay the same while its appropriate weight varies. Keep constant and exchanged-weight controls. Use the 43-parameter linear rule as a cheap three-forecast baseline. Its two-forecast retention was inconclusive.

## Check causal prefix reuse at the deployed precision

**30 December 2026.** [F531](llm-fundamentals/00531-recsa-stream/README.md)
showed that different input lengths change BF16 projection rounding even before attention. Sharing only exact operations cut time by 14.12%. Measure drift and changed decisions on the faster approximate path.

## Separate permission to look up from permission to price

**30 December 2026.** [F537](llm-fundamentals/00537-recsa-selective/README.md)
found little benefit from prompt-only triage. Checking retrieved candidates first preserved 90.01% of the growing-bank benefit while reducing missing harms from 1,451 to 561. Check actual call rates on transfer even if average prediction holds.

## Calibrate the cutoff and test the ranking separately

**31 December 2026.** [F542](llm-fundamentals/00542-recsa-calibration/README.md)
found that changing search alone raised fixed calls by 42.87 percentage points. A past-only threshold restored the budget. The score transferred poorly even after calibration. Always include the raw key similarity at a comparable number of calls.

## Read visible costs from forecast states and time the complete lookup

**31 December 2026.** [F546](llm-fundamentals/00546-recsa-sharedprice/README.md)
cut reader time 50.91% and improved balanced savings by .000486 bits. The live Python search limited the total saving to 5.53%. Keep a separate cheaper copy head as a comparison.

## Repeat both the primary gain and the lightweight baseline

**31 December 2026.** [F549](llm-fundamentals/00549-recsa-repeatread/README.md)
replicated the advantage of using hidden states for both visible and future prices on both searches. Pointer remained useful but missed the required share of Three savings on both.

## Measure retrieval and reading together

**31 December 2026.** [F550](llm-fundamentals/00550-recsa-fastpost/README.md)
made identical RareKeys predictions much cheaper to serve in batches. Shared had taken only 1.039 times the total time of Pointer on F478 before compilation. Under the compiled lookup it took 1.52 times as long. Keep live lookup and reader timing separate and report both.

## Rebuild half keys only for the shortlist

**31 December 2026.** [F557](llm-fundamentals/00557-recsa-liverank/README.md)
preserved every Found comparison input with 24 MiB less storage per bank at 4.25% and 4.36% extra total time through Shared. Compare all stages when deciding which intermediate representations to retain.

## Charge only required frequency weights at query time

**31 December 2026.** [F562](llm-fundamentals/00562-recsa-livepost/README.md)
removed the full frequency refresh at every write while preserving all lexical rankings and scores. The query now refreshes at most 191 weights and uses private scratch.

## Separate serving cost from index construction

**31 December 2026.** [F565](llm-fundamentals/00565-recsa-mixcost/README.md)
preserved all F555 choices. Two half searches with one common comparison beat full lexical search in both savings and time. Even alone needed less time, storage and only the tree. The tree cost nearly eight seconds per bank to construct.

## Measure conditional reading after padding

**31 December 2026.** [F573](llm-fundamentals/00573-recsa-selectread/README.md)
found that a narrow Found lead did not reliably identify useful second reads. Selecting half used fewer padded rows than the fixed threshold despite more calls and did no better than random assignment within uncertainty. Keep Both for quality on this panel.

## Separate selective spending from the quality floor

**31 December 2026.** [F576](llm-fundamentals/00576-recsa-secondvalue/README.md)
found that the learned Visible and Address rules beat random assignment but neither met the 95% retention requirement for reading only half the second passages. Keep both for quality. The incremental benefit from the first passage’s visible fit remains uncertain.

## Positive one-passage trust cannot change the losing set

**31 December 2026.** [F580](llm-fundamentals/00580-recsa-firstprior/README.md)
confirmed a structural limit of likelihood updates. With fixed single-passage forecasts, mixture likelihood minus Recent is proportional to the positive initial weight. Test exact abstention or change the reader if harm frequency is the goal.

## Keep maximum surprise as a cheap return control

**31 December 2026.** [F582](llm-fundamentals/00582-recsa-changeprice/README.md)
found that a threshold on the largest recent local surprise retained 82.15% of Original at 20.37% of the intact calls. The learned rule kept 82.98% at 19.98%. The difference included zero and neither cleared the required 80% lower bound.

## Use cumulative surprise as a simple control on sentence returns

**31 December 2026.** [F586](llm-fundamentals/00586-recsa-period/README.md)
found that adding up 32 recent prediction costs retained 82.31% of Original’s source benefit after full stops. The learned rule kept 85.82%, with no clear advantage over the sum. The largest individual surprise retained 70.41%. Keep the sum as a control across both kinds of cut.

## Use two local surprise controls on returns

**31 December 2026.** [F584](llm-fundamentals/00584-recsa-transfergate/README.md)
met the 80% retention and 25% intact budget test with the learned trigger and also with a single peak or total surprise over the last 32 tokens. Compare with both before crediting a new detector.

## Distinguish a missing passage from a return after another story

**31 December 2026.** [F588](llm-fundamentals/00588-recsa-wholejoin/README.md)
left the story introduction immediately before the target on every trial. Detect kept 74.26% of Original’s net benefit, below 80%. Audit the recent prefix as well as the distant source and scored continuation.

## Score the task difficulty alongside the gain from memory

**31 December 2026.** [F589](llm-fundamentals/00589-recsa-topicjoin/README.md)
held 768 sources and targets fixed. Changing nearby text to a different story increased the benefit from .006568 to .043154 bits per token. Prediction still cost .4178 more. Report both costs and preserve same-story and cross-story controls.

## Check order before crediting integration

**31 December 2026.** [F590](llm-fundamentals/00590-memory-reader/README.md) Reverse either assignment, ask about both objects and split by clause order. Direct English got only 1/62 complete scenes in opposite order. Both records are supplied and names are scored as a pair.

## Check individual reads before blaming composition

**31 December 2026.** [F591](llm-fundamentals/00591-memory-bridge/README.md) Audit each record through a one-hop question. The original decoder recovered all 492 records, yet the joint adapter scored only 504/1,024 against 961 for English. One frozen reader, two objectives and one seed leave better interfaces open.

## Measure the reader and the search key separately

**31 December 2026.** [F592](llm-fundamentals/00592-memory-ground/README.md) Separate usable content from similarity. Both original and mapped vectors failed every reordered cosine comparison. The translation targets specify roles and words. The 37 positions equal compact text in length.

## Vary surface forms before trusting a memory interface

**31 December 2026.** [F593](llm-fundamentals/00593-memory-transfer/README.md) Check both directions, then separately rephrase each source. Comparing both alignments solved all 246 pure reordering pairs after lexical mapping. Neither alignment nor the product key transferred across all wording changes.

## Check what each slot selected before claiming discovery

**31 December 2026.** [F594](llm-fundamentals/00594-memory-objective/README.md) Keep substitution, order and reverse questions separate. Supervised lexical slots passed every paired lookup but only 24/128 reverse scenes. The positive control supplies the desired words and uses a fixed reader scaffold. Only one fit per objective.

## Compare stepwise recall against the same steps on the full record

**31 December 2026.** [F595](llm-fundamentals/00595-memory-reuse/README.md) Match reasoning calls. Two owner queries on original English solved 273 groups. The gain over compressed inputs was uncertain. Two intermediate calls, explicit roles and supplied records. No clear advantage over discrete storage.

## Discriminate retrieval from the direction of a relationship

**31 December 2026.** [F596](llm-fundamentals/00596-memory-covariance/README.md) A counting rule also solved 87/128 original scenes. The mean pairing gain missed 10 points in both primary tests. Two changing words per sentence and pretrained embeddings are strong priors. The product key cannot distinguish a common role reversal.

## Measure address stability across batches and check historical versions

**31 December 2026.** [F597](llm-fundamentals/00597-memory-index/README.md) A rule using the two changing words in each clause found every requested version. The consistent 96-bit projections found 86.84% and 51.51%. Fixed-width grammar, at most 5,880 written meanings per vocabulary. Logarithmic lookup only. No dense attention speed claim.

## Score the address and the answer together after reversing each mapping.

**31 December 2026.** [F598](llm-fundamentals/00598-memory-recall/README.md) Charge missed retrievals even if the answer is right. Literal clause keys found all records in both streams. Four IDs stored only the payload. Current cues were continuous and fixed templates supplied structure.

## Test the generated address on both versions of the same schedule

**31 December 2026.** [F599](llm-fundamentals/00599-memory-repair/README.md) Changing the address after reading the first record beat the most recent relevant record, even with all misses charged. Check each internal choice. Two inverted decisions can cancel. The grammar, timing and query sequence are fixed.

## Make the intermediate decision observable before trusting binary success

**31 December 2026.** [F600](llm-fundamentals/00600-memory-width/README.md) Trace both choices. Greedy vector matching without fitting the six coefficients gave 17,408/17,408 in a follow-up. F596 had already learned the slots. Two supplied records, a unique answer and a fixed 32-name readout. No benefit over the strongest unfitted route.

## Distinguish the reason for refusing an answer

**31 December 2026.** [F601](llm-fundamentals/00601-memory-insufficient/README.md) Count competing links locally. Always include a plain mean when the correct relation can be found by word overlap. Thresholds used labeled pilot cases. Each clause had only one possible person and the records were supplied.

## Test both sides of a transfer on the same words

**31 December 2026.** [F602](llm-fundamentals/00602-memory-transfer-roles/README.md) Use paired role reversals with identical word bags. A frozen writer can record ordered roles for later questions. A template rule solved all 128. Roles, wording and the event address were supplied. Each vocabulary used 24 recurring name pairs.

## Build the first usable context before training our own reasoning model

**31 December 2026.** Keep the interleaved transfer experiment first. Once we can comfortably
replay a memory lookup and inspect its evidence, the next major project is to
[train a small reasoning model from scratch](REUSABLE_PREDICTORS.md#a-small-reasoning-model-from-scratch).
Using the same context with frozen Qwen and a locally trained model will help us distinguish
retrieval failures from limits of the reader.

## Preserve the journal and remove the fixed question plan next

**31 December 2026.** [F603](llm-fundamentals/00603-memory-transfer-history/README.md) Swap the original owners while keeping the ending fixed. Follow the predicted name to the updated visit and verify every stamp. The activity, event schema and question program were supplied. Let frozen Qwen choose the next read from a natural question. Preserve the journal and compare with the scripted path, correct evidence and memory off.

## Check interpretation before changing the retrieval policy again

**31 December 2026.** [F604](llm-fundamentals/00604-memory-reader-choices/README.md) Measure stopping and interpretation separately. Qwen finished on the box color alone on 1,390 valid questions. The supplied evidence produced only 22/512 correct intermediate owners. Unknown was always right with no memory on adverse questions. Keep addresses fixed. Compare a sentence with labeled before and after fields. Swap values and order independently and check ambiguous questions.

## Check both witnesses explicitly before answering about an intermediate owner

**31 December 2026.** [F605](llm-fundamentals/00605-memory-role-display/README.md) Reverse the lines without changing the facts. Only 108/512 intermediate owners were right in both orders. Even a broken chain gave the original intermediate name 417 times. The city address was supplied. Let Qwen choose a time and a property from the question. Execute these choices explicitly and test unfamiliar combinations with independent paraphrases.

## Test the meaning of a request separately from the facts it retrieves

**1 January 2027.** [F606](llm-fundamentals/00606-memory-question-program/README.md) Give the executor the intended request as a control. It answered 24,528 of 24,576 valid cases with the right evidence. Every question about a location included the word “city”. Only 14 of 48 wordings worked across all items with examples. Ask the question about a miniature fictional history, then map the answer back to a request. Change the fictional facts and check new wording.

## Keep the fictional examples as a diagnostic for understanding requests

**1 January 2027.** [F607](llm-fundamentals/00607-memory-concrete-queries/README.md) Require agreement after changing both identities and record order, then count accepted mistakes. Four readings still agreed on 101 wrong requests. The gain over the rule was uncertain. Retrieve an earlier TinyStories passage from the returning fragment alone. Change one earlier name and demand the right evidence and answer in both versions.

## Count sources lost at each step of a bounded search

**1 January 2027.** [F608](llm-fundamentals/00608-memory-reading/README.md) Separate failure to reach a source from ranking and reading. In 126 cases a selected word matched, but newer postings crowded out the source. Supplying all three passages at once gave 72. Counting names gave 192 because each distractor contained a different option. Sample postings across time and reserve part of the same budget for term pairs. Let a short note compete to explain the returning text, then test answering from the note alone.

## Use note likelihood to decide which originals are worth checking

**1 January 2027.** [F609](llm-fundamentals/00609-memory-note-rank/README.md) When 95 true sources reached the shortlist, predicting from original text selected 94. The top four notes included 91. Supplied notes retained 166/192 wins, below the 90% target. Exact name counts matched the reader. The pair directory added only one net shortlist hit over spaced words. On different stories test whether a known book and a widening cue restore more of the context. Reopen four promising memories and follow a recovered name to its latest location.

## Keep earlier evidence and use notes to select rereads

**1 January 2027.** [F610](llm-fundamentals/00610-memory-pickup/README.md) Reopening four originals kept 339/345 of the full-list wins at 60.69% of ranking inputs. With the same per-question ceiling, reading in lexical order solved 327. The hint and candidate search both changed. The live command got 336/384 on stored history. Counting names matched the model. Writing and ranking with notes cost 10.11 times as many tokens as ranking originals over 384 queries. On fresh interruptions test whether asking for a longer cue or checking a fifth original near a close decision improves supported answers. Freeze each rule separately and match its extra requests and input cost against scheduled and random checks. Include absent and wrong books, paraphrases and convincing lexical decoys.

## Require the whole evidence path and distinguish incidental matches

**1 January 2027.** [F611](llm-fundamentals/00611-associative-memory/README.md) Measure complete retrieval separately from any hit and from answering. The [suite](MEMORY_EVAL.md) keeps the original NoLiMa host-line panel for reproduction. Use the isolated record with an identical prefix for length checks. The host word “been” produced all ten short hits. Revisit the placement if sentence style or a fixed early position becomes a shortcut.

## Keep a full scan as a reference for summary routing

**1 January 2027** · [F612](llm-fundamentals/00612-e5-retrieval/README.md) Freeze the E5-base-v2 vectors and preserve the same window boundaries and original addresses in both systems. Changing encoder and routing together would obscure the cost of pruning. Keep exact copying in the tests because E5 lost four bindings.

## Keep flat E5 as the small-archive reference and examine routing losses first

**1 January 2027** · [F613](llm-fundamentals/00613-e5-tree/README.md) The E5 similarity tree kept 345/392 flat LongMemEval wins at 38.8% of comparisons. Pruning removed a required source on 43 of the 47 lost wins. Time grouping kept 332. Both were slower than the scan on LongMemEval. At 4,096 records Group searched 7.5 times faster on a fixed index while losing one of two bridge cues. Recheck the quality threshold with ten branches before changing the record representation. The full MuSiQue set reached ranking on 1,481 Group questions but only 632 kept all evidence. Selection remains a separate question there.

## Use literal pairs as the reference for hierarchical summaries

**1 January 2027** · [F614](llm-fundamentals/00614-e5-pairs/README.md) The original bottom groups on LongMemEval contained 120,772 singletons and only 6,460 true pairs. Scanning them all cost nearly as much as full retrieval. Keep the windows and pair boundaries from this two-level run fixed when adding a level or training a summary model. The first test used more than half the flat comparisons. No learned summary limit was established.

## Fit four windows within E5 before testing direct passage summaries

**1 January 2027** · [F615](llm-fundamentals/00615-e5-short/README.md) Reduce each window to 120 WordPieces and overlap to eight. Keep exact source IDs. Four adjacent windows now cover 456 tokens. Remeasure both the scan and the pair baseline first because the window change affects access and cost. Use the same frozen E5 throughout.

## Separate the top-level representation from the search budget

**1 January 2027** · [F616](llm-fundamentals/00616-e5-direct/README.md) Direct E5 summaries of four windows kept 368/382 chronological and 377/392 similarity pair successes on LongMemEval with 42.3% fewer comparisons. The similarity result was 390/470 with 150,112 comparisons. The original 480-token scan got 392 with 133,692. The top scan is still linear. Use the verified F615 pairs and F616 group membership for a matched pooling control before attributing these results to direct encoding. Include the original scan when judging practical value.

## Start deeper similarity trees with the normalized mean

**1 January 2027** · [F617](llm-fundamentals/00617-e5-parents/README.md) With similarity grouping, LongMemEval complete retrieval was 391/470 for the normalized mean, 390 for direct E5 and 388 for the learned parent. The mean needs no direct encoding of the parent and kept 384/392 short pair wins. This is a simplicity choice. The small differences do not establish a reliable accuracy advantage. Reconsider if more levels or a retrieval objective change the evidence.

## Keep the three-level similarity mean as a reference

**1 January 2027** · [F618](llm-fundamentals/00618-e5-octets/README.md) Four levels found all LongMemEval evidence on 388/470 with 119,168 comparisons. Three levels got 391 with 150,117 and the original scan 392 with 133,692. The fourth level missed the target by two. All eight losses against three levels needed several sessions. Median cached lookup took .444 ms against .246 for the original scan. A surviving session alone can hide a lost best passage. Keep both measures. Revisit four levels if a wider first selection meets both targets. Require measured latency improvements for any speed claim.

## Keep the mean as the four-level reference

**1 January 2027** · [F619](llm-fundamentals/00619-e5-routing/README.md) On LongMemEval, averaging found all evidence on 388/470, learned weighting on 384, a Transformer on 379 and two learned vectors on 363 against 361 for two fixed vectors. All fit the work budget. No method met the target of 390. At a fixed 16-window capacity on 8,439 held-out SQuAD questions, the Transformer gained 548 over averaging at its second trained merge and lost 230 at the unseen third. On LongMemEval an unmerged window beat every merged top vector in 64/64 singleton cases for both Transformers. Keep per-depth retrieval, complete source recovery and score compatibility as separate checks. The unchanged endpoint was rarely a good match. The single-vector Transformer and averaging still succeeded on the same 46 questions in that subset. Test the trained lower merges under a fixed first selection before adopting a learned route.

## Separate score compatibility from vector collapse

**1 January 2027** · [F620](llm-fundamentals/00620-e5-geometry/README.md) F619’s single-vector Transformer retained higher effective rank than averaging within all 500 LongMemEval histories at merge three. Its top choice agreed with averaging on 42.4% of queries over complete groups. Matching cosine rose from .108 to .913 after centering. A common shift changes competition with raw passages but cannot explain new winners among fully merged groups. Keep the fixed first selection as the next controlled test. Defer a diversity penalty unless the same-depth controls expose a spread or rank deficit. Retain a separate check on incomplete groups. No remedy has been tested in this diagnostic.

## Keep averaging for conversation memory and test the final pair selection

**1 January 2027** · [F621](llm-fundamentals/00621-e5-repair/README.md) On LongMemEval, averaging kept all evidence on 388/470, the original Transformer on 379, the hybrid on 383, alignment on 377 and mixed-depth training on 380. All three changes improved held-out SQuAD retrieval but missed 390 on conversation memory. Mixed training cut lone-window wins from 64 to 2 of 64. Every method still got 46/58 on the supported subset. Seven of ten hybrid losses against averaging dropped at least one of the baseline’s best supporting passages when choosing pairs. Keep F621’s hybrid top and quartet choices. Replace only its final pair scores with normalized means. Trace the ten losses and five gains against averaging, then check all questions and held-out articles. Reconsider the reference once a candidate clears both retrieval targets at matched cost and survives confirmation on fresh histories. Keep the alignment result for article retrieval separate from the conversation recommendation.

## Keep mean scores as the conversation reference after the pair test

**1 January 2027** · [F622](llm-fundamentals/00622-e5-middle/README.md) Learned scores only in the middle recovered 387/470 LongMemEval questions against 388 for averaging and 383 for the hybrid. Mean pair scores recovered six of seven targeted misses but kept only two of the hybrid’s five gains. Both conversation intervals include zero. On held-out SQuAD, middle-only scoring got 7,821/8,439 against 7,703 for averaging and 7,888 for the hybrid. The hybrid's first two choices were identical to the new method on every request. Keep learned scoring available for article experiments. Require a complete evidence gain at matched cost and confirmation on fresh histories before changing the conversation default. With averaging, compare widening the first selection from 32 to 40 groups against widening the last selection from eight to 16 pairs. Both add up to 16 comparisons per request.

## Advance wider last-stage search to confirmation

**1 January 2027** · [F623](llm-fundamentals/00623-e5-budget/README.md) Opening 16 pairs reached 392/470 on LongMemEval. Opening 40 groups of eight reached 388 at the same 127,168 comparisons. The wider last selection gained 11 and lost seven against 388 for the narrower tree. Its paired interval includes zero. The wider search met the numeric target. Retain A as the reference until the new result holds on fresh histories. The linear top scan still blocks use in a growing archive.

## Keep immutable branches as an efficiency control and change how they are searched

**1 January 2027** · [F624](llm-fundamentals/00624-e5-growth/README.md) At 131,072 windows both online trees used 1,010 comparisons. Time retained 267/580 exact old hits and Near retained 199. Both missed 90% retention. The first block favored Time. On newer targets Near retained 28/146 and Time seven. At most 381/580 old hits were available across the two current paths. Compare pooled paths with a wider single path at equal work. Rotate target placement before recommending a layout. Keep the blocked adjacent-cue control as a warning about article identity.

## Retain the masked merger for further article tests only

**1 January 2027** · [F625](llm-fundamentals/00625-e5-latent/README.md) Masked prediction retrieved 7,948/8,439 article targets at the end of search but recovered 383/470 conversations against 388 for averaging. At the unseen merge it got 5,058 against 5,074 with a displaced target from the same article. It missed the primary test. The final article gain over the displaced target was 35 with a positive paired interval. Keep A for conversation search. Replicate the article gain and separate the effect of gradient scaling from useful supervision before choosing a new default.

## Keep a title from the first answer passage as an extra search cue

**1 January 2027** · [F626](llm-fundamentals/00626-e5-links/README.md) A title mentioned only in the first result raised complete MuSiQue evidence from 633 to 835 of 2,417. It fixed 209 and broke seven. Only 9/405 four-step questions had all evidence. The method saw every title in a supplied pool. 197 gains followed an annotated forward link. Recheck under a bounded candidate list with fresh histories before using it as a general retrieval mechanism.

## Separate preserving a transfer from combining it with later facts

**1 January 2027** · [F627](llm-fundamentals/00627-e5-reader/README.md) One E5 event transcribed into eight Qwen positions gave 1,014/1,024 ownership answers and 118/128 complete panels. Text gave 1,015 and 119. The direct city pilot failed even on text with 382/512 and zero complete panels. Main city testing stopped. Use the reader interface as a positive reference. Do not infer opaque reasoning or storage efficiency. Change the protocol before using the city task.

## Check reference resolution before using an intermediate name

**1 January 2027** · [F628](llm-fundamentals/00628-e5-bridge/README.md) With a correct generated owner, asking about “that person” still got only 298/512 city answers. Qwen chose the first listed city 390 times. Zero of 16 complete panels on text blocked the recalled-vector test. Exchanging the generated name cost only 66 answers. Exchange the generated cue itself. Do not attribute failure to the stored representation if an intact original already fails.

## Use a generated name as a literal query for new facts

**1 January 2027** · [F629](llm-fundamentals/00629-e5-explicit/README.md) Explicitly repeating a generated owner gave 3,938/4,096 correct owner and city chains from E5, versus 3,942 from text. A program supplies the address and rewrites the question. The reader missed 118 cities even after a correct recalled name. The first answer and the two occurrences of the exchanged cue stayed under program control. Keep this as a supervised reference. There is no evidence that the model generated its own questions.

## Require usable downstream predictions before choosing a compact prefix

**1 January 2027** · [F630](llm-fundamentals/00630-e5-prefix/README.md) A four-slot prefix preserved the sign of all 192 transfer reversals in hidden states. Qwen got 392/1,024 ownership answers. The damaged control got 440. Neither solved a panel, versus 118/128 with supervised transcription. An observation can produce a detectable difference without informing the reader. F627 transcription remains the positive control. Test matching later continuations at the same prefix length.

## Use a counted graph as the indexed retrieval reference

**1 January 2027** · [F631](llm-fundamentals/00631-e5-graph/README.md) HNSW width 32 retained 561/580 old hits at 131,072 windows, averaging 739 comparisons per query. Time retained 267 and Near 199 at 1,010 each. Building the graph cost 428 million comparisons. Counting writes, the graph spent 1.94 times flat work across 6,296 requests. Retain the complete scan and the two bounded trees. The graph is a strong reference for quality and read cost. A shallow queue cannot guarantee a hard search budget.

## Require a placement check before choosing two paths

**1 January 2027** · [F632](llm-fundamentals/00632-e5-dual/README.md) Two trees retained 381/580 exact hits against 325 and 291 for single wider trees at 2,020 comparisons. Scattering the same passages reversed that lead. WideNear retained 211 and Dual 127. Dual preserved only 45 across all four placements. For interleaved streams retain the wider similarity path and graph as comparison points. Repeat exact rankings under any new placement and track which successes survive.

## Keep score gaps as a secondary control for second searches

**1 January 2027** · [F633](llm-fundamentals/00633-e5-second/README.md) With half the second searches, low first similarity recovered 56.8% of 114 available old hits. A small score gap recovered 61.2% against 50% by chance. Low missed its 60% target. The gap fell to 53.8% and 50.1% after scattering the same passages. Start from a strong index. A rolling cutoff cannot rescue sources missed by both paths. Keep the exact expected random payoff and test different placements.

## Use direct four-bit keys as the compact retrieval reference

**1 January 2027** · [F634](llm-fundamentals/00634-e5-codes/README.md) Four-bit coordinates kept 8,109 of 8,154 original top-four lookups for 388 bytes per key. Product codes kept 7,596 for 32 bytes plus a 786,432-byte book. One ID from 4,096 choices kept only 3,090. Residual product coding lost 14.14 points against direct coding despite better reconstruction cosine. Measure codebook storage and old success retention separately. Revisit product codes for larger archives with stricter storage limits.

## Choose storage precision separately for retrieval and answering

**1 January 2027** · [F635](llm-fundamentals/00635-e5-rolecodes/README.md) Direct eight-bit coordinates kept 114 of 118 correct ownership panels. Four-bit kept 41 despite 99.45% retention in passage retrieval. All 384 four-bit records were distinct but names degraded. Product codes kept 93.16% of passage hits and zero ownership panels. Use four-bit keys for shortlisting and direct eight-bit records for the next reader test. Preserve originals for exact recovery. Check for name collisions, errors and changed wins.

## Keep a compatible reader snapshot until a shared update passes retention

**1 January 2027** · [F636](llm-fundamentals/00636-e5-drift/README.md) The reader learned 101 of 128 new ownership panels. It kept only 59 of 118 old successes at 16 updates and none at 64. After 4,096 updates it answered 992 of 1,024 new questions and just 14 old ones. The records and both large models stayed fixed. A stored vector needs an interpretation path. Count the cost of the version selector and the old weights. Test the same records before and after learning, including recovery by rollback.

## Compare old activity statistics with diagonal protection and no penalty

**1 January 2027** · [F637](llm-fundamentals/00637-e5-moments/README.md) A 528,392-byte second moment of hidden activations kept 112 of 118 Old panels, versus zero with no protection. Full learned 46 New panels and Diagonal 20. Neither reached 60 on New. Even without protection the fixed features gave just 41. The Old advantage over Diagonal did not exclude zero. Keep the acquisition gate. The matrix penalizes old output drift exactly for an unchanged hidden layer. It cannot guarantee usable new answers or protect a moving feature map.

## Keep the protected word reconstruction as a constrained reference

**1 January 2027** · [F638](llm-fundamentals/00638-e5-lexical/README.md) Using one list of 81 training tokens with the protected projection kept all 118 previously correct Old panels and raised New from 46 to 84. Rotating the predicted names erased every panel. Removing protection lost every Old panel. All words were familiar and the system reconstructed a fixed template. Use the pooled list when testing whether position hints were necessary. Verify novel vocabulary and crossed combinations separately before using this as general memory.

## Bound the write as well as the read

**1 January 2027** · [F639](llm-fundamentals/00639-e5-cap/README.md) A graph with hard limits on inserts and reads kept 545 of 580 exact old hits and used 90.83 million scores including writes. Flat used 222.04 million. Limiting search on the stock graph kept its 561 hits. Cheaper graph construction cost 16 net hits. No complete four-record chains were recovered. Keep cached similarities and limited edits as a candidate. Hold traversal fixed before attributing losses to graph construction. Check order sensitivity next.

## Keep both the cost and quality controls across arrival orders

**1 January 2027** · [F640](llm-fundamentals/00640-e5-placement/README.md) The cheaper graph kept 545, 514, 519 and 517 of 580 old hits in four orders. Only 458 were common, against 528 for stock and 45 for two trees. Each order cost less than a flat scan in similarity scores, but all three new orders missed 522 hits. Dual surpassed the cheaper graph when old targets arrived last. Use the original and altered streams to test changes in edge selection. Keep the current work cap fixed. Separate targets with no incoming semantic links.

## Separate input vectors from token identity

**1 January 2027** · [F641](llm-fundamentals/00641-e5-vocab/README.md) Full vocabulary admission stopped at 252 of 256 out-of-pool self-matches. In Qwen 1,926 ordinary IDs share 56 input embeddings. All 81 training words passed. Four sampled IDs failed. No ownership questions were scored. Preserve original IDs when exact text matters. A separate embedding test must replay every failed case and check the actual Qwen inputs before any question scoring.

## Keep the prior bounded graph for now

**1 January 2027** · [F642](llm-fundamentals/00642-e5-edge/README.md) Preserving two-step paths kept 460 of 580 old hits across all four orders versus 458 before. The change gained 21 and lost 19. The paired interval ranged from −1.88 to +2.74 points. Last and Shuffle missed the 522 per-order target despite fewer isolated passages. An immediately available two-step path does not guarantee a search uses it. Trace the visited neighborhood before allocating more work to the replacement rule.

## Check acquisition before distilling memory answers

**1 January 2027** · [F643](llm-fundamentals/00643-e5-continue/README.md) On training questions the four-slot reader matched 34 of 64 answers after 128 updates. Text got all 5,376. The required 48 matches were unmet at this checkpoint. Two of eight panels passed. The full comparison stopped before transfer. One alternate wording failed all 16 text pilot panels. Keep the 48-answer gate. A separately planned acquisition curve can isolate the role of optimization time. Compare transfer only after the training check succeeds.

## Keep an exact input distinct from a wide margin

**1 January 2027** · [F644](llm-fundamentals/00644-e5-canonical/README.md) All 337 Qwen probes reproduced the input bytes and every next-token score. Two gaps between distinct inputs were below the required 1e−12. Only 252 of 256 unfamiliar token IDs were restored. The margin check stopped the ownership comparison. Do not relax the threshold after seeing two near ties. Certify near choices independently or pass through uncertain vectors in a separate study. Preserve original IDs for quotations.

## Use a second cue while keeping the choice of source open

**1 January 2027** · [F645](llm-fundamentals/00645-e5-expand/README.md) A second lookup raised complete evidence on the harder MuSiQue cases from 143/1,165 to 172 following a new link or 166 reading the original runner-up. Only 44 returns differed. The paired interval for Follow versus Parallel included zero. Protected slots blocked 299 of 405 four-source questions. Distinguish a better return from a better link source. Test protected addresses and same-title passages on separate data before adopting a policy.

## Require the learned response to survive a color change

**1 January 2027** · [F646](llm-fundamentals/00646-e5-acquire/README.md) Four slots learned 60/64 red-box answers at 1,024 updates. They scored 179/448 on the same people and actions with other box colors. The previous checkpoint missed the 48-answer floor by one. No complete panel survived the color change at the end. Keep the small panel test and add unused colors when comparing training mechanisms. An isolated good checkpoint cannot show stability.

## Keep actor identity and direction as separate checks

**1 January 2027** · [F647](llm-fundamentals/00647-e5-certify/README.md) All 11,520 full-vocabulary choices matched the 81-token pool. The protected projection kept 118/118 old successes and solved 84 New panels. Old names with new verbs passed with 99/128 panels. New names with old verbs failed with 11. Both names survived in 215/384 of those records. The narrow word list explained none of the 11,520 decisions. Retain the original wording metric and count direction as a diagnostic. Test what happens if only the participants are repaired.

## Measure both initial acquisition and transfer over time

**1 January 2027** · [F648](llm-fundamentals/00648-e5-colors/README.md) Training on four box colors raised answers on four unused colors from 99 to 153 of 256 at 1,024 updates. Complete panels rose from zero to five of 32. Red fell from 60 to 48 of 64. Only the final checkpoint passed. At 768 both unused panels came from one pair of names. Keep the existing stability criterion. An extension should compare red-only and varied training at equal additional work and count returning successes by name and color.

## Separate how long to search from which neighbor to explore

**1 January 2027** · [F649](llm-fundamentals/00649-e5-pending/README.md) Continuing from waiting graph candidates raised common old hits across four orders from 458 to 482 of 580. All 458 survived. The middle-rank control reached 474 at equal scores. The lead was uncertain. Last reached 520, two below the floor. Use Pending as a stronger bounded reference. Do not assume its priority rule wins. Count extra queue work and require both late and dispersed targets.

## Test actor identity before changing action semantics

**1 January 2027** · [F650](llm-fundamentals/00650-e5-actors/README.md) Restoring both original names raised new-name, old-verb panels from 11 to 119 of 128. The repaired reader matched text on all 4,096 choices. Restoring the verb and preposition alone changed no choice. The first name was wrong 162 times and the second 49 in 384 events. The repair uses truth and cannot be deployed. The next mechanism needs to read identities independently of the later ownership question.

## Keep direct identity cues in the protected projection

**1 January 2027** · [F651](llm-fundamentals/00651-e5-identity/README.md) A direct E5 path into two actor positions raised new-name, old-verb panels from 11 to 87 of 128. It kept 118/118 original successes and solved 120 New panels. Shuffling the added inputs yielded nine on the hard combination. Sending continuous actor vectors yielded 24 versus 87 with closest words. Use the direct connection as a qualified baseline on this small task. Check all ordinary input tokens and account for extra weights and moment storage before generalizing.

## Prefer semantic links first on the bounded endpoint test

**1 January 2027** · [F652](llm-fundamentals/00652-e5-deferred/README.md) Reserving chronological links for a stall raised the worst placement from 520 to 529 of 580 on Cheap. It kept 493 common hits, up from 482 at the same 1,010 scores. Every lookup spent its full allowance on semantic search without using the fallback. The Path graph improved from 488 to 492 with an interval through zero. Keep chronological links during construction. Test when lookups actually need them over earlier prefixes before simplifying the queue.

## Separate a full vocabulary check from a compact fixed readout

**1 January 2027** · [F653](llm-fundamentals/00653-e5-folded/README.md) All 4,608 name choices and 6,144 reader predictions matched F651 under full ordinary token selection. Keeping 81 choices instead allowed a 664,848-byte readout with identical results. The compact matrix only handles the fixed word bank. Both variants retained all errors, including 41 missed panels out of 128 for new names with old verbs. Use the smaller matrix for the same word bank when discrete names suffice. Keep the original weights for later adaptation.

## Require repeated success on the same combinations

**2 January 2027** · [F654](llm-fundamentals/00654-e5-persist/README.md) At 2,048 updates four training colors yielded 199/256 unused-color answers and 13/32 panels against 104 and zero for red only. Eight panels passed both final checks. Only one of the five panels solved at 1,024 stayed correct at every later observation. The varied reader scored 61/64 on red against 64 for red only. Preserve the matched continuation as a continuous-reader reference on the eight fixed pairs. Test new people and pairings separately.

## Follow the same questions through graph growth

**2 January 2027** · [F655](llm-fundamentals/00655-e5-walk/README.md) Semantic search kept 96.21% or more of exact old hits at each of eight sizes. It spent 91.44 million similarity scores with construction, against 222.04 million for flat search. Only 539/580 exact hits survived all eight sizes against 540 with immediate chronological links. Deferral inspected 16.4% more edges. No real fallback occurred. Retain both searches as controls. Semantic-first passed on arrival orders where the earlier policy struggled. At earlier sizes of the original order it showed no consistent gain.

## Use crossed pairs to measure transfer across vocabulary updates

**2 January 2027** · [F656](llm-fundamentals/00656-e5-mixed/README.md) On previously unpaired people from two learning phases, direct E5 features solved 442/512 combinations across both wordings, against 213 with the earlier readout and 483 on text. The aligned reader missed 41 combinations that text solved. All names were familiar, addresses supplied and the 81-token bank fixed. Retain the direct readout for this grammar. Next distinguish name recovery from retrieval errors when the address is missing.

## Keep the middle-cut improvement specific to articles

**2 January 2027** · [F657](llm-fundamentals/00657-e5-stages/README.md) Across six orders of changing search decisions, the middle cut accounted for 32 of the 35 extra article hits from predicting the true hidden paragraph. On open histories using that training at the last two cuts yielded 379/470 against 372 for the displaced targets and 376 for changing only the top. Both paired intervals included zero. Continue to use means as the conversation reference. Require an independent source for a claim of a reusable middle layer.

## Verify disk savings separately from lookup memory

**2 January 2027** · [F658](llm-fundamentals/00658-e5-quant/README.md) At 131,072 passages four-bit E5 keys kept 545/580 exact old hits at 16.96% of raw graph storage. Building and searching cost 89.13M scores against 122.42M for a scan. Raw graph search retained 558. The compact graph never scored 32 of its 35 misses at the base. Runtime still expanded every key to float32. Keep the raw graph for comparisons. Require order robustness before relying on the compact index.

## Keep the original replacement rule and test the second cue

**2 January 2027** · [F659](llm-fundamentals/00659-e5-slots/README.md) On larger MuSiQue pools, releasing a protected result changed 31 hard returns but completed one set and broke one. Both rules recovered 143/1,165. The new slot made 18 additional misses repairable in principle. A matching title occurred for only 39 repairable cases under either rule. Look for useful evidence that was never offered. Changing which matching passage wins would leave most misses intact.

## Withhold combinations when claiming that slots describe roles

**2 January 2027** · [F660](llm-fundamentals/00660-e5-held/README.md) The four-slot projection solved 13/32 practiced pair and unused color panels but 0/232 when familiar people had new partners. Text solved all 232. On those new pairings the four-color answer count fell from 410 to 367 of 1,856 between 1,024 and 2,048 updates. No new pair was solved even on practiced colors. Keep the same people and presentation counts. Test more partner variety before extending the repeated schedule.

## Reject four-bit keys as a default across orders

**2 January 2027** · [F661](llm-fundamentals/00661-e5-orders/README.md) Four-bit retrieval kept 545, 514, 520 and 529 of 580 exact hits. Last and Shuffle fell below the 522 floor. The same-ID intersection fell from 493 raw hits to 460 compressed. Even perfect ranking of the Last candidates could reach only 519. Test six-bit keys without changing the graph or search budget. Keep all three limits.

## Separate lookup from answering even on controlled transfers

**2 January 2027** · [F662](llm-fundamentals/00662-e5-cues/README.md) A hand-coded index of recovered names, roles and colors chose 8,099/8,192 right events. It preserved 418/442 previously solved combinations with the address hidden. The archive boundary, grammar and question forms were supplied. Familiar names appeared with new partners. This did not test automatic role discovery. Use E5 for a shortlist and test a reader question about the known role to locate the right transfer without parsing stored words.

## Keep the six-bit snapshot as a storage candidate

**2 January 2027** · [F663](llm-fundamentals/00663-e5-six/README.md) Six-bit graphs kept 557, 533, 536 and 538 of 580 exact old hits in four orders. All cleared the 522 floor at about 22.9% of raw disk size. Only 492 of the same hits survived every order against 493 raw and 460 at four bits. The native graph still expands to 504.5 MB. Keep uncompressed retrieval as a reference. Direct packed access and independent data remain separate checks.

## Require both roles before claiming transfer

**2 January 2027** · [F664](llm-fundamentals/00664-e5-partners/README.md) Rotating partners raised the four-slot reader from 150 to 296 correct answers out of 672 on excluded pairs and unused colors. It solved 0/84 complete panels. Giving the first answer for both questions also scored 296. Text solved every panel. Preserve text and a repeated-answer control. Do not promote partner rotation alone.

## Keep known-role checks for shortlists with high coverage

**2 January 2027** · [F665](llm-fundamentals/00665-e5-confirm/README.md) Checking the known participant in four E5 results raised grounded answers from 4,288 to 7,994 of 8,192 and complete combinations from 1 to 409 of 512. Wrong-role confirmation solved zero. A hand-written role and color key within four solved 429. Every archive had an answer. Require a matched absent-source control before using confirmation to authorize an answer.

## Require a missing-event control in addition to answer quality

**2 January 2027** · [F666](llm-fundamentals/00666-e5-absent/README.md) Checking the known role grounded 7,974/8,192 answers but rejected only 3,723/8,192 matched deletions. The role and color rule grounded 8,026 and rejected 8,158. Of 4,469 false accepts with the role check, 4,387 had the right person and role but the wrong color. The rule also changes the role readout. Keep the full key as a reference for structured data and isolate the contribution of color next.

## Separate finding a candidate from verifying each known detail

**2 January 2027** · [F667](llm-fundamentals/00667-e5-colorcheck/README.md) Adding one predicted color token to the same role check raised rejection from 3,723 to 8,133 of 8,192 and grounded answers from 7,974 to 7,982. The color token was correct on all 4,096 records at a fixed position. The full grammar rule solved 56 more pairs. Keep the compact graph, the role check and the explicit key as controls on different stages. Test their combined behavior before adopting it.

## Retain summaries that preserve their intended information

**2 January 2027 · User direction.** [F260](llm-fundamentals/00260-subword-events/README.md)
showed that perfect copying can coexist with poor similarity rankings.
[Evaluate each kind on its own terms](RECURSIVE_SUMMARIES.md#when-to-keep-a-summary).
Keep qualifying summaries for combination trials even when standalone
retrieval regresses. Whether different kinds improve one another remains
open. Decide which to deploy after comparing the combined system with
matched controls and removing each kind in turn.

## Separate readout failure from damaged role tokens

**2 January 2027** · [F668](llm-fundamentals/00668-event-roles/README.md) At 32 subwords the direct reader solved 6/12,288 transfers at an unseen position. Decoding the same roots with grammar rules solved 12,043. At 64 only 68,868/98,304 decoded triples had all three literal fields intact, even given their locations. Measure role recovery before judging search geometry. Revisit the frozen writer with a reader that succeeds at new locations.

## Matching equivalent events helps at the leaves

**2 January 2027** · [F669](llm-fundamentals/00669-event-geometry/README.md) Paraphrase training solved 2,400/3,072 groups at eight subwords versus zero for noisy copies. New verbs passed 768/768. Double-object and passive wording passed 96/768. At 64 only 92/24,576 groups passed and none at withheld locations. Keep the positive short paraphrase result while pausing this standalone search head. Reconsider after measuring a role-trained writer.

## A shared role-trained writer transfers across positions

**2 January 2027** · [F670](llm-fundamentals/00670-event-writer/README.md) The shared event writer solved 11,807/12,288 familiar transfers at unseen positions at 64 subwords versus 2 for F668 direct. At those positions it solved 4,061/6,144 new-verb cases and 210/6,144 shifted constructions. Failures began before merging. Keep the writer for the known construction. Revisit language features because several test words never had supervised updates.

## A matching key can lose the names

**2 January 2027** · [F671](llm-fundamentals/00671-event-features/README.md) At eight pieces, contextual E5 solved 2,717/3,072 shifted constructions against 524 with contextual TinyStories. E5 solved just 478/1,536 “took” cases. At 64, 6,428 quartets passed cosine alone and 42 passed role recovery alone. Keep short shifted-syntax evidence. Test an extractive summary separately. Do not use local cosine as a proxy for role retention.

## A token pointer preserves identity while role errors remain

**2 January 2027** · [F672](llm-fundamentals/00672-event-pointer/README.md) A 12-byte E5 pointer solved 90,886/98,304 long transfers. All errors were on “took”. At eight, “took” scored 609/1,536 versus 1,536/1,536 with TinyStories contextual. The latter chose all three words from the transfer in only 40,145/98,304 long cases. Keep explicit word identity and test a fixed combination before any new fit. Attribute any result to supervised extraction on the controlled panel.

## Keep the three winning words together

**2 January 2027** · [F673](llm-fundamentals/00673-event-fusion/README.md) Combining two frozen pointers and keeping one clause solved 98,216/98,304 long transfers, gaining 7,330 and losing none against E5. All 88 errors came from 11 repeated “took” cases. The 12-byte message has room for a single event. Advance Bound to confirmation. It clears the gates, matches the larger priority record and beats independent choices at the same size.

## Keep the single-event summary and verify its sources

**2 January 2027** · [F674](llm-fundamentals/00674-event-confirm/README.md) Both fits passed all 18 checks on 80 reserved pairs. The refitted 12-byte record preserved 81,856/81,920 aligned transfers at 64 subwords versus 75,550 with E5 alone. At shifts 2–5 all 1,105 correct answers borrowed words from unrelated text. One record also discards a second event. Stop early for one aligned transfer. Keep this event representation for later combinations. Test boundaries before increasing capacity or judging archive search.

## Overlap text and summaries separately

**2 January 2027** · [F675](llm-fundamentals/00675-event-windows/README.md) Across eight cuts, step two preserved 80,700/81,920 events versus 30,317 with disjoint text. Including sentence ends in 15 windows preserved 81,686 versus 60,578 at regular step four. Step two lost 69 aligned successes. Upper overlap never changed a single maximum. The punctuation control exploits exact eight-piece sentences. Preserve the F674 writer. Use overlap at text and recursive levels by default with disjoint controls. Choose step size by measured cost and coverage.

## Distinguish a repeated path from a repeated event

**2 January 2027** · [F676](llm-fundamentals/00676-event-duo/README.md) Overlapping local groups preserved 61,362/61,440 handoffs per order versus 51,135 at matched cost. Merging by source positions kept both events on 30,320/30,720 recursive tests. Unkeyed overlap repeated the winner in all 30,720 cases. A word key lost every genuine repeat. The unrestricted scan matched keyed overlap. Use copied positions to identify repeated evidence in the two-event baseline. Preserve distinct occurrences with identical wording.

## Measure competition after overlap restores coverage

**2 January 2027** · [F677](llm-fundamentals/00677-event-spacing/README.md) At ten pieces, both correct events were proposed in all 13,824 cases. Sentence-guided overlap kept 12,648 pairs versus 5,356 using every window. Only lengths eight and nine met the per-stream floor. At eleven the required span exceeded one leaf. No schedule passed every length. Keep overlapping windows and position keys. Test the ranking of already available events before increasing window count. A span longer than the leaf needs a separate change.

## Measure role preservation on qualified original messages

**2 January 2027** · [F678](llm-fundamentals/00678-s4-probe/README.md) The frozen S2 reader recovered 6,144/6,144 familiar transfers. A binary root using only the endpoints matched it after decoding and rewriting the middle. Joining the inner slots recovered 55.58% of transfers and zero complete windows. The original probe failed on shifted grammar. Use the familiar grammar as a qualified test and the same-size binary rewrite as a reference. An inaccessible answer on unfamiliar grammar does not establish erasure.

## Use missing-child practice for direct S4 expansion

**2 January 2027** · [F679](llm-fundamentals/00679-s4-objectives/README.md) With S2 hidden, ordered reconstruction plus masking recovered 4,095/4,096 complete triples and 97.71% of familiar transfers. Rewriting through text recovered every triple and transfer. Agreement alone reduced missing-middle triple recovery from 93.53% to 83.57%. All 141 role errors after masking involved Billy despite perfect transfer text. Keep reconstruction with masking as the direct baseline and endpoint rewrite as the fidelity control. Test agreement separately before adding its training cost.

## Separate directional errors from the magnitude of summary drift

**2 January 2027** · [F680](llm-fundamentals/00680-s4-readers/README.md) Across four readers, all 631 errors after masked S2 recovery with RP involved Billy as first mention. Restoring the true first vector or rewriting from decoded words fixed every error. Changing the probe seed did not fix the bias. These readers share a design and training set. All four parents were fixed. Test another kind of access before generalizing from an individual reader architecture. Retain per-name breakdowns.
