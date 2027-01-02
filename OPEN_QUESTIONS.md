# Open research questions

The [research plan](REUSABLE_PREDICTORS.md) sets the order of work. The [decision history](DECISIONS.md)
explains the choices. These are proposed tests as of 29 December 2026. The [toolbox](TOOLBOX.md#other-open-questions)
also holds ideas that have yet to enter the plan.

When a result changes an answer, link the report here and narrow the remaining question. Mark resolved
questions with the date and answer. Record any change of direction in the decision history.

## Can a parent pass a missing fact to its children?

[F104](llm-fundamentals/00104-writing-together/README.md) followed the
[F103](llm-fundamentals/00103-writing-tree/README.md) averaging result.
Competition gained just 0.00312 bits per character over assigning rows
at random. A frozen parent helped inside words. A child with the same
history may learn to use the parent for spelling and ignore earlier context.

**[Paused on 27 December](DECISIONS.md#pause-shakespeare-parent-messages).**
If resumed, hide an earlier name or object from the child. Use matched
suffixes of 32 characters and make that earlier cue determine the answer.
Check whether swapping the parent cue switches the answer in both directions.
Use a child alone and a full-context single. Withhold combinations to measure
reuse. Keep one version per prompt per reader for any writing comparison.

## Can a cheap first choice preserve the four children's predictions?

**Answered for frozen inference on 27 December.** [F101](llm-fundamentals/00101-frozen-tree/README.md)
found source errors concentrated in close decisions. In [F102](llm-fundamentals/00102-flexible-routing/README.md),
Table 25 beat random extra checks in both orders and used 37% fewer prefix forecasts
than all four children. The old skills passed. We used one seed and a spelling change.

**Answered for mixed practice on 28 December.** [F107](llm-fundamentals/00107-learning-routes/README.md)
beat lagged openings at equal cost. Restoring access to all four at test
left gaps below 0.0022 in magnitude.

**Answered for long absences on 28 December.** [F109](llm-fundamentals/00109-long-absence/README.md)
failed four out of six old tests with and without shortlisting.
Holding the initial winners fixed still lost old skills. [F110](llm-fundamentals/00110-one-challenger/README.md)
added the busiest updated predictor to the originals. Both orders
learned H, one lost too much on respelled stories.

**Answered with a supplied start on 28 December.** [F111](llm-fundamentals/00111-one-learner/README.md)
improved new stories by directing learning to one copy. Even with
frozen originals, harmful displacements cost too much at 65,536.
[F112](llm-fundamentals/00112-guarded-access/README.md)
reduced the damage but missed both fresh retention limits with
the two-bit hurdle. Weighting two predictors by their likelihood
passed at extra cost. [F114](llm-fundamentals/00114-early-commitment/README.md)
saved over 26% of cached work with early commitment. The lead
often reversed and both orders missed retention on fresh passages.
[F116](llm-fundamentals/00116-prefix-agreement/README.md)
saved 24% of cached predictions with all old losses within
the limit. [F117](llm-fundamentals/00117-shared-spelling/README.md)
extended agreement to three participants. It saved 29–30%
but missed the 0.01 limit on both GS streams. Keep full mixing.

Can high loss on the invited pair catch missed story specialists at equal
cost? Natural subtopics and automatic split timing remain open.

**Protecting the new learner.** [F113](llm-fundamentals/00113-protect-return/README.md)
used frozen winners to save a copy. The backup protected ordinary
H. Training only the moving copy on return erased the second
spelling. [F115](llm-fundamentals/00115-wake-parent/README.md)
let the saved predictor resume learning on wins. It beat skipping
and preserved the second spelling. It still trailed the continuing
learner by more than 0.03 on return. Can two readings of the
same model retain both and share progress?
[F117](llm-fundamentals/00117-shared-spelling/README.md)
learned the swap and beat two learners on final H and Hio.
The underlying model still forgot. Can a learner recognize
when a map suffices and when a separate body is necessary?
[F120](llm-fundamentals/00120-map-residual/README.md) found every
partial repair on frozen models, but rejecting them entirely
gave up an improvement of 1.06 bits per character. Can we
keep the map and specialize another learner on the remaining
difficulty? Test decisions under less extreme changes too.
[F121](llm-fundamentals/00121-teach-residual/README.md) found that
Winner preserved every reversal after 4,096 normal returns.
High error on one copy also singled out difficult ordinary
passages and missed the retention limit. Will two copies still
divide unaltered writing styles without labels?
[F122](llm-fundamentals/00122-natural-practice/README.md) assigned 2,046 of 2,048
Shakespeare passages to one specialist per order. The specialist
changed sides. How much of a second copy must be private?
[F124](llm-fundamentals/00124-private-style/README.md) held assignments
fixed. Private feedforward weights came within 0.037 of Full.
Can a small addition close the gap with independent decisions?
[F126](llm-fundamentals/00126-choose-style/README.md) passed with three groups.
Can those savings survive the drift of shared weights while
waiting for an alarm?
[F129](llm-fundamentals/00129-compact-split/README.md) passed with two such
subsets. With only 0.00101 of live margin left for Interface,
can it still specialize on gradual first exposure?
[F134](llm-fundamentals/00134-partial-twice/README.md) passed with both
subsets on two starts. Would the shared attention help or
hurt on new schedules?
Could the system recognize the need for a split on its own?
[F123](llm-fundamentals/00123-notice-style/README.md)
caught two of four natural mixtures at a 64-passage interval.
Can more frequent checks recover the other two safely?
[F125](llm-fundamentals/00125-rolling-loss/README.md) recovered both misses. All
six tests passed with four quiet story controls. What if arrivals
are gradual, Shakespeare is wholly new or the backup is smaller?
[F127](llm-fundamentals/00127-gradual-style/README.md) lost both splits when
only timing changed. Can repeated rare losses reveal a
change while the rolling threshold is still low?
[F128](llm-fundamentals/00128-first-shakespeare/README.md) confirmed acquisition
at first contact in the abrupt Fresh order on two new starts.
How does first exposure interact with gradual arrival?
[F130](llm-fundamentals/00130-rare-passages/README.md) found one rule with
eight timely signals and six quiet controls. Will the resulting
copies diverge enough to protect Shakespeare?
[F131](llm-fundamentals/00131-twice/README.md) kept the gradual skill
with only four updates separating the weights. Does this
transfer to new starts and different spacing?
[F132](llm-fundamentals/00132-first-gradual/README.md) passed the first
encounter on both story-only starts with unchanged spacing.

**Detecting an unfamiliar change.** [F118](llm-fundamentals/00118-frozen-alarms/README.md)
detected all 96 change positions with two signals from one
frozen bank. Neither signaled the return from r/s. Does comparing
practice with a temporary copy suffice to learn and retain each
new spelling without any frozen bank?
[F119](llm-fundamentals/00119-own-progress/README.md) passed on word reversal.
After r/s the changed text stayed intact but the ordinary
return cost too much. Can sharing a reversible interface
recover the transfer lost by isolating updates?

[F133](llm-fundamentals/00133-quiet-stories/README.md) found four late
arrivals among twelve disjoint ordinary streams with
varying timing. Does missing 128 matter for retention if
the alarm still comes by the seventh new example?
[F135](llm-fundamentals/00135-live-arrivals/README.md) passed every quality
and cost test in all twelve trials. The deadline still
failed four times. Can we keep the quiet specialist
available without paying for both forecasts throughout?
[F136](llm-fundamentals/00136-wake-style/README.md) saved about 30%
by ending one forecast early on two frozen pairs.
Can one reader decide when the other needs to start?
[F137](llm-fundamentals/00137-rouse/README.md) did so on twelve
frozen pairs. Does early release after an invitation keep
the savings of both rules without accumulating too much loss?
[F138](llm-fundamentals/00138-invite-release/README.md) passed on all twelve
pairs at 38.60% fewer forecasts. Starting both and choosing
on the prefix passed at 37.50%. Which is better on an actual
stream of rare returns once we count elapsed time and allow
learning? [F139](llm-fundamentals/00139-sparse-return/README.md)
found both faster than mixing. Both missed the first-return
quality target on one seed. Can a second check on the next
32 characters catch a misleading start?
[F140](llm-fundamentals/00140-second-chance/README.md) found that
it helped four of five first misses on fresh streams. It beat
blind second calls on pooled first returns but raised average
loss versus a single invitation. Would calling more often at
32 work as well for the same forecast budget? Match expected
work on earlier training traces, then check actual costs and
per-seed first loss on fresh material.

**When should a reader rejoin after release?**
[F141](llm-fundamentals/00141-reopen/README.md) found a gain on
artificial mid-passage changes. On natural first returns, Error
reopened 103 times without changing the solo winner.
**Answered on the existing traces on 28 December.**
[F142](llm-fundamentals/00142-reentry/README.md) gave that
winner 90% on reentry. First loss fell 0.00857 against Error
while keeping 92.44% of its gain over Second toward stories.
Does this hold on fresh streams with actual timing and enough
genuine reentries toward Shakespeare? Separately,
does predictive entropy add value at an unchanged error
threshold once the additional work is charged?

## Can a generated examination identify a useful parent early?

**First priority.** [F96](llm-fundamentals/00096-early-branch/README.md) retrospectively
separated all 18 labels by the copy’s recent advantage. On 27 December
[F98](llm-fundamentals/00098-rolling-backup/README.md) tested that signal prospectively.
It identified 2/4 useful parents with 4/8 false alarms at the first decision. The generated
exam identified none. Repeated decisions passed 9/12 and 7/12 deployment cases respectively.

[F100](llm-fundamentals/00100-backup-access/README.md) tested periodic activation
on 27 December. A check every 32 characters saved forecasts but missed the G return
margin after all four i/o changes. Almost as much extra loss accumulated while sleeping
again as before the first vote. [F105](llm-fundamentals/00105-backup-patience/README.md)
answered the two-failure question on 27 December. Interruptions fell from
226 to 32, but eight streams exceeded the 50% ceiling.

On 28 December [F106](llm-fundamentals/00106-earlier-checks/README.md) moved checks
earlier after high pair loss. At exactly half the forecasts on both streams
and visits, the first vote came about four characters earlier than with fixed
checks. Periodic voting beat all three checked schedules on G after i/o.
[F108](llm-fundamentals/00108-every-vote/README.md) let every paid
block vote. Clock still won on spelling returns. With answers known,
tailoring the schedule to each visit closed most of the gap. Can
a causal schedule exploit a larger window at equal cost? Compare
four votes per 64 targets with two per 32. Deletion remains open.

[Protocol](REUSABLE_PREDICTORS.md#1-temporary-branching)

## Which conflicts need more than a change of interface?

**Second priority.** [F97](llm-fundamentals/00097-branch-size/README.md) found an exact i/o
exchange in the trained map. [F99](llm-fundamentals/00099-lock-map/README.md) answered the
projection question on 27 December. Locking the stable permutation improved all four swaps.
Adding private biases and normalization values met the full copy’s quality limits on swaps,
but missed on plain stories. The held-out gain from adding vectors cleared 0.03 in one order.

[F100](llm-fundamentals/00100-backup-access/README.md) isolated the probability
carried into a visit. A known-boundary reset passed all eight exchange comparisons
while gradual adjustment passed four. Can local evidence trigger the adjustment
without a boundary label and avoid the 0.01676–0.02940 cost on unchanged H?
Training assignments remain supplied in this comparison.

[Branch size comparison](REUSABLE_PREDICTORS.md#2-smallest-necessary-branch)

## Can learned neighbors improve predictions after a shortcut fails?

**Partly answered on 27 December.** [C32](column/00032-learned-neighbors/README.md)
beat fixed, shuffled and unrestricted competition at two pair checks, with no fallback
on the visible recovery test. Wide search won over the full stream with 3.6 times
the calls. Both raw and adjusted ranking kept all useful pairs. [C34](column/00034-four-links/README.md)
kept both originals and both copies on all 32 visible lists even at four slots.
Both rankings made the same 105 recovery errors.
**Answered for transient noise on 28 December.** [C61](column/00061-noisy-links/README.md)
kept both originals on 61/64 lists versus none for Raw at 25%
discovery noise. Visible live errors fell from 3,552 to 348.
Raw won when targets were hidden or flips reached 50%. [C63](column/00063-noisy-practice/README.md)
removed clean practice before separation. The advantage over Raw
survived on four earlier and two fresh seeds. Three correct pairs
lost the lead after bad reports and never got another check.
[C64](column/00064-waiting-pairs/README.md) prioritized time
since each check. Rechecks took at most five scenes but there were
more exits and three seeds had more live errors. [C67](column/00067-demoted-pairs/README.md)
switched schedules when all candidates lost priority. The switch
never reacted immediately to a lost leader. Close this test.

**New question on 28 December.** [C65](column/00065-parity-links/README.md)
used a previous scene's activity to reveal both XOR inputs on
rhythmic data. On fair data only current activity still helped
against pooled association, missing the planned pair count.
[C66](column/00066-single-partner/README.md)
removed all copies at the start. One partner vote still helped,
but only 10/32 lists kept both inputs.

**Answered for stationary XOR on 28 December.** [C68](column/00068-reopen-links/README.md)
recovered 26 of 28 initial omissions with six pairs after discovery.
All three final failures once had the correct leader. [C69](column/00069-supported-pairs/README.md)
protected all seven threatened leaders on static tests. Only 17 of
64 learned a changed rule and the other 47 never had both inputs.

**Answered for a clean change on 28 December.** [C70](column/00070-rule-reset/README.md)
reached 55 of 64 with longer practice and 59 after clearing sender
statistics. Clearing votes alone gained none.

**Partly answered for clean returns.** [C71](column/00071-pair-recall/README.md)
restored all 54 eligible parents on return and made four false
acceptances on a novel rule. Only the first 32 scenes showed an
advantage from restoring the archived votes after acceptance.
[C73](column/00073-borrowed-votes/README.md)
borrowed the second rule at the original confidence. On conflicting
returns 13 extra receivers remained unsolved. [C75](column/00075-one-vote/README.md)
matched full recall with one vote per pattern. Nine corrected
tables still lost a required input because old contradictions
blocked protection. [C77](column/00077-remembered-guesses/README.md)
separated guesses from observations and kept the early advantage.
On 26 accepted partial returns mistakes fell from 467 to 99.
Only one case was fresh. What if the first real report is wrong?

**Answered for compact starts.** [C72](column/00072-six-from-start/README.md)
matched the full bank on stationary and changed tests with six
histories from the first scene, retaining all sender statistics.

**Answered with feedback to each layer.** [C74](column/00074-frozen-messages/README.md)
learned all 16 four-input rules using frozen lower predictions.
Every conflicting swap followed the donor. [C76](column/00076-held-messages/README.md)
saw perfect transfer to unfamiliar combinations when the pair was
unique. With two valid explanations every receiver learned both
and half selected the one that failed. [C78](column/00078-first-disagreement/README.md)
repaired all 16 wrong choices on one distinguishing report. With
that report inverted it displaced every correct choice. When
does waiting for confirmation pay for the extra clean mistakes?

[C79](column/00079-concurrent-messages/README.md) removed the
supplied training transition. It took twice the updates to match
the staged solution at 2,048 scenes. [C80](column/00080-local-readiness/README.md)
used consistency on all four input patterns. Each of the 64
cells stopped correctly. Upper learners started sooner, with
more frozen reads. [C81](column/00081-reader-feedback/README.md)
used two readers to replace lower feedback. Direct and inferred
supervision agreed on all 80 isolated changes. [C82](column/00082-ambiguous-feedback/README.md)
recovered all 192 simultaneous changes with one extra exchange.
Adjacent changes needed selective teaching. Opposite changes
needed safe restarts. Both experiments assumed a working stack
at the outset. [C83](column/00083-learning-from-anchors/README.md)
learned all lower rules on fresh wiring with direct feedback
for one anchor per cycle. Lower supervision fell but total
reports rose. [C84](column/00084-relative-messages/README.md)
replaced every direct lower label using simultaneous changes
and dense upper reports. [C85](column/00085-transition-votes/README.md)
fit differences directly. It recovered 27/32 rules at two flips
and 15 at four. [C87](column/00087-agreeing-readers/README.md)
withheld disagreements. With four flips it recovered 47/48
rules, against four with matched random withholding. None
passed the final readiness test. [C89](column/00089-margin-stop/README.md)
stopped 188/192 cells with no wrong freezes. The other four
cells kept a wrong leader. Can a well-supported table on the
two highest-ranked inputs safely replace that leader?
[C92](column/00092-ranked-stop/README.md) corrected all six
such leaders. Only one gain lasted. Fresh test results tied.
Can directing the second check toward a strong candidate
improve transfer without depriving alternatives of practice?
[C95](column/00095-second-check/README.md) repaired all seven
remaining errors. One wrong assignment cost 35 lessons. Can
upper errors locate a changed lower rule and reopen just its
practice after all rules have frozen?
[C98](column/00098-reopen-practice/README.md) recovered every
change in 140 opportunities while preserving all unaffected
cells. Can a previous rule return without relearning? What
happens when a new rule first resembles an old one?
[C100](column/00100-rule-return/README.md) restored 56/56 returns.
On new rules, rejecting more wrong memories seldom beat
blind restoration. Can we isolate the effect of when practice
begins by keeping its initial pair fixed after false recall?
[C104](column/00104-fixed-start/README.md) found a large effect at
both fixed pairs, reversing direction on a fresh walk. Does
releasing after enough distinct evidence reduce sensitivity
to the starting scene?

[Learned connections protocol](REUSABLE_PREDICTORS.md#3-learned-connections)

## Can a learned route become a reusable operation?

**Choosing the connections.** [C96](column/00096-unfamiliar-messages/README.md)
removed the supplied wiring rule of C91. It recovered every
useful pair with 32 independent scenes. On walks the third
distinct change among four inputs predicted the exact first
connection. The only novel signals were useful. Can a local
test distinguish them from equally novel distractors?
[C97](column/00097-distracting-wires/README.md) found a second
derivation on disjoint wires and recovered all 1,120 eligible
pairs on independent scenes. Can validating the old answer
help if the distracting task also has two groupings?
[C102](column/00102-rival-messages/README.md) raised recovery from
457/960 to 960/960 on independent scenes. On slow walks only
the 819 correct additions had witnesses with four distinct
histories. Would requiring those histories help on fresh
walks without hurting downstream prediction?
[C106](column/00106-distinct-witnesses/README.md) kept all 1,621 right pairs,
prevented all 93 mistakes at 32, yet held error rose slightly.
On independent redraws it committed to 88 wrong pairs early.
Can a provisional connection earn confirmation on a fresh
block more reliably than waiting and choosing afresh?
[C108](column/00108-provisional-wires/README.md) found the first proof
too restrictive. Reconsidering at the same deadline rescued
304 good choices at the cost of seven more errors. Would a
fixed deadline around 32 work as well on later changes?

**Unique groupings.** [C90](column/00090-hidden-logic/README.md)
replaced parity senders with nonlinear two-bit functions.
Demand grouped all 88 correctly located input sets and solved
87/96. Can waiting for evidence of all four inputs close the
gap within a fixed budget of 1,024 scenes?
[C93](column/00093-ready-pairs/README.md) recovered all 192
input sets. Five output gaps remained. Could readers use the
first unique sender rules earlier to cover the rare entries?
[C101](column/00101-unique-rule/README.md) closed all five gaps.
A deadline forced a single unresolved sender, causing every
remaining error. Does continuing only when tied improve other
layouts too? Can local release beat locally starting Direct
at more than one checkpoint?
[C103](column/00103-wait-for-evidence/README.md) found an advantage
at 768 and 896 on 192 fresh layouts. The original advantage
at 640 failed to repeat. Can a temporary direct table reduce
live errors enough to pay for the delay? What if an upper
answer can hide a lower change?
[C105](column/00105-visible-changes/README.md) learned where
silence is reliable. All 3,162 accepted silent lessons were
valid. Ten rules remained tied and wrong. Can a small memory
per partner context recover missed evidence at less cost than
direct prediction?
[C107](column/00107-context-bits/README.md) corrected 14 wrong choices,
yet direct lookup still made just 21 errors against 446. Three
lower rules were ambiguous even in the full teaching history.
Would a second subscriber resolve those ties? Can the learned
detectors help when combined in new ways?
[C109](column/00109-recombine-detectors/README.md) found a lead over
relearning with 32 reports and a reversal by 64. Can a
reader ask for one distinguishing example on a tie and
separately detect missing information?
[C110](column/00110-request-examples/README.md) resolved 1,015 wrong
ties versus 292 at random. A disagreement always leaves
one side correct. When should unanimous failures trigger
a request for raw inputs?
[C111](column/00111-request-input/README.md) solved all 84 flagged
tasks on fresh layouts. The benefit disappeared without
experience memory. How far can we shorten that history?
[C112](column/00112-recent-history/README.md) recovered 90%
with the first 21 records if the reader chose its own
questions. Does that small buffer transfer to new layouts
when more detectors have lost distinctions?

**Equally valid groupings.** [C86](column/00086-shared-pairs/README.md)
learned both layers from only upper reports. On 8602 different
groupings tied in accuracy and used the same minimum number of
senders. When the next computation is unknown, do the two
solutions transfer equally? [C88](column/00088-transfer-pairs/README.md)
found a tie across balanced tasks. Selecting by conflicts
beat both overall but hurt on every strict selection when
neither fit after eight reports. Can crossing the two solutions
supply the missing third grouping? [C91](column/00091-crossed-pairs/README.md)
did this for all 35 readers with two distinct groupings. We
supplied the wiring. In 583,240 ties on the missing grouping,
a perfect new route lost priority. Can a learner choose one
extra observation that distinguishes the remaining forecasts?
[C94](column/00094-asking-once/README.md) chose by
disagreement and beat random 7.50% to 9.40%. When no route
could represent the task, asking hurt. Can conflicts on every
route prompt a request for a new input instead?
[C99](column/00099-borrowed-pair/README.md) reduced error
on unrepresentable tasks to 24.46% versus 29.49% with a random
message. Opening the chosen message from the start reached
8.85%. Can the system discover useful requests earlier without
the address rule or the full cost?


**Partly answered on 27 December.** [C33](column/00033-frozen-tiles/README.md)
solved 1,536 trials across four new orders. All 1,536 swaps followed the donor. Symbols
identified the steps. The selector chose between supplied groups and the first
group was always correct. [C35](column/00035-balanced-groups/README.md)
varied meaning and order independently. The selector solved all 6,144 longer
forecasts. [C36](column/00036-discover-groups/README.md)
removed the list, lengths and start positions. Both methods recovered all four
groups on each seed with balanced six-action exploration. [C37](column/00037-uneven-exploration/README.md)
sampled with replacement. Pooled found all groups by 256 trials, Separate
matched at 640 and lost one by 1,280. [C38](column/00038-limited-memory/README.md)
retained every correct candidate it admitted in four slots.

**Partly answered on 28 December.** [C60](column/00060-early-admission/README.md)
halved the interval at fixed replacement count. The wait fell to
121 trials from 232. At 640 every target had a slot but two lost
to short histories. [C62](column/00062-vote-age/README.md)
tried requiring 64 observations before a candidate can win.
It reduced reversals but delayed seven of eight first wins on
fresh streams and hurt transfer on both. Pause this test until
we can justify different costs for those two failures.

[C39](column/00039-recursive-actions/README.md) reused the four C37 maps
as actions. Both seeds solved all six new cues while raw histories solved
seven of twelve across seeds. The task always aligned credit to the learned
calls. [C40](column/00040-group-boundaries/README.md) shuffled
the six lengths. Recovery lagged at 256 trials and matched at 640. The
37.8% of trials that retained the hidden span and call count supplied
almost all the final winning correlation. [C41](column/00041-shifted-cuts/README.md)
moved every interior cut one step. Only one of twelve cue cases passed
and transfer fell below individual moves. [C42](column/00042-learned-cuts/README.md)
learned the cuts on 99.72% of first-seen ambiguous paths with the piece
count known. It led random cuts on early discovery and tied on transfer.

[C43](column/00043-unknown-count/README.md) hid the fixed count. On
first appearances it inferred the correct count 79.64% of the time and
all boundaries 62.09% of the time. It solved every transfer. Always
guessing six would get every count right on these streams.

[C44](column/00044-variable-count/README.md) balanced five, six and seven
groups within each raw length. Its frozen parser got 382/384 counts
versus at most 338 using letter totals alone, even with hindsight.
[C45](column/00045-matched-moves/README.md) held move totals fixed and
recovered both splits in 99.43% of pairs under balanced scoring. All
three errors repeated C44's merge of `BA BA AB` into `BAB AAB`.
[C46](column/00046-split-effects/README.md) compared the strongest
split with averaging. It fixed 922 edits on previously unused strings
on one seed and tied on the other. Both readings always executed the
same moves. The generator allowed only the first spelling.

[C47](column/00047-ambiguous-context/README.md) made both readings legal.
On edits with conflicting outcomes, a noisy earlier order raised accuracy
from 50% to 67.99%. It flipped the choice on all 389 strings where it
carried no information. [C48](column/00048-cue-reliability/README.md)
learned near-even odds there with all practice. On unfamiliar patterns
only one seed beat fixed 75% confidence. Without the neutral family,
two rules agreed on every usable practice example.

[C49](column/00049-practice-selection/README.md) chose examples
where plausible explanations disagreed. This beat random practice on
both logs at 32 and 64 useful bits. It also covered more families and
screened about four times as many candidates at 64.

[C50](column/00050-family-balance/README.md) visited all seven
available families in seven questions. It beat random practice at
32 and 64 on both logs, yet selecting disagreements still did better
with full access. The comparison was mixed on excluded families.

[C51](column/00051-borrowed-curiosity/README.md) exchanged questions
between learners with independent answers. Both pairs had lower
average error with their own questions at 32 and 64 with full access.
One learner did better borrowing. Excluding entire families gave
mixed results.

[C52](column/00052-fresh-pairs/README.md) redrew both streams for
32 pairs. At 64 questions own selection helped 31 pairs on average
and 54 of 64 learners. The gain shrank by about two thirds when
each test family was excluded.

[C53](column/00053-shared-questions/README.md) found that sharing
56 choices cut distinct requests by 10.2% with full access. The
increase in mean Brier was 0.000608 and its interval crossed the
0.0005 tolerance. With each test family excluded, both ways of
sharing met the average tolerance.

[C54](column/00054-cell-curiosity/README.md) moved the question
to a stream of noisy fields and eight trainable cells. Spacing
eight private choices helped on one seed and hurt on the other.
Random practice beat shared and independent disagreement on joint
Brier at both planned checkpoints on both seeds. The timing test
on C53's original fixed pool remains open.

[C55](column/00055-random-exploration/README.md) recovered C54's
missed pattern with either 16 initial random choices or one random
choice every fourth step. Periodic beat Warmup on final Brier and
Random beat both on the same two seeds. Periodic made more correct
top choices than Random. [C58](column/00058-live-practice/README.md)
replicated the early gain on both fresh seeds, then found a reversal
at 4,096.

**Diagnosed on 28 December.** [C56](column/00056-prototype-swaps/README.md)
crossed prototype locations and votes at 16 and 64. Changing votes
alone broke 515 of the 607 lost answers on seed 42 left pattern 1.
On seed 43 neither change alone explained a majority of losses.

**Partially answered on 28 December.** [C57](column/00057-practice-frequency/README.md)
recovered 339 of 607 lost answers with inverse exposure weighting
at fixed evidence. It kept 1,574 of 1,652 newly correct pairs.
Only Shared passed the combined quality checks on both seeds.

**Tested on 28 December.** [C58](column/00058-live-practice/README.md)
used adjusted votes to guide practice and lost to Shared on early
joint Brier. [C59](column/00059-practice-timing/README.md)
tested Periodic through 64 then Random. Most initial advantages
became shared successes by 4,096. What caused Random to lose
recognition of right label 3 temporarily on seed 44 despite
more examples? Compare votes and locations as in C56.

Transfer to new combinations of signs in word-count differences
remains open.

[Recursive composition protocol](REUSABLE_PREDICTORS.md#4-recursive-composition)

## Which predictors can be removed or shared?

**Proposed for later.** After pruning an underperforming sibling, does its parent
still help when it has only one child? Compare keeping and [bypassing the intermediate
node](BRANCHING.md#bypass-a-node-after-pruning) on exactly the same returns. Check
both routing and protection from harmful updates.

When two nodes usually fire together, can [one Transformer serve both paths](BRANCHING.md#share-one-transformer-between-branches)?
Try each substitution before merging. Test rare disagreements, different contexts
and subsequent learning through each branch. Measure storage and actual calls separately.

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

## Can a second plane choose its own endpoints?

**Open · 28 December 2026.** [C113](column/00113-patch-logic/README.md)
solved every held comparison with supplied connections. A linear patch
sender also worked. Can a visual cue select the right pair when the same
image requires different answers? Withhold new pairings and shuffle
requests without changing their frequency.

## What survives the oldest block summary?

**Open · 28 December 2026.** [F143](llm-fundamentals/00143-crossed/README.md)
retained an entire block repeating one digit. Erasing summaries
removed this ability but barely affected TinyStories in separate fits.
How far can we shrink the cue and add distractors? Match Dense and
Local, and require evidence of actual use on longer coherent text.
[F144](llm-fundamentals/00144-graph/README.md) saved 26.7% of Cross
time by capturing the whole update. Can a more efficient memory layout
close the remaining 15.4% gap at 8 × 2,048 without changing logits?

## Isolated access or confusion about order?

**29 December 2026.** [F145](llm-fundamentals/00145-rare-cue/README.md)
found that Dense often returned one of the two digits but did not
reliably return the first. Can it copy one with no distractor, or one
when the second has a different alphabet? Qualify each separately.

## Does the candidate list conceal a bad address?

**29 December 2026.** [C114](column/00114-cue-endpoints/README.md)
exposed a 25-point drop on held side questions by admitting diagonal
routes. Can competing against all routes without seeing any diagonal
requests correct the individual addresses?

**Updated 29 December.** [C115](column/00115-all-endpoints/README.md)
fixed the shortcut in both the archived and fresh scenes. Can a third
reader combine two frozen comparisons for new pairs of questions?

## Does the rare detail need a curriculum?

**29 December 2026.** [F147](llm-fundamentals/00147-typed-cue/README.md)
passed all four pilot levels but Dense missed the clean singleton at
start 1471. At equal total practice, does gradually removing copies
help more than extra direct training? Recheck the weak start.

## When can the old selector learn again?

**29 December 2026.** [C116](column/00116-recursive-reuse/README.md)
lost one start with joint updates. Does delaying selector updates until
the third reader works preserve the addresses? Can a later change to
the address mapping still be learned?

## Does the lower rate last?

**29 December 2026.** [F148](llm-fundamentals/00148-rate-check/README.md)
supported a fivefold rate reduction in one 20,000-update Dense test.
Can both attention paths reach 100k reliably? Can bounded query and key
scales make the original rate usable?

## Is apparent quality at a fixed clock stable?

**29 December 2026.** [F146](llm-fundamentals/00146-story-depth/README.md)
found a temporary Cross recovery at six minutes in one fit. On a
healthy schedule do pooled summaries help recover a detail from
an older passage? Use a disjoint pair of name interventions in F152.

## Are temporary route failures an optimizer effect?

**29 December 2026.** In [C117](column/00117-release-selector/README.md)
delayed release damaged all four selectors temporarily. Can a smaller
step prevent the loss while allowing real adaptation to a new mapping?

## Does repetition need an order?

**29 December 2026.** [F150](llm-fundamentals/00150-thin-cue/README.md)
used 29.4 times as many visible answer bytes during gradual thinning.
Does shuffling the same exposures work equally well?

## Can protected addresses still adapt?

**29 December 2026.** [C118](column/00118-selector-rate/README.md)
preserved addresses on the C117 inputs. Does a smaller step keep
the unaffected corners accessible while two meanings change?

## Which stability check lasts for 100k updates?

**29 December 2026.** [F149](llm-fundamentals/00149-story-rate/README.md)
failed at different times on Dense and Cross. Do smaller steps
suffice for both, or is bounding the attention scores necessary?

## Does controlled attention scale remain useful at long budgets?

**29 December 2026.** [F151](llm-fundamentals/00151-qk-scale/README.md)
rescued both 20k fits with a time penalty. Is a 100k fit stable,
and does the added work erase the speed advantage at longer lengths?

## How many individual answers identify a changed meaning?

**29 December 2026.** [C119](column/00119-selector-swap/README.md)
solved rekeying with 256 answers at a known change. Can the system
detect a change and retarget a frozen reader with one label per step?

## How much of the ordering benefit is recent practice?

**29 December 2026.** [F155](llm-fundamentals/00155-cue-order/README.md)
showed different transfer at equal exposure before singleton training.
Give all three orders an identical last 120 batches at 16 copies.
Does the earlier order still matter?

## Can a distant name influence predictions in natural text?

**29 December 2026.** [F152](llm-fundamentals/00152-story-name/README.md)
reconstructed paired inputs but had no healthy full reference.
Apply this probe to healthy normalized readers with verified decoding.

## Why did one Cross fit lose track of the characters?

**29 December 2026.** In [F154](llm-fundamentals/00154-story-small-rate/README.md)
the stable grouped fit changed little after erasure. Does normalized
attention improve the likelihood and use of earlier names? Check a full
attention version with the same grouped projections to isolate the cause.

## What if the contradiction came from an incorrect answer?

**29 December 2026.** [C120](column/00120-selector-online/README.md)
eliminated permutations permanently on one error. Does accumulating
soft evidence preserve correct meanings when some answers are wrong?
Separately, can an unresolved map supply a better immediate answer?

## What if a visual mapping returns?

**29 December 2026.** [C121](column/00121-selector-noise/README.md)
assumed one shared change and known, independent feedback noise.
Would a recurring transition prior help after a second hidden switch?
Measure false alarms, delay, continuous protection and reacquisition.

## How much channel mixing is needed?

**29 December 2026.** [F156](llm-fundamentals/00156-story-normalized/README.md)
favored full channels with pooled history. Does this hold at 8,192?
Grouping reduced both connectivity and capacity. Could a narrower
fully mixed control retain quality at the same number of parameters?

## Can exact old positions survive compression?

**29 December 2026.** [F158](llm-fundamentals/00158-normalized-name/README.md)
saw both pooled readers drop from perfect nearby controls to zero
distant pairs. Can a bounded number of exact tokens per range restore
the signal without a quadratic search?

## Can we keep the update advantage in generation?

**29 December 2026.** [F159](llm-fundamentals/00159-normalized-cost/README.md)
found 1.50× the training throughput from pooling at 8k. How much
of that survives incremental cache maintenance and sampling?

## Which training schedule fits the actual time available?

**29 December 2026.** [F157](llm-fundamentals/00157-story-normalized-long/README.md)
gave Cross a six-minute lead despite a deficit after 100k steps.
Would it keep the lead if both models annealed to their endpoint
within the same fixed number of minutes?

## What survives in compressed keys and values?

**29 December 2026.** [F160](llm-fundamentals/00160-summary-content/README.md)
recovered most of the erasure cost with unrelated summaries.
Does keeping keys fixed and replacing values alone recover as
much, even at opportunities to copy one identifiable fact?

## Which exact positions would a sparse reader choose without capitalization?

**29 December 2026.** [F162](llm-fundamentals/00162-name-landmarks/README.md)
used a strong clue. Can a causal selector without spelling rules
recover paired names and unrelated facts while preserving general
prediction, if it has to learn using the restricted input from scratch?

## Does the start of a sequence weaken copying?

**29 December 2026.** [F163](llm-fundamentals/00163-prefix-keys/README.md)
found much lower far Dense name counts for stories starting with
the name. Shift the same prefix by adding neutral preceding context
without changing the gap. Control for the extra context and block offset.

## Will exact keys work better if training includes them?

**29 December 2026.** [F164](llm-fundamentals/00164-sparse-layers/README.md)
needed three full layers to preserve ordinary loss in the frozen model.
Can Tree learn to read a few extra exact keys alongside its summaries
at a fixed per-range budget? Check both random and targeted keys.

## How much can local training explain?

**29 December 2026.** [F161](llm-fundamentals/00161-tree-long/README.md)
still led Dense in every held block when the older summaries were
zeroed. First apply the paired name test to the 8k starts. Next
compare a trained local-only reader with fixed empty slots against
Tree at equal exposure. Exchange summaries between unrelated stories
at matching positions. Stacked local layers can still propagate
information across several blocks.

## Does changing partners earn its cost on real bytes?

**29 December 2026.** [F165](llm-fundamentals/00165-channel-cost/README.md)
made fixed pairs the fastest wide control. Compare Cycle and Fixed on
the same starts. Would a compact dense model at the same parameter
budget learn faster than either? Keep the full causal context.

## Can increasing local fan-in recover the quality gap?

**29 December 2026.** [F166](llm-fundamentals/00166-channel-stories/README.md)
found that doubling the total width of Cycle barely helped the
first start. Test 256-wide groups and varying the exchange schedule
at equal parameter count. Keep story recall as a separate outcome.

## Where can width help at a fixed parameter count?

**29 December 2026.** [F167](llm-fundamentals/00167-channel-budget/README.md)
found no joint gain in ordinary prediction and time with
wider grouped channels. Test a frozen earlier-name choice and
novel spellings. A useful skill missing in compact Dense could
still justify keeping width.

## Can a reader follow an unseen spelling?

**29 December 2026.** [F168](llm-fundamentals/00168-channel-names/README.md)
found strong use of earlier names by several full-context
readers including Fixed. Compare unfamiliar names on the same
prefixes. Check both candidate directions and exclude the
strings from both training draws.

## What causes the schedule reversal at 1,024?

**29 December 2026.** [F169](llm-fundamentals/00169-channel-groups/README.md)
found a 0.047 loss increase on one start and a 0.050 decrease
on the other from changing partners once per layer. Initialization
and training rows both varied across starts. Cross those two factors
before attributing the reversal to either.

## Does recognizing a name permit generating it?

**29 December 2026.** [F170](llm-fundamentals/00170-channel-transfer/README.md)
found 216 and 221 of 225 invented pairs for compact Dense
and 205 and 196 for Cycle. Try an independent set of spelling
pairs and generate the second name without restricting the
answer choices. Report spelling errors and missed name positions
separately.

## Does the grouped speedup survive similar prediction quality?

**29 December 2026.** [F171](llm-fundamentals/00171-channel-latency/README.md)
found faster decode for Dense 512 than Cycle, but that Dense
reader predicted less accurately than Cycle256. Time Cycle256
against Dense 768, which had slightly lower loss with a similar
parameter budget.

## Can a narrow residual stream still benefit from crossed feedforward maps?

**29 December 2026.** [F172](llm-fundamentals/00172-channel-neighbors/README.md)
showed that carrying a wide stream costs time and KV memory.
Try keeping ordinary attention at width 768 and change only the
two feedforward products. Compare against unchanged Dense 768
and a further narrowed parameter control. Recheck name pairs
and cached latency before expanding training.

## Can compact Dense beat Cycle when it also gets 743 seconds?

**29 December 2026.** [F173](llm-fundamentals/00173-channel-clock/README.md)
found the lowest next-byte loss for Cycle on both starts at
width 2,048. [F167](llm-fundamentals/00167-channel-budget/README.md)
measured about 135 seconds per 20k updates for Dense 768.
Rerun that control from scratch on the same two GPU clocks.
Plan for over 100k updates and check the extended data permutation
for overlap. Include new name spellings before treating any
byte-level gain as a narrative memory improvement.

## Can a searchable tree preserve ordinary language loss?

**29 December 2026.** [F174](llm-fundamentals/00174-search-routes/README.md)
retained much of the head output when rejected nodes contributed
their means. Apply these decisions in every layer. Compare Recent
and Mean with the same multiplicity correction and test recall separately.

## Which layer loses information when search replaces full history?

**29 December 2026.** [F175](llm-fundamentals/00175-search-reader/README.md)
missed the 0.05 tolerance on both starts despite beating recency.
Use a full layer only as a diagnosis. Then replace the expensive
rescue with bounded access to similar information.

## Does layer two need a richer summary of each skipped region?

**29 December 2026.** [F176](llm-fundamentals/00176-search-layers/README.md)
found layer two to be the strongest single restoration.
Compare partitioning only its skipped groups in time against
partitioning by key similarity. Keep exact selection unchanged.

## Can recorded attention rows predict which search designs transfer?

**29 December 2026.** [F177](llm-fundamentals/00177-search-groups/README.md)
showed that different groupings helped next-byte prediction.
Isolate single heads by saving their inputs and dense reference.
Compare row reconstruction and value output, then check complete
readers for the most promising methods.

## How long can a search path be reused if every query gets its own weights?

**29 December 2026.** [F178](llm-fundamentals/00178-attention-replay/README.md)
found similar peak retrieval with a one-step lag, but high
output error. Reuse only the selected intervals while scoring
with current queries. Compare aligned tile sizes and test the
largest viable size through all layers.

## Does amortizing search improve actual throughput at useful quality?

**29 December 2026.** [F179](llm-fundamentals/00179-attention-sharing/README.md)
cut index probes by a factor of 32. The same keys and summaries
still contribute to every query. Compare end-to-end prefill with
identical inputs and an efficient dense control.

## Does spending more reads help when search is uncertain?

**29 December 2026.** [F180](llm-fundamentals/00180-search-tiled/README.md)
missed the recency requirement on one start. Measure how the
output improves as summarized regions give way to exact leaves.
Check the dense endpoint, equal-cost controls and actual timing.

## Can a varying number of reads beat a constant read budget?

**29 December 2026.** [F181](llm-fundamentals/00181-search-speed/README.md)
observed a speed cost for richer summaries. Try progressive
opening on saved attention inputs, test exact reconstruction and
base the next budget decision only on information already read.

## Which heads benefit most from more reads on this query?

**29 December 2026.** [F182](llm-fundamentals/00182-attention-budget/README.md)
reduced average error with each budget increase, but individual
queries could regress. Compare online signals with a constant split
and the best fixed allocation on a separate passage.

## Does a learned distant fact survive approximate lookup?

**29 December 2026.** [F183](llm-fundamentals/00183-attention-allocate/README.md)
measured a head-output proxy. Establish a full reader that can
answer paired questions about two remote records, then test whether
the search finds the requested value and whether the reader uses it.

## Does local order unlock long-range association?

**29 December 2026.** [F184](llm-fundamentals/00184-search-bind/README.md)
showed that a reader can use a distant digit without recovering
which letter preceded it. Give each input a fixed previous-byte
contribution and compare a delay of two.

## Can the final question steer a sparse lookup?

**29 December 2026.** [F185](llm-fundamentals/00185-search-shift/README.md)
qualified two readers. A tile chosen before the question
cannot react to it. Test one fresh final lookup while keeping
earlier states fixed. Compare known record locations and Full.

## How far back must a more expensive lookup begin?

**29 December 2026.** [F186](llm-fundamentals/00186-search-lookup/README.md)
missed 25 groups on each probe even after restoring final attention
on one start. Increase the exact suffix from one byte to both
question bytes, then longer spans. Compare earlier recomputation
with access to exact leaf locations.

## Can preserving an outlier reduce the need to reopen the past?

**29 December 2026.** [F187](llm-fundamentals/00187-search-suffix/README.md)
needed up to 1024 restored positions for perfect answers in this
grid. Preserve a representative exception and average the rest.
Check against time subdivisions and random exceptions at equal
summary counts.

## Do rare key directions help ordinary language?

**29 December 2026.** [F188](llm-fundamentals/00188-search-exception/README.md)
qualified synthetic retrieval with two conspicuous records.
Measure actual text loss on unadapted pretrained weights, with
the same local and shared routes and matched summary slots.

## Can a learned message reconstruct ordered language states?

**29 December 2026.** [F189](llm-fundamentals/00189-search-transfer/README.md)
showed that the contents of a summary matter beyond the
number of entries. Test the [learned summaries plan](LEARNED_SUMMARIES.md)
using a separate decoder and unchanged source model.

## Can a new recipient recover what the sender stored?

**29 December 2026.** [F190](llm-fundamentals/00190-latent-message/README.md)
trained a matched encoder and decoder on vector MSE. Give a
separate model only the code. Ask for eight source bytes, include
unseen sequences and verify the effect of exchanging messages.

## How many bits does an ordered summary need?

**29 December 2026.** [F191](llm-fundamentals/00191-latent-recipient/README.md)
used 256 FP32 coordinates to describe eight states. Test lower
precision against both readouts and charge shared tables separately.

## Can a learned description change one word in isolation?

**29 December 2026.** [F192](llm-fundamentals/00192-latent-bits/README.md)
recovered whole messages at several precisions. Try a fixed
message difference across different phrases, alone and together
with another independently measured change.

## Can word edits compose after every source is readable?

**29 December 2026.** [F193](llm-fundamentals/00193-latent-edits/README.md)
failed the direct check on big cat. Repeat with alternative
pairings, leaving the original failure visible.

## Where are letters mixed across a word boundary?

**29 December 2026.** [F194](llm-fundamentals/00194-latent-pair/README.md)
returned ned wog. for new dog. 295 times. Use identical prefixes,
matched direct and reconstructed state probes and per-slot errors
to isolate loss in the source, compressor or supervised reader.

## Can a preserved key make an 8K Tree follow names?

**29 December 2026.** [F195](llm-fundamentals/00195-tree-recall/README.md)
saw no paired advantage from means alone. Train matched time, random and key-based alternatives and erase the summaries.

**Resolved for the tournament · 29 December 2026.** [F202](llm-fundamentals/00202-branch-long/README.md)
beat the random survivor but kept only 13 and 14 of 128 medium pairs.
The separate capital-priority training idea remains open.

## Can a reader select the right four states?

**29 December 2026.** [F200](llm-fundamentals/00200-summary-history/README.md)
found 92/128 strict successes when the first mention was known and zero with a random interval. Test adaptive retrieval with no privileged positions.

**Partial answer · 29 December 2026.** [F218](llm-fundamentals/00218-summary-detail/README.md)
got 26 using the child messages and 26 when scanning raw states for
selection. A known address got 92. Check unpredictable first locations.

## Can memory focus on rare events after lossless visual transport?

**29 December 2026.** [V486](visual-motor-agent/00486-cursor-memory/README.md) lost every overlap in full paired vision on reversals. Try retaining lossless patches on identical histories and then compare memory allocation.

**Resolved on the original recordings · 29 December 2026.** [V487](visual-motor-agent/00487-cursor-patches/README.md)
kept both orders on all 288 mazes with shared slots versus 144 with
a fixed split. Even the entire lossless record fit the reserved bytes.

## Will a shared budget ignore irrelevant visual changes?

**29 December 2026.** [V487](visual-motor-agent/00487-cursor-patches/README.md) retained both orders on every maze using a pixel score, but the direction lamps alone reveal when the bursts occur. Add unrelated flashes.

**Resolved for median filtering · 29 December 2026.** [V488](visual-motor-agent/00488-cursor-flash/README.md)
passed all 288 mazes with isolated flashes and none when the flash
lasted as long as the command. Duration alone was insufficient.

## Can delayed grouping improve the actual answer?

**29 December 2026.** [F203](llm-fundamentals/00203-attention-idle/README.md)
matched the immediate final result. Compare regrouping by key similarity with the cheaper chronological means.

**Partial answer · 29 December 2026.** [F207](llm-fundamentals/00207-attention-content/README.md)
reduced tail error but increased aggregate late error on both starts.
Test the utility of an idle job on downstream prediction before
measuring how much maintenance fits in the background.

## How many candidates must survive before opening the right slot?

**29 December 2026.** [F205](llm-fundamentals/00205-exception-budget/README.md)
showed that QueryFixed already retained every eligible top key. Measure the cost of expanding the bank before changing the final quota.

## Which same-duration observations matter to a later question?

**29 December 2026.** [V488](visual-motor-agent/00488-cursor-flash/README.md) showed that median ranking could not handle distracting and useful events of equal duration. Test whether a query can recover either type from retained records.

**Resolved for pixel access · 29 December 2026.** [V489](visual-motor-agent/00489-cursor-index/README.md)
restored every pixel with a reversible index. Whether a learned
reader can use a later question to select the relevant event is open.

## Which old entries sustain ordinary text after narrowing attention?

**29 December 2026.** [F210](llm-fundamentals/00210-span-probe/README.md)
kept most medium names through one wider fourth layer, but ordinary loss rose sharply. Compare raw anchors, vote counts and content before expanding the window.

**Partial answer · 29 December 2026.** [F223](llm-fundamentals/00223-fold-front/README.md)
met the ordinary, medium and speed tests with more detail near the
window. Verify the same budget on late prompts and check memory use.

## Can observations trigger a few exact reads without being told when?

**29 December 2026.** [F212](llm-fundamentals/00212-prompt-retry/README.md)
did well after learning the first byte from the supplied continuation. Test a strictly causal trigger with the same budget displaced and split the score by whether initials differ.

**Partial answer · 29 December 2026.** [F216](llm-fundamentals/00216-prompt-auto/README.md)
triggered on capitals and preserved early names at an ordinary
language cost. Test how to reserve part of the same budget for later.

## Can a more faithful index select the right stored states?

**29 December 2026.** [F204](llm-fundamentals/00204-summary-query/README.md)
recovered 16 of 128 pairs with predicted addresses, far below 92 with supplied ones. Give the same selector child messages or original states and isolate address quality.

**Resolved for the tested addresses · 29 December 2026.** [F218](llm-fundamentals/00218-summary-detail/README.md)
raised strict wins to 26 with the child messages. A raw scan tied
that count. Neither came close to a known location.

## Can a causal trigger keep its budget useful late in an input?

**29 December 2026.** [F216](llm-fundamentals/00216-prompt-auto/README.md)
spent 704 of 832 requests in the first quarter, none in the last. Track the fraction of targets reached by quarter. Check the effect on later predictions after each burst.

## How many original states must the learned memory reopen?

**29 December 2026.** [F218](llm-fundamentals/00218-summary-detail/README.md)
found more correct addresses with a finer index. Compare several spans with one contiguous window, a fixed opening read and transferred choices at equal bytes.

**Partial answer · 29 December 2026.** [F222](llm-fundamentals/00222-summary-budget/README.md)
got 67 with four disjoint reads and 77 with eight. Eight was the
first tested setting to meet the practical criteria. Search cost and
the first-page bias still need separate controls.

## Can an early hierarchy keep its own state while the last layer requests details?

**29 December 2026.** [F219](llm-fundamentals/00219-native-retry/README.md)
gave stronger name rankings and lower correct-name costs with a final-layer request than with full reads throughout. Test late evidence and ordinary text with the same native weights.

**Resolved for the supplied timing · 29 December 2026.** [F224](llm-fundamentals/00224-last-retry/README.md)
lost the earlier benefit after a real prefix. [F225](llm-fundamentals/00225-bridge-retry/README.md)
recovered some far names on Bridge while harming medium answers.
[F226](llm-fundamentals/00226-bridge-blend/README.md) kept most
medium answers at 10% but recovered only two and one distant pairs.

## What makes a real prefix useful to the full reader?

**29 December 2026.** [F221](llm-fundamentals/00221-name-place/README.md)
found a large improvement for Dense with actual preceding bytes and a loss with their position codes alone. Compare lengths and content while controlling the number of contributing keys. The code-only start lacks the history the model normally sees at those positions.

## Can several short reads find a name on any page?

**29 December 2026.** [F222](llm-fundamentals/00222-summary-budget/README.md)
improved from 26 to 67 strict answers with four disjoint reads and 77 with eight. Put the first mention at unpredictable locations. Compare the same disjoint selector, a cheap positional prior, transferred addresses and a known address, with equal numbers of old states and separate accounting for search.

## Does the larger band budget recover names deep in a real prompt?

**29 December 2026.** [F223](llm-fundamentals/00223-fold-front/README.md)
recovered 30 and 38 far pairs with Fold128 against Dense 33 and 41 near the start. Check shifted placements before accepting the cost of training with this operator. Measure the working buffers and reduce their peak.

[F227](llm-fundamentals/00227-fold-placement/README.md) answers the placement part. On late prompts Fold128 missed the threshold twice. Peak working memory remains open.

## Can a query add distant evidence without rewriting the local answer?

**29 December 2026.** [F225](llm-fundamentals/00225-bridge-retry/README.md)
gained distant details but lost most medium answers when the last layer was opened. Compare a separately normalized, bounded contribution with the original and fully replaced outputs. Test the same routing rule at both distances and control for positions and ordinary language effects.

**Partial answer · 29 December 2026.** A fixed probability mixture failed
[F226](llm-fundamentals/00226-bridge-blend/README.md). Test a budget
that the model has seen in training before pursuing a learned gate.

## Can a changing reader still use an immutable record?

**29 December 2026 · Proposal.** In the [append-only tree](LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader),
compare old keys and values with old latent vectors projected at read
time. Give the reader the correct address as a control. Compare the
original reader and the updated reader on the identical record, and
check access across a merge separately from changes due to learning.

## Can RAG index and retrieve a growing stream in O(n log n) total work?

**29 December 2026 · Future idea, outside the current Fold study.**
Suppose each of n steps adds a summary embedding and asks one
question. Can we keep both the writes and the reads near O(log n)
amortized work per step at fixed embedding width and result count?
Compare the [chronological tree](LEARNED_SUMMARIES.md#how-much-of-this-is-rag)
with a separate index organized by embedding similarity. Keep
duplicate occurrences and a path to their original evidence.

Count embedding and summary creation, index maintenance, searches,
reranking, background rebuilding and any rescanning as the writer
changes. Report storage and worst insertion latency separately.
Check recall against exhaustive lookup as the archive grows and
verify that retrieved evidence changes answers correctly. Distinguish
a bounded approximate search from a guarantee of exact neighbors.
A full scan on every step costs quadratic work even if insertion is cheap.

## Does remote memory help through content or attention normalization?

**29 December 2026.** [F234](llm-fundamentals/00234-forest-window/README.md)
measured severe damage after removing pooled entries. Compare a pinned prefix and a fixed substitute for the removed keys and values. Check ordinary probabilities and changed details separately.

## Can a wide first split and a narrow final search rescue deep pooling?

**29 December 2026.** [F246](llm-fundamentals/00246-path-coarse/README.md)
found that at four times the original width, starting 32 paths saved enough answers where four missed. Compare equal total key scores spent on different numbers of starts and following children at each level. Keep the same 256 stories and track exposure of the earlier name.

**Partial answer.** [F250](llm-fundamentals/00250-path-order/README.md)
spent the same 128 splits in different orders. Starting wide recovered
199 and 204 of 256 names at eightfold pooling. [F253](llm-fundamentals/00253-path-descend/README.md)
then confined later rounds to descendants of the first 32 choices with
identical paired decisions. Test full-prompt latency and ordinary text
before replacing the simpler four paths.

## Can positions beyond 8K be learned without hurting short inputs?

**29 December 2026.** [F254](llm-fundamentals/00254-path-learn/README.md)
missed the 16K Dense qualification after 1,000 native updates. Keep the original reader frozen. Learn an additive correction only for positions from 8,192 on. Check exact equivalence at 8K and require the same 16K Dense control before comparing readers.

## Does the compressed value archive help during streaming?

**29 December 2026.** [F256](llm-fundamentals/00256-path-detail/README.md)
kept every name-pair decision while storing a quantized half-difference
per sibling pair. In [F247](llm-fundamentals/00247-path-stream/README.md)
replace only the final layer's archived values with these differences.
Keep full keys. Measure allocated bytes, time per arrival and ordinary
text loss against the original online implementation. Include a long
descent where rounding errors can accumulate. Report path depth,
score changes and flips separately. The projected 26.875 MiB for
persistent keys and values at 8K still needs a measured counterpart.

## Can event roles generalize across word order?

**29 December 2026.** [F260](llm-fundamentals/00260-subword-events/README.md)
showed that reconstruction and ordinary cosine come apart. Starting with language weights is one test. Compare a separate role-sensitive readout with the original vectors, then transfer to unseen names and predicates.

**Partial answer, 30 December.**
[F261](llm-fundamentals/00261-subword-prior/README.md) still
preferred the reversed event with a language-model start.
[F316](llm-fundamentals/00316-subword-doseroles/README.md)
read handoff direction at 78.07% with a supervised readout on
the improved copier. Use unfamiliar grammar next and give the same
word two senses. Keep the alternative actors balanced and check
both fresh and frozen readouts. Include [word counts](llm-fundamentals/00315-subword-countwords/README.md)
on the category test.

[F377](llm-fundamentals/00377-subword-handoff/README.md) found a
reversal failure even when every word was recovered. With the
same name positions, it got 768/768 matched orders and 0/768 inverse
orders. [F378](llm-fundamentals/00378-subword-seller/README.md)
left transfer to unfamiliar verbs open. Test exact text and learned
representations on the same balanced actors and held-out grammar.

## How long does preserving a reader last?

**30 December 2026.** [F403](llm-fundamentals/00403-subword-generations/README.md)
found that practicing with the latest writer alone broke 199
previously correct original reads. Keeping the first broke 19.
[F411](llm-fundamentals/00411-subword-pairpractice/README.md)
broke 15 with two frozen writers. How well does one early writer
or a bounded set cover many changes and a shift in domain?
Measure [search drift](llm-fundamentals/00406-subword-keydrift/README.md)
and total writer storage alongside every archive's exact read rate.

## When should a query reach beyond a protected suffix?

**30 December 2026.** [F413](llm-fundamentals/00413-subword-freshnames/README.md)
preserved all 59 recent wins and reached 82/192 with the older view
available. It needed 1,368 logical reader positions versus 160.
How much of that gain survives at matched elapsed time? Compare exact
overlap lookup, learned search and a recent-only reader. Use ordinary
text and fresh names with near, distant and absent cues.

## Can compact search pay for maintenance?

**30 December 2026.** [F414](llm-fundamentals/00414-subword-indexbits/README.md)
saved 63.18% of serialized bytes with exact passages and a four-bit
index on a fixed bank. [F389](llm-fundamentals/00389-subword-streambank/README.md)
identified rebuild time as a separate bottleneck. Start from the
[rolling comparison](TREE_MEMORY_STUDY.md#what-would-justify-the-next-step)
before changing how the index is maintained.

## Can two search proposals recover more useful memories at the same cost?

**30 December 2026.** In [F515](llm-fundamentals/00515-recsa-closer/README.md)
the content and shuffled indexes solved 19 interrupted stories each with
only ten shared wins. Compare the better-scoring proposal across two
trees against a wider single beam at matched work. Measure actual hits,
the union of possible hits and selection losses separately. Test missing
and misleading sources before assuming that an improvement on name pairs
will carry over to ordinary reading. [Study plan](RECSA_STUDY.md#what-to-do-next).

## Can a tentative continuation guide a second memory search?

**For later · 30 December 2026.** Can a reader use a first clue to
switch between similarity and chronology, recover a missing detail
and revise its draft? Compare with searches chosen in advance at the
same cost. [Lily and the lost kite](LEARNED_SUMMARIES.md#can-a-draft-guide-the-next-memory-search).

## Can a fixed search budget travel across retrieval systems?

**30 December 2026.** [F537](llm-fundamentals/00537-recsa-selective/README.md)
admitted 48.8% of growing-bank trials and 96.8% with RareKeys. Hold questions fixed and vary just search. Test a budget calibrated on earlier unlabeled prompts from each system. Compare its allocation to the source classifier and matched random calls.

## Can one reader pass both check and use a passage?

**31 December 2026.** [F542](llm-fundamentals/00542-recsa-calibration/README.md)
showed that declining calls from unpriced evidence can lose useful reads. Check whether scoring the visible prompt in the same pass as a candidate forecast can reduce cost while retaining useful ranking and protecting missing sources.

## When should a reader copy from an old passage?

**31 December 2026.** [F544](llm-fundamentals/00544-recsa-pointer/README.md)
showed a trained pointer can help even if the original source is missing. Copying inevitably hurts absent targets. Compare learning when to abstain to changing the stored values or proposal pairs.

## Can a faster lookup preserve the exact useful candidates?

**31 December 2026.** [F546](llm-fundamentals/00546-recsa-sharedprice/README.md)
spent about 1,231 of 1,297 ms in RareKeys lookup on 128 questions. Compare an optimized posting index against the exact candidate lists, visible costs and end-to-end timing. Include index build and storage.

## Can copying avoid the loss on absent IDs?

**31 December 2026.** [F549](llm-fundamentals/00549-recsa-repeatread/README.md)
found that the copy head lost .022753 bits per nonmatching ID on present RareKeys questions. Check whether visible evidence can protect absent answers while retaining useful exact matches.

## Can frequent index updates keep the savings?

**31 December 2026.** [F550](llm-fundamentals/00550-recsa-fastpost/README.md)
builds all inverse frequency weights once per insert batch. Change the weight lookup to compute only reached counts, then compare exact scores, live time and allocation under single inserts and batches.

## How can a growing memory bound its slowest inserts?

**31 December 2026.** [F562](llm-fundamentals/00562-recsa-livepost/README.md)
observed a 91 ms peak alongside median inserts near 16 microseconds. Separate allocator, scheduling and index costs, then compare reserved capacity with incremental resizing.

## Does reopening an introduction recover the local advantage?

**31 December 2026.** [F589](llm-fundamentals/00589-recsa-topicjoin/README.md)
held source and target fixed while changing the earlier background.
A distant passage helped substantially more after a switch, yet
prediction remained .418 bits worse per subword. In a new archive
keep the introduction accessible in both conditions. Test its value
at a supplied address before learning any links. Compare with one
wider read, a length-matched unrelated second read, and the same
local and copy predictors. Charge both calls and score intact text.

## Can continuous summaries support the same answer changes?

**31 December 2026.** [F590](llm-fundamentals/00590-memory-reader/README.md) Train a question-blind adapter on independent F314 records. Use inverse wording and check opposite clause order separately.

## Can isolated content targets preserve assignments?

**31 December 2026.** [F591](llm-fundamentals/00591-memory-bridge/README.md) Supervise the four content embeddings of each compact record without any questions. Compare the resulting continuous messages, a known alphabet and the compact text control.

## Can a learned interface survive paraphrases and new questions?

**31 December 2026.** [F592](llm-fundamentals/00592-memory-ground/README.md) Freeze F592 and change the question, record wording and clause alignment. Require text controls and check whether matching unordered pairs improves search.

## Can a word selector learn roles without lexical targets?

**31 December 2026.** [F593](llm-fundamentals/00593-memory-transfer/README.md) Train a local word selector on one surface form with either answer labels, reader probabilities or known lexical targets. Keep both records isolated and test unfamiliar phrasing.

## Will a conclusion written before a later event survive reuse?

**31 December 2026.** [F594](llm-fundamentals/00594-memory-objective/README.md) Store a conclusion before receiving a new observation. Ask where both objects are now and change each mapping separately.

## Can two events teach a useful shared key by co-occurrence?

**31 December 2026.** [F595](llm-fundamentals/00595-memory-reuse/README.md) Test whether co-occurring words can teach an address without any word targets. Compare shuffled adjacency, a counting rule and entirely new vocabulary.

## Which of the local keys survives a growing versioned archive?

**31 December 2026.** [F596](llm-fundamentals/00596-memory-covariance/README.md) Try online insertion and lookup under changing word order and repeated keys. Compare discrete and projected binding keys with a direct clause rule.

## Will indexed recall preserve the reader after an interruption?

**31 December 2026.** [F597](llm-fundamentals/00597-memory-index/README.md) Issue the latest association as a real memory after intervening events and measure frozen reader answers, including misses.

## Can compact stored roles survive interleaved writes?

**31 December 2026.** [F598](llm-fundamentals/00598-memory-recall/README.md) Test whether a predicted name can fetch a changed schedule and improve the next answer.

## Did the helper actually follow the intended record?

**31 December 2026.** [F599](llm-fundamentals/00599-memory-repair/README.md) Check whether the same six coefficients still work on three, four and eight choices, and measure the first choice directly.

## Can a greedy route detect when a summary is insufficient?

**31 December 2026.** [F600](llm-fundamentals/00600-memory-width/README.md) Test a linear scan of the summaries on fresh six-box questions, including missing matches and conflicting cues.

## Do summaries preserve who gave a box to whom?

**31 December 2026.** [F601](llm-fundamentals/00601-memory-insufficient/README.md) Reverse subject and object while holding the word bag fixed. Compare pooled summaries with a frozen reader that records semantic roles.

## Can an inferred role survive a second transfer and an interruption?

**31 December 2026.** [F602](llm-fundamentals/00602-memory-transfer-roles/README.md) Combine the F602 role writer with F599 versioned lookup on an interleaved stream. Hold out transfer verbs and include absent and conflicting evidence as in F601.

## Can a frozen reader choose which memory to open next?

**31 December 2026.** [F603](llm-fundamentals/00603-memory-transfer-history/README.md) Let frozen Qwen choose the next read from a natural question. Preserve the journal and compare with the scripted path, correct evidence and memory off.

## Can a clearer summary restore the missing ownership roles?

**31 December 2026.** [F604](llm-fundamentals/00604-memory-reader-choices/README.md) Keep addresses fixed. Compare a sentence with labeled before and after fields. Swap values and order independently and check ambiguous questions.

## Can the reader compose a time and a requested property?

**31 December 2026.** [F605](llm-fundamentals/00605-memory-role-display/README.md) Let Qwen choose a time and a property from the question. Execute these choices explicitly and test unfamiliar combinations with independent paraphrases.

## Can answering a concrete example reveal what to retrieve?

**1 January 2027.** [F606](llm-fundamentals/00606-memory-question-program/README.md) Ask the question about a miniature fictional history, then map the answer back to a request. Change the fictional facts and check new wording.

## Can we pick up an interrupted story without an explicit address?

**1 January 2027.** [F607](llm-fundamentals/00607-memory-concrete-queries/README.md) Retrieve an earlier TinyStories passage from the returning fragment alone. Change one earlier name and demand the right evidence and answer in both versions.

## Can short notes identify the earlier activity from the returning text?

**1 January 2027.** [F608](llm-fundamentals/00608-memory-reading/README.md) Sample postings across time and reserve part of the same budget for term pairs. Let a short note compete to explain the returning text, then test answering from the note alone.

## Can a partial activity cue support a second decision after a long interruption?

**1 January 2027.** [F609](llm-fundamentals/00609-memory-note-rank/README.md) On different stories test whether a known book and a widening cue restore more of the context. Reopen four promising memories and follow a recovered name to its latest location.

## When should a reader ask for another clue or reopen another passage?

**1 January 2027.** [F610](llm-fundamentals/00610-memory-pickup/README.md) On fresh interruptions test whether asking for a longer cue or checking a fifth original near a close decision improves supported answers. Freeze each rule separately and match its extra requests and input cost against scheduled and random checks. Include absent and wrong books, paraphrases and convincing lexical decoys.

## Can a second look preserve a full chain of evidence?

**1 January 2027.** [F611](llm-fundamentals/00611-associative-memory/README.md) Ranking discarded 1,273 complete MuSiQue chains. On fresh open chains, hold the candidate pool fixed. Use a link from the first record to select the others. Compare complete support at four against a second lexical pass and shuffled links at matched cost. Can an independent cue also recover an isolated record that shares no words with the question? Check short histories before testing longer ones.

## What survives selective access to passage vectors?

**1 January 2027** · [F612](llm-fundamentals/00612-e5-retrieval/README.md) Flat E5 recovered full evidence on 633/2,417 MuSiQue questions against 307 for the notebook. With 392 complete LongMemEval successes, can a hierarchy preserve at least 90% while scoring half as many vectors? Track gains and losses separately and measure wall time. [F613](llm-fundamentals/00613-e5-tree/README.md) ruled out both width-eight trees for this target.

## Can a wider beam recover the missing sessions within budget?

**1 January 2027** · [F613](llm-fundamentals/00613-e5-tree/README.md) Eight branches missed the 90% target. Even perfect selection could keep just 349/392 existing successes. Test ten branches against eight on the same Group tree. Count retained multi-source wins, all comparisons, rebuild cost and latency. On these fixed histories ten branches can cost at most 65,000 comparisons. Can it keep 353 without dropping one-source wins?

## How much quality does one more level cost?

**1 January 2027** · [F614](llm-fundamentals/00614-e5-pairs/README.md) kept 354/392 original flat wins with chronological pairs and 365 with similarity pairs. The later direct comparison used shorter windows to fit one E5 input. A learned replacement for pair pooling at fixed cost remains open.

## Can a wider top search preserve the best passages?

**1 January 2027** · [F618](llm-fundamentals/00618-e5-octets/README.md) Four levels found all LongMemEval evidence on 388/470 with 119,168 comparisons. Three levels got 391 with 150,117 and the original scan 392 with 133,692. The first selection retained every required session but removed a previous best window on six of the eight lost successes. Test opening 44 groups of eight instead of 32, keeping 16 groups of four and eight pairs. Aim for 390/470 below 133,692 comparisons. The bound is 131,185 on these histories. How many of the six recover and how many other sessions lose their place? Keep the timing and comparison claims separate.

<!-- open memory -->
## Will bounded search and cue verification work together outside a fixed grammar?

**2 January 2027** · [F667](llm-fundamentals/00667-e5-colorcheck/README.md) Adding one predicted color token to the same role check raised rejection from 3,723 to 8,133 of 8,192 and grounded answers from 7,974 to 7,982. The color token was correct on all 4,096 records at a fixed position. The full grammar rule solved 56 more pairs. Test bounded retrieval plus verification on larger natural archives with absent or conflicting facts. Measure source coverage before judging the reader. Include matched deletions and misleading near matches. Compare the same verifier on exact and approximate shortlists.

## Can one objective serve both single passages and sets of sessions?

**1 January 2027** · [F621](llm-fundamentals/00621-e5-repair/README.md) All three changes improved held-out SQuAD retrieval but missed 390 on conversation memory. Mixed training cut lone-window wins from 64 to 2 of 64. Every method still got 46/58 on the supported subset. The held-out article task has one designated passage per question. Which part of the gap is due to several windows per record and which to multiple required records? As a separate proposal, compare both structures on matched evidence before fitting a multi-record loss. Real partial groups and a relevant lone window remain important controls. F621 mixed complete groups of different sizes.

## Can cached keys and values pay for another reasoning step?

**1 January 2027** · [Warming up the tree](CONTINUOUS_MEMORY.md#warming-up-the-tree-during-reasoning) is a proposal. First test reader-state equivalence on unchanged branches and invalidate entries after an earlier fact changes. At equal cache bytes, measure whether a repeated visit saves time and whether spending that time to revisit evidence changes answers.

<!-- open event summaries -->
## Can a parent reject mixed or repeated roles without losing real repetitions?

**2 January 2027** · [F677](llm-fundamentals/00677-event-spacing/README.md) At ten pieces, both correct events were proposed in all 13,824 cases. Sentence-guided overlap kept 12,648 pairs versus 5,356 using every window. Only lengths eight and nine met the per-stream floor. At eleven the required span exceeded one leaf. No schedule passed every length. Test a same-position role check against a learned score for complete clauses on identical candidates. Include valid self-transfers. Keep nine-position spans separate for a wider or compositional writer.
<!-- end open event summaries -->

<!-- open S4 expansion -->
## Does direct expansion recover usable children without a text round trip?

**2 January 2027** · [F678](llm-fundamentals/00678-s4-probe/README.md) The frozen S2 reader recovered 6,144/6,144 familiar transfers. A binary root using only the endpoints matched it after decoding and rewriting the middle. Joining the inner slots recovered 55.58% of transfers and zero complete windows. The original probe failed on shifted grammar. Train a direct parent on ordered child targets, then isolate overlap agreement and missing-middle practice on matched text.

## Is a name-specific failure tied to just one reader?

**2 January 2027** · [F679](llm-fundamentals/00679-s4-objectives/README.md) With S2 hidden, ordered reconstruction plus masking recovered 4,095/4,096 complete triples and 97.71% of familiar transfers. Rewriting through text recovered every triple and transfer. Agreement alone reduced missing-middle triple recovery from 93.53% to 83.57%. All 141 role errors after masking involved Billy despite perfect transfer text. Repeat the role readout with independent seeds. Replace one slot at a time and compare matched random perturbations to the systematic errors.

## Can direct expansion preserve natural word neighborhoods?

**2 January 2027** · [F680](llm-fundamentals/00680-s4-readers/README.md) Across four readers, all 631 errors after masked S2 recovery with RP involved Billy as first mention. Restoring the true first vector or rewriting from decoded words fixed every error. Changing the probe seed did not fix the bias. These readers share a design and training set. All four parents were fixed. Compare raw S2 and frozen decoder features on the open F328 cross-word galleries. Require an original signal before interpreting preservation.
<!-- end open S4 expansion -->
