# Research toolbox

Start with a problem below. Each entry describes **when to use a technique**, **how to apply it** and **what happened
when we tried it**. The linked experiments include controls, failures and variants. A result describes its own task,
training budget and evaluation. Many later comparisons used one seed.

[Research plan](REUSABLE_PREDICTORS.md) · [Worked examples](#how-the-tools-fit-together) · [Brain mechanisms](BRAIN.md) · [Research priorities](#research-priorities) · [Coverage](#coverage)

[Load the compact guide](research_tools/BRIEF.md) and all current method names with `./research brief`.
[Search from the terminal](research_tools/README.md) with `./research find "local competition" --negative`.
Use `./research experiment F94` to locate a report or `./research code "self-generated retention"` for code.
[Open questions](OPEN_QUESTIONS.md) and [decisions](DECISIONS.md) explain what still needs testing and why.

**31 December 2026** · [Test memory without old examples](#self-generated-retention-tests) · [Choose when to branch](#copying-a-learner-under-conflict) · [Recover from a shortcut](#slow-votes-and-fast-warnings) · [Check visual drift](#visual-drift-with-a-frozen-predictor)

On the research machine, open `~/data/00-START-HERE.html` for the interactive collection.
[Explore the summary tree](/home/user/data/research/2026-12-30-subword/index.html) or [read the findings](SUBWORD_STUDY.md).
The [December 28 guide](/home/user/data/research/2026-12-28/morning.html) follows a new specialist through training and tests what it remembers.
[Browse all 90 reports and demos](/home/user/data/research/2026-12-28/reports.html) for C56–112 and F106–138 or [download the offline collection](/home/user/data/research/2026-12-28.zip).

[Branch playback](/home/user/data/research/branch-playback-v1.html) follows 512 recorded updates.
[Local cells](/home/user/data/research/neighbor-cells-v1.html) illustrates how neighboring cells constrain a solution.
The [December 27 summary](/home/user/data/research/2026-12-27/morning.html) and its
[report index](/home/user/data/research/2026-12-27/reports.html) cover the previous 100 records.

## Find a tool

160 entries in 20 categories. Short links open the original reports. **S** means [sorting](thalamus-sorter/README.md),
**C** means [columns](column/README.md), **F** means [LLM fundamentals](llm-fundamentals/README.md)
and **V** means [visual motor](visual-motor-agent/README.md).
For example, [V100] opens experiment `vm-00100`.

| Problem | Tools |
|---|---|
| Which sensors belong together when their coordinates are unknown? | [Sorting signals](#sorting-signals) |
| How do neighborhoods become stable groups with useful outputs? | [Clustering and local competition](#clustering-and-local-competition) |
| How can small cells learn different rules, exchange information and abandon a shortcut? | [Learning with neighboring cells](#learning-with-neighboring-cells) |
| Can a summary keep both details and meaning? | [Copying](#practicing-unpredictable-symbols) · [Storage](#pricing-a-discrete-memory-tree) · [Old messages](#reading-messages-after-the-writer-changes) · [Related words](#finding-related-words-across-stories) · [Who did what](#testing-who-did-what-to-whom) |
| How do I reopen distant details without scanning every token? | [Searching a tree of past tokens](#searching-a-tree-of-past-tokens) · [Continuous memory](#using-a-continuous-memory-journal) |
| What changes if I restrict connections, mix tokens or change the loss? | [Transformer fundamentals](#transformer-fundamentals) |
| How much language memory do counts, tiny experts and shared representations buy? | [Predicting text with limited memory](#predicting-text-with-limited-memory) |
| Did the model ever learn the skill, retain it or just relearn it faster? | [Memory and generalization tests](#memory-and-generalization-tests) |
| How can one predictor handle words, pixels, actions and missing inputs? | [Representing observations](#representing-observations) |
| Did the encoder or decoder already lose the information? | [Vision and compression](#vision-and-compression) |
| How do I keep moving objects accurate farther into the future? | [Forecasting motion](#forecasting-motion) |
| What can recover order, missing frames or information outside the window? | [Time and hidden state](#time-and-hidden-state) |
| Which experiences should be kept and which target should be learned? | [Reward and replay targets](#reward-and-replay-targets) |
| How can the agent choose, imitate or improve a move? | [Choosing actions](#choosing-actions) |
| What can I try with a single model, with or without stored examples? | [Preserving skills in shared weights](#preserving-skills-in-shared-weights) |
| Which predictor should answer, and how do I test whether selection helps? | [Specialist selection](#specialist-selection) |
| Which weights may change, and when should a winner sit out? | [Allocating training](#allocating-training) |
| What if no specialist fits, memory is full or a model seems too small? | [Capacity and growth](#capacity-and-growth) |
| How do I keep an agent from reinforcing a loop or losing its old game? | [Learning during play](#learning-during-play) |
| Can I give a model a different move and trust the predicted result? | [Actions and consequences](#actions-and-consequences) |
| Does an accurate dream actually improve the chosen route? | [Planning with imagined outcomes](#planning-with-imagined-outcomes) |
| Can a new command mapping coexist with an old one? | [Changing the controls](#changing-the-controls) |

## How the tools fit together

### A learner meets a new source

The same story specialist won almost all the updates on two new streams. Ordinary stories improved its
forecasts [F68]. Exchanging **a** and **e** in those stories damaged its earlier skill [F74]. The fraction of
updates won gave little warning. Here is how to separate the decisions.

| Decision | Evidence to use | What can go wrong |
|---|---|---|
| Has the input changed? | [Compare recent letter transitions with older ones](#detecting-a-change-in-the-input). | Compatible stories also triggered a warning [F75]. |
| Who predicts next? | [Mix probabilities using earlier errors](#weighting-forecasts-by-past-errors). | A broken word can require a shorter history while the expert remains right [F88]. |
| Who learns now? | [Compare errors after the excerpt ends](#training-the-best-predictor). | Even the right winner can be damaged by a large update [F40] [F41]. |
| Is the old skill at risk? | [Test earlier predictions](#self-generated-retention-tests) on the same passages before and after adaptation. | Generated passages flagged all the small-change controls at the stricter cutoff [F94]. |
| Should the old model stay available? | [Compare sharing with a copy](#copying-a-learner-under-conflict) on new and earlier skills. | The benefit can be invisible on the incoming text [F82] [F85]. |

Test the last step with a [temporary copy](#copying-a-learner-under-conflict). In [F98],
deciding from recent improvement passed 9 of 12 cases. Adding a generated exam passed seven.

### A familiar task suddenly fails

1. **Check the input.** Give [vision the correct answer](#temporal-alignment-tests). In the paired command and result
   format the cursor disappeared even when the encoder received the real frames [V450].
2. **Check access to the skill.** [Test each specialist](#competition-with-a-random-challenger) on the same histories.
   The final active pair scored 5.48% on letters. A separate frozen test that ran all ten models and picked one by
   recent error recovered 75.08% without training [V391].
3. **Check retention before practice.** [Freeze and probe](#readout-probes-and-balanced-scoring), then compare
   [relearning curves](#savings-in-relearning). Faster recovery with a poor first score is evidence of savings [F20] [V242] [V409].
4. **Choose an intervention.** If another predictor already knows the answer, test [routing](#specialist-selection).
   If the task still works until an update crosses a boundary, test [pausing updates](#pausing-updates-after-a-switch).
   If the old rule needs practice, compare [stored episodes](#spaced-replay-of-stored-episodes) with
   [synthetic practice](#synthetic-replay-from-image-patches).

### A good forecast produces a bad move

The maze studies tested three components in sequence. [Dynamics](#action-conditioned-latent-dynamics) predicts the
effect of a supplied move [V473]. [Cost to go](#learned-cost-to-go) ranks true legal successors [V474].
[Search](#receding-horizon-search) combines them on imagined states [V475]. The first kept 860/864 scripted paths exact
for 32 moves. The second chose optimally 89% of the time. Together they solved just 83/288 mazes with four-move search
and a supplied Click.

What changed? Search had to consider blocked moves too. All 7,675 executed first movements had correct board
forecasts, yet a separate audit found 240 false arrivals among 1,355 claimed by four-step search [V475].
Every timeout involved a repeated state. A useful next check is to log the first repeated state and compare
the scores of the available moves there.

### A new input needs a specialist

Three different decisions arise. [Sorting](#sorting-signals) finds channels that vary together.
[A routing signature](#sparse-visual-signatures) can select a predictor for a region.
[Allocation](#refusing-poor-matches-and-reserving-a-spare) decides whether any existing weights should change.
These operations were tested separately. Combining the sorter's learned neighborhoods with the visual router remains
an open question. A fixed tile grid would give a direct control for that combination.

### Reading the measurements

- **Text** in the recent fundamentals studies means predicting the next character. Lower loss is better.
  On lowercase ASCII letters and spaces, bits per byte and bits per character coincide. Most later runs use
  excerpts with one context character and 128 targets. A visit contains many excerpts unless specified otherwise.
  Score incoming text before updating, and score old skills before any return practice.
- **Letters** are often a visual rule task. In A, letters shift right in reading order. In D, each changes in place.
  Joint accuracy requires both answers on a cell where the two histories demand different outcomes [V260].
- **Discs and Breakout** often score whether food discs or balls appear within two pixels of their true centers.
  A frame offset is the forecast horizon. Return rate in a played game is a separate measure [V119].
- **A dream** feeds predictions back without new observations. A frozen player can still receive real observations.
  In a maze, an exact board has the right cursor, target and walls [V473]. Track command accuracy, successful clicks
  and shortest finishes separately [V448].
- **A specialist** may be a masked half of one network [V199], private vectors on a shared Transformer [V295]
  or a full independent Transformer [V391]. A router is the rule that chooses among them.

## Sorting signals

[Sorter design](thalamus-sorter/SORTER.md) · [Metrics](thalamus-sorter/dev/METRICS.md)

The [thalamus hypothesis](THALAMUS.md) asks whether the same sorting rule could organize both sensory
signals and the features that cortical columns send back. It distinguishes co-firing from firing in sequence.

### Neighbor swaps and continuous drift

Recover an unknown arrangement when a neighbor list is available. Store the closest K neighbors of each unit,
then swap grid positions toward their center or move continuous coordinates toward it.

Keeping only those lists let [S1] handle a 320 × 320 grid. Two- and three-dimensional maps collapsed toward lines
in [S2], while 16 dimensions stayed stable for ten million ticks. Normalizing each dimension also kept the
coordinates spread out [S3].

### Temporal sampling and skip-gram embeddings

Find neighbors without coordinates. Sample pairs of channels, treat correlated activity as positive examples and
train separate input and context vectors against random negatives.

One random peer per tick sufficed with known-coordinate similarity. Noisy short histories failed [S4].
Normalizing the dot-product embeddings produced binary clusters [S5]. A sliding context also teaches pairs among
neighbors [S7]. *Related* [S9]

### Moving crops and a rolling signal buffer

When one image tells you too little, move the crop and compare short histories by mean squared difference. Reject
windows where almost everyone matches.

On the 80 × 80 grayscale task, 97–98% of the ten nearest embedding neighbors lay within five pixels [S10]. At 160
× 160, sampling 800 peers instead of 200 restored coverage [S12].

### Correlation of changes

When inactive sensors all look alike, score a pair by the average product of successive changes. A constant
channel contributes zero.

This filter reduced false matches but supplied fewer pairs [S11]. Check the motion regime first. Changes
worked with large jumps and struggled in several drift tests. Under smooth drift, absolute Pearson correlation
on the original signals put 98.8% of pixel neighbors within three pixels [S28].
[Motion checks with settings and durations](thalamus-sorter/tasks/00002-fsq-codes-on-the-plane.md)

### Finding neighbors when correlations reverse

When a link changes sign across regimes, take the magnitude of each window's correlation before averaging.
This recovered 64/64 hidden pairs versus 1/64 after pooling, but both found only one in a constant-density
control [S29]. If the boundaries are unknown, compare when each signal changes. Shuffle the rows together
to preserve simultaneous values while breaking their timing [S30].

Slow decoys can win just by staying quiet. Rank candidates by the Pearson correlation of their binary change
indicators. On sparse AND that adjustment recovered 32/32 pairs from zero on both seeds [S31]. With independent
fair bits, neither XOR input alone predicts the answer.

**Try a delayed grouping signal** [C65]. When input rates alternate
between 1/4 and 3/4, a bit's association with XOR changes sign.
The previous scene's majority predicts the regime without seeing
the current operands. It kept all 16 useful pairs and matched
grouping by current activity, with 63 live and zero final fair
errors versus 1,203 and 1,618 for pooling in 4,096 answers each.
With fair rates throughout, the previous majority kept no pairs.
Current activity kept ten. A partner voting on the current scene
can itself make the input useful within groups. With independent
inputs from the first scene, one partner vote still helped [C66].
The mean weaker operand scored 4.159 versus 5.431 for the third
strongest distractor. Irrevocable shortlists often missed it. Revising on
the cumulative counts recovered 26 of 28 initial omissions [C68].

### Rejecting links explained by shared activity

Validate a proposed pair on later observations. Compare its prediction with a constant guess, each input
alone and a predictor using activity among the remaining senders. A shared rhythm let all 64 decoy pairs
survive the original test [S32]. The background comparison rejected all 64 and kept the 64 real pairs under
the same rhythm [S33]. When the rhythm ended, the hidden-input gain came from falling back to the constant
guess. To distinguish a useful link from a safe refusal, hide or flip one input at a time [C22] [C23].

[C32] instead ranked individual senders against the reported target within low and high activity.
This kept one rhythm decoy in 192 selected links versus 64 with raw scores. Both kept all 32 useful
pairs and tied on all four final fair tests. With four slots both rankings excluded every decoy
on visible inputs [C34].

**Rescue a weak signal from a shared rhythm** [C61]. Flip one
original and its copy together with probability 1/4 for the first
128 scenes. Keep the underlying target clean. Rank each sender
by association with the reported result within high and low
activity of the other senders. This retained the useful pair
on 61/64 visible lists against 0/64 with pooled scores. Raw
favored rhythm decoys. After 256 clean scenes and separation of
the copies, adjusted ranking cut live errors from 3,552 to 348
out of 16,384 with the same two pair checks and no fallback.
Raw won live with hidden originals or 50% observation flips.
[Inspect the competing inputs](/home/user/data/research/column/exp_00061/001_noisy_links/comparison.html).

**Hold wiring fixed while changing practice** [C63]. Keep 25%
observation noise through scene 384. Remove it as copies separate.
Adjusted made 1,620 live errors versus 802 with 256 clean scenes
and 5,192 for Raw under either duration. Raw had discarded every
affected input. Adjusted still led Raw on final independent tests
by 794 to 8,071 errors out of 24,576. With hidden targets the
rhythm itself was useful and Raw won live.

**Separate past context from current participants** [C65]. On
XOR, grouping by previous activity reproduced the benefit with
persistent rhythms. With fair draws it failed. Grouping by current
activity missed the required six pairs per seed but beat pooled
ranking with 735 versus 2,022 final errors. Unrestricted competition
at the same two checks did better with 359. Excluding an operand's
copy still leaves its partner in the vote. Remove both operands
and copies as an evaluator control for induced association.

**Remove duplicate votes** [C66]. With 24 independent inputs
from the start, grouping on the current majority of the other
23 kept 10 of 32 XOR pairs versus three for pooling. It missed
six per seed on all four draws. The expected operand score 5.382
is close to the observed third strongest distractor's 5.431.
A useful signal can still be too weak for a permanent cutoff.
Update the ranking on all observations and let useful inputs
return [C68]. A 128-step window regressed on independent XOR.
When one operand changed, clearing accumulated sender statistics
after a trusted rule failed improved final recovery [C70].
With six initial histories it saved 2,473 live errors over
16 layouts [C72]. Measuring all senders still mattered.

### Map quality and drift checks

Track how many nearest neighbors survive between snapshots. Separately test position, channel and color
agreement. To spot projection artifacts, color by known axes and align successive views before rendering.

Color can explain physically distant matches [S13] [S14]. Spatial accuracy plateaued while some neighbors still
changed [S15]. Asynchronous rendering sped up training by showing fewer frames [S8]. *Related* [S6]

[Back to the problem list](#find-a-tool)

## Clustering and local competition

For a small CPU example, [learn two texture codes and their local rule](column/dev/README.md#neighboring-cells-and-dynamic-programming).
The dynamic program passes counts of possible completions between neighbors. The [cue-order experiments](#routing-by-cue-order)
test whether earlier signals can select conflicting rules on the same inputs.

### Competitive prototypes and changing inputs

When examples arrive one at a time, compare the input with normalized prototypes. Move the winner toward the
input and recruit a dormant unit on a poor match. Measure separation, confidence and usage independently
[C1] [C3]. Extend trained prototypes with zero weights for new channels [C10]. Vary the amplitude of distractors
as well as their number [C9].

Check retention with learning off. After a task switch, normalized mutual information between assignments and
the original labels fell from 0.857 to 0.289. Recovery took 500 frames after an initial 5,000 [C8]. Rapid
relearning can coexist with substantial forgetting.

### Streaming and multiscale comparisons

When snapshots look identical across categories, compare covariance over traces [C2] [C4]. For many inputs,
time the update separately from inference [C11]. Maintaining running projection statistics avoids a full
covariance matrix. With 64 inputs and ten observations per trace the streaming method reached 0.99 normalized
mutual information versus about 0.60 for covariance [C12].

Use parallel decay rates for fast and slow patterns [C14]. When two patterns differ in which direction follows
which, feed a matrix of transitions between the first cell's outputs to the second [C5].

[Cluster hierarchy](thalamus-sorter/dev/KNN_HIERARCHY.md) · [Routing designs](visual-motor-agent/notes/cortical-routing.md)

### Streaming clusters with short membership histories

Compress a neighborhood graph into groups. Update centers online, let each unit remember recent groups and count
first entries separately from returns.

With two saved memberships, entries into unfamiliar clusters fell from 930k to 369k over 300k ticks. Total
changes of the primary cluster barely moved [S18]. Rendering the signals by cluster checks what the grouping
preserves [S19]. *Related* [S16] · [S17]

### Local competition and feedback

Wire one competing group of outputs to each cluster. Feed the previous outputs back as new input channels on the
next tick. Add lateral connections when a feature depends on two clusters.

Wiring alone produced weak winners [S20]. Lateral connections improved XOR detection [S22]. A later test found a
correlation of 0.67 even with random clusters and no learning versus 0.64 trained [S23]. Always include that
control. *Related* [S21]

### Winner fatigue and homeostasis

See [Cortical columns, competition and recovery](CORTICAL_COLUMNS.md) for the proposed connection between
temporary fatigue, stable recognition and survival.

When the same units always win, track recent use and temporarily disadvantage frequent winners. Measure both
output diversity and what the resulting actions achieve.

Larger patches could make one output dominate [S25]. In forage, Transformer hybrids lagged simpler competition
[S26]. Frequent changes and relatively stable movement both collected food [S27]. Check the strategy as well as
the score.

### Quantized predictive feedback

Give each window a small predictor, quantize its hidden values and feed them back one tick later. Map each code
to the patch that activates it.

Trainable predictors formed layers of bright and dark spot detectors. With frozen random encoders, 42% of codes
stayed silent. Fewer values per window sharpened the fields at the cost of fewer detectors [S28].

### Sparse visual signatures

For a cheap routing cue, project each image tile into groups of competing responses. Keep one winner per group,
pool over a region, then learn a readout that chooses a specialist.

Given the split and specialists trained with world labels, the readout routed both halves correctly in 99.76%
of cases versus 76.58% for a dense control. Forcing sparsity inside an already trained predictor cut ball accuracy
from 88.69% to 25% [V206].

### Persistent local assignments

When an object crosses a tile boundary, keep its winning experts active briefly or encourage nearby tiles to
agree. Compare the assignments for different objects as well as different parts of one object.

Neighbor cooperation raised agreement across parts of a square from 23.01% to 80.56%, yet also grouped different
squares [V209]. More consistent assignments did not guarantee better forecasts [V208]. *Related* [V207]

[Back to the problem list](#find-a-tool)

## Learning with neighboring cells

### Choosing what to pass between cells

First test the desired operation with perfect local codes. On modular addition, an outer product still left the
next prototype learner at zero normalized mutual information [C6]. Fixed operations tailored to the relation
helped [C7]. Record which part of the solution the wiring supplies.

**Reuse a learned operation** [C33]. Fit rotation, reflection and locating a mark independently.
Freeze them, learn the assignment of anonymous symbols from final success, then test reversal,
repetition and use of a pair inside longer sequences. All 1,536 answers were correct and all
1,536 substitutions followed the donor. Shuffled wiring and whole-string retrieval scored zero.
Three of four needed maps were absent from the retrieval dictionary. The grammar, boundaries
and available pairs were supplied. A fixed first choice would have picked the right pair too.

**Vary order and meaning independently** [C35]. Cross both orders of AB and BA with both
cue assignments. Give the selected candidate one bit of credit after the final guess. Across
384 reused tiles, this solved 6,144/6,144 longer commands against 50% with a fixed assignment
and zero with reversed credit. The two supplied groups disagreed on every training example.

**Extract reusable operations from success** [C36]. Count contiguous sequences and correlate
their occurrences with the final success bit. Pool strings of equal length when their learned
permutations move every pixel identically. At 256 trials per cue this recovered 8/8 effects
and lengths versus 6/8 with separate counts. At 1,280 both solved all 3,072 transfer trials.
Only the three-turn cue drove the earlier difference. Testing every six-action sequence at
every placement makes the correct pooled feature optimal by construction. [C37] sampled with replacement
and recovered all four operations on both seeds by 256. Separate counts caught up by 640
and lost one group by the end. The planned lead at both checkpoints failed. Check actual
coverage before claiming sparse discovery. Each seed had already seen 63/64 paths by 256.

**Keep candidates that predict success** [C38]. On the same C37 trials, keep four slots
per cue and admit a new candidate every 32 trials, before feedback. Evict the weakest
correlation and restart counts on admission. This matched 22 slots on 3,072/3,072 transfer
answers against 384 for cyclic replacement and 768 for fixed slots. Merit never evicted a
correct candidate, but only found 4/8 by trial 256. One useful candidate waited from trial 1
to 1,025 to enter. Measure time to admission separately from time to win.

**Change when candidates enter** [C60]. Move the same 39
replacements to the first 625 trials. Across two C38 and two
fresh streams mean waiting time fell from 232 to 121 trials.
At 640 all 16 correct operations had a slot, yet only 14 won.
Two short histories outscored established candidates on seed 0.
Only one stream improved on Merit at 256. Both reached 6,144/6,144
final transfers. Keep the 32-trial interval as the reference.

**Count delayed first wins** [C62]. With the same four slots
and admissions, require 64 observations for a candidate to win.
It beat the mean of equal-sized random masks. On all four Early
histories from C60 it improved transfer requiring the intended
program. On two fresh draws reversals fell from eight to one,
but seven of eight first wins came later. Both streams lost
transfer answers even counting equivalent programs. The last
checkpoint alone concealed this. Keep ordinary voting.

**Use learned groups as actions** [C39]. Freeze the four maps discovered by C37 and
run the same discovery rule on six calls. Retaining the boundaries yielded 4,608/4,608
correct transfers versus 2,688 after expanding the same histories into individual steps.
Shuffled feedback scored zero. Only the half turn was absent from both sets of actions.
It scored 1,536/1,536 versus 768. Every hidden span consisted of whole calls.

**Check which boundaries survive a shuffle** [C40]. Replay identical moves and feedback
with the six group lengths randomly rearranged. Both grouped streams score 21 windows per
trial. Original boundaries recovered 12/12 cue cases by 256 trials versus 7/12 recut.
Both reached 12/12 at 640 and 4,608/4,608 transfers at the end. The shuffle left 37.8%
of hidden spans with both endpoints and call count intact. Those trials supplied almost
all the winning correlation. Verify the overlap before concluding that shorter sequences
alone suffice. Track vocabulary changes and single-call shortcuts.

**Remove every shared interior cut** [C41]. For pieces of at least two moves, shift all
interior cuts together one move left or right. This kept six groups and 21 windows while
eliminating all 12,800 original interior cuts. Shifted solved 384/4,608 transfers versus
2,688 ungrouped and 4,608 with either C40 grouping. It solved the same single cue case at
all four checkpoints. Different windows still gave the target effect on 403/2,070 successes
at the original group indices. Count matching effects separately from exact cuts. End lengths
and token inventories changed, so this test cannot isolate a minimum overlap.

**Learn cuts from recurring pieces** [C42]. Use dynamic programming to choose a split
from past piece frequencies. Then add expected counts across all legal splits before
the next example. Keep rewards out of the parser. With six pieces of two or three
moves and the original dictionary hidden, this recovered all cuts on 2,141/2,147
first-seen ambiguous paths. Uniform random splits under the same search got 187.
The downstream learner found 12/12 effects versus 7/12 by 256 trials per cue. Both
solved all 4,608 transfers. Random splits preserved 755/2,070 successful spans. Count
these separately from exact paths. The generator used four prefix-free spellings.

**Infer how many pieces to use** [C43]. Normalize spelling frequencies within each
length. Average over length patterns for each count, then take the best split within
the most probable count. Against uniform counts and random cuts, this got 1,756
versus 753 counts and 1,369 versus 77 exact splits on 2,205 first appearances. It
kept 1,621/2,070 successful spans and solved 4,608/4,608 transfers versus 1,536.
Exact recovery varied from 43.08% to 80.94% by seed. Track local spans even when
the full split fails. Every example still had six pieces, so a constant count would
be perfect on count alone.

**Freeze and test the parser inside a longer action** [C44]. Balance five, six and
seven groups within 14 and 15 moves. Infer recovered 2,458/2,556 counts versus 847
for uniform counts and cuts. Give the start index and width after parsing. Replace
those calls in the learner's own split with its learned operation. Infer solved
2,294/2,304 substitutions versus 349 for random grouping and 2,304 with supplied
counts. Two wrong splits accounted for all ten misses despite perfect standard
transfer. Check move totals too. On 384 frozen draws a fixed rule using only letter
totals could get up to 338 counts right with hindsight. Infer got 382.

**Hold move totals fixed and vary order** [C45]. Show each unseen string
alone. Match partners only in scoring. The frozen C44 parser recovered
both splits in 99.43% of pairs under balanced scoring. When the four
adjacent-move totals also matched, it got both counts on 11,226/11,366
pairs. Count distinct strings too. The 97,111 original pairs reused
1,197 strings across two seeds. Three of 1,724 parses merged `BA BA AB`
into `BAB AAB`. On substitutions Infer scored 99.77% versus 23.98%
with random grouping and the same operations. Positions and widths
were supplied.

**Score equivalent outcomes together** [C46]. A different grouping of
the same moves leaves uninterrupted execution unchanged. Replace
numbered groups and check the whole resulting map. On 1,161 strings
unseen by either seed, the strongest split fixed 922 edits on seed 1
with no losses versus averaging. Of 972 edits on the 36 disagreements,
50 already worked, including 26 affecting different intervals. Seed 0
was perfect with both rules. The original words have a unique decoding,
and the evaluator supplies the edit address.

**Give identical moves two valid readings** [C47]. Only request edits
available in both. Of 22,089 paired edits, 9,404 worked either way.
On the 12,685 conflicts an answer from moves alone can satisfy half
the equally likely histories. A preceding order raised accuracy there
to 67.99% versus 50% with independent cues. The selector knew the
five-word dictionary. Just three of 839 longer inputs had new
differences between the readings' word counts.

**Check whether a success bit distinguishes the readings** [C48].
Apply the same edit under both interpretations using the frozen
operations. If the resulting boards agree, skip the update. This
left 273 and 269 useful observations from 429 trials per seed.
[Routing by cue order](#routing-by-cue-order) covers the confidence test.

**Measure which patterns get practice** [C49]. When explanations
disagreed, asking about those examples broadened coverage. By bit 32
the learner had sampled all five families shared by practice and test
in 30/32 and 27/32 orderings of the two logs. Random managed 7/32 on
each. A test family can still share the signs of its count changes
with a familiar one.

**Control for broader coverage** [C50]. Ask about the first available
item in each family, then each second item, preserving shuffle order
within each round. The schedule uses no feedback. It covered seven
families in seven queries yet gave worse forecasts than random practice
at eight. At 32 and 64 it beat random practice on both logs.

**Check whether swapping questions changes the evidence** [C51].
Count shared items regardless of order. With the most common family
excluded, both schedules picked the same set of 64 in every shuffle.
The estimator depends only on counts, so the final predictions for
a given recipient had to agree there. With 32 fresh pairs [C52],
excluding that family gave identical sets in 751 of 1,024 shuffles
across pairs. With full access this happened once. Count distinct
questions and individual answers separately. At 64 answers per
learner, the pair requested 77.60 distinct questions on average.

**Share the question while keeping answers private** [C53]. Average
two learners' disagreement scores to pick an example for both.
Sharing the first 56 choices reduced distinct requests from 77.60
to 69.66 per pair on C52's full pools. Both learners still needed
64 answers and scored all candidates. The final eight private choices
changed just 2.98 questions per learner on average versus sharing
all 64. Check costs per learner before claiming any compute saving.

**Check which inputs the cells ignore** [C54]. Two groups of four
competitive cells each scored eight noisy scenes by variance across
their local forecasts. Random selection gave lower joint Brier than
both private and shared disagreement on two seeds at 32 and 64
updates. Random and Shared each requested 64 scenes for 128 labels.
On seed 42 one pattern appeared in 61 batches. Under Shared the
right group never selected it as its favorite and received it once. It recognized
3 of 994 test examples versus 993 under Random. Count opportunities,
requests and frozen errors per pattern. Prototype usage missed this
failure. All 32 prototypes in that group still won on some test input.

**Keep checking previously learned patterns** [C55]. On the same
two seeds, spend 16 of 64 choices at random and use shared
disagreement otherwise. One random step every four beat all 16 at
the beginning on final joint Brier. Both rescued the pattern above
with 992 and 990 correct out of 994 respectively. On a different
pattern, Warmup fell from 1,062 correct at 16 to 455 at 64. In 161
of those 607 losses, all four cells still selected the same prototype
IDs at both checkpoints. Check the changing votes as well as which
prototypes win. Random practice throughout still led on Brier.

**Cross the winners and their votes** [C56]. Swap label counts
and prototype locations independently at matching indices. On the
607 losses in C55, changed votes alone sufficed in 515 cases and
locations alone in 51, including 48 in both totals. Reverting votes
across the network kept only 292 of 1,652 newly correct pairs in
that run. Each intact final model beat both swaps on joint Brier.
A frozen swap can expose a source of errors. Locking votes during
learning could also change which examples the cells ask for.

**Correct votes for uneven practice** [C57]. In a world with equal
label frequencies, divide observed counts by one plus the cell's
exposure per label. Preserve total evidence per prototype and restore
the unit priors. On frozen C55 states this beat intact votes and the
mean of 81 wrong assignments on Brier in all eight runs. It recovered
339 of 607 focal losses and kept 1,574 of 1,652 new pair successes.
Only Shared maintained or improved top accuracy on both seeds.
A rare label can be genuinely rare in deployment.

**Cross selection and readout** [C58]. Pick examples by ordinary
or frequency-adjusted disagreement, then apply both readouts to
each learned state. Selecting with corrected scores hurt Brier
at 64 on two fresh seeds. With original votes, one random choice
in four beat random practice on correct pairs at 64 on all four
seeds across [C55] and [C58]. At 4,096 on the fresh seeds, Random
led on both metrics with either readout.

**Follow the same examples** [C59]. Switch from Periodic to
Random after 64 steps. On the same two streams Early led by
660 and four pairs at 256. Random caught up and led by three
and four at 4,096. Most early wins became shared successes.
Moving the 48 guided opportunities to the end reduced accuracy
on both seeds, with mixed effects on Brier. Match individual
successes over time before interpreting a shrinking lead as
forgetting.

Compare against one cell with enough outputs. Local receptive fields helped on a wider conjunction task [C16].
A recurrent ring failed to beat single cells on either tested task [C15]. On 16 clusters a single 16-output
cell scored 0.952 versus 0.452 for three residual cells with four outputs each [C13].

### Routing by cue order

When identical inputs require opposite rules, keep separate answer tables and test the selector independently.
In the XOR and XNOR task, both tables were correct while every paired test failed. Matching cue timings
recovered the distinction [C17]. Recording each ordered pair once handled all 541 biased timings but erased
information when repetitions carried the answer [C18].

For repeated cues, compare how often A preceded B with how often B preceded A. Keep directions stable within
a branch and opposite across branches. One exception per training block exposed a distractor, raising paired
success from 24/72 to 72/72 in each cue family despite identical training accuracy [C19].

When order is noisy, test it hidden, independent of the answer and reversed
[C47]. After 429 binary outcomes the selector reached 67.99% on conflicting
edits versus 50%, 50% and 32.01% respectively. The ceiling was 68.08%.
Check where the cue has no information. The choice still flipped on all
389 such strings. The two-event order was supplied directly.

Score the probability of each reading before the edit. Hold out
proportional word-count differences together [C48]. Averaging six
explanations scored 0.22016 and 0.22960 on the two seeds versus
0.22208 for fixed 75% confidence (lower Brier is better). Check which
explanations the remaining evidence can separate. Without the neutral
family, more `BAB` and fewer `BA` coincided on all 205 usable examples
per seed. Confidence on neutral cues rose from 50–51% to 58–61%.

**Ask where plausible explanations disagree** [C49]. Rank usable
examples by the variance of their forecasts weighted by the current
probability of each explanation. At 64 bits, Brier fell from 0.21320
and 0.22015 with random practice to 0.20996 and 0.21461. Selection
screened 429 candidates versus about 103. Only one log supported
halving the feedback budget. When the neutral family was withheld,
neutral forecasts worsened on both logs despite better overall scores.

Give the least sampled family the same screening budget [C50].
At 64 bits this gave 0.21240 and 0.21739 versus Disagreement's
0.20996 and 0.21461. Disagreement also won at 32. Its lead was
inconsistent on excluded families. The policies differ both in
how often they revisit each family and how they use prior answers.

**Swap questions while keeping answers private** [C51]. Let two
selectors choose from independent outcomes on the same examples.
Fit each predictor on its own feedback under both schedules.
Comparing the pair averages matches total exposure to each family.
At 64 questions, mean Brier with own questions was 0.21212 and
0.22012 versus 0.21559 and 0.22213 after swapping. Both pairs
favored Own at 32 too. One learner benefited from borrowing on
both later budgets. Transfer to excluded families was mixed.

**Redraw both learners' answers before counting wins** [C52].
Average repeated shuffles within each independent pair. On two fixed
pools, own questions beat swapping in mean Brier at both 32 and 64.
At 64 the score fell from 0.213915 to 0.211950. The average improved
for 31 of 32 pairs, yet 10 of 64 individuals did better borrowing.
With each test family excluded the mean gain shrank from 0.001965
to 0.000619 and 19 learners did better borrowing. These estimates
describe fresh answers under the same cue rule.

**Check individual losses under joint selection** [C53]. Replaying
C52's independent paths exactly gave full-pool Brier 0.211950,
compared with 0.212712 sharing all 64 choices and 0.212557 sharing
the first 56. Both increases had intervals crossing the 0.0005
tolerance. With test families excluded both shared policies met
the average tolerance. Six of 64 learners exceeded it with eight
private choices and 13 did with none.

**Retest the selector when the representation learns** [C54].
With changing prototypes, disagreement lost to random practice
on both seeds. Untrained units can agree on a uniform forecast
and give no signal to inspect the input. The task and candidate
stream changed too, so the role of representation drift is open.

**Score the probabilities and the chosen answer** [C55]. With the
C54 controls reproduced exactly, periodic random exploration raised
joint accuracy over Random from 88.65% to 89.89% and from 96.22%
to 97.19%. Random still beat both mixed schedules on joint Brier.
On scenes both got right, Random assigned more probability to the
true pair on average. Check fresh seeds before acting on the small
accuracy gain.

### Testing a shared symbol

Let a sender see two walls and emit one symbol before the receiver learns which way to move. Swap symbols,
change the irrelevant wall, and compare with silence. Four symbols conveyed both walls. An irrelevant tile
cut move accuracy from 100% to 75% [C20].

When comparing codes by downstream success, try both fresh and continuing receivers. With fresh counts a
correctness bit helped the sender choose useful inputs. Reusing old votes could rank a lossless code last [C21].
This tests one-way communication. Two-way questions remain open.

### Slow votes and fast warnings

When the best cue may be a shortcut, let the leader and one rotating challenger each check four input pairs.
Keep long-lived votes for the four binary input combinations. Lower a pair's priority quickly when evidence
contradicts it. Use a separate, slower rule to retire it. A single bad feedback bit can otherwise destroy
the last working connection [C24] [C25] [C29].

After 1,280 misleading scenes, both fast rules recovered in 2–10 updates on fresh streams versus 46–151
with votes alone. Forgiving the first contradiction on well-practiced inputs added 116 acquisition errors
without improving recovery [C30] [C31]. Start with the simpler warning. Test new noise levels before reusing
its thresholds. The task supplied binary feedback, and the message budget excludes ranking costs.

**Learn a shortlist** [C32]. Use 128 correctness reports to rank 24 senders per receiver.
Keep six and let their 15 pairs compete. After identical copies diverged, this made 130/8,192
visible mistakes against 1,796 fixed, 2,165 shuffled and 1,867 unrestricted at two calls per step.
No fallback was needed. Raw ranking made 136. Giving unrestricted competition 3.6 times as
many pair calls won on lifetime errors (962 versus 1,227), with three final ties. Include the
acquisition period and charge for sorting. The test used a fixed AND rule and two seeds.

**Check which signals fit** [C34]. Four positions kept both originals and both copies on all
32 visible lists. A six-pair search then made 105/8,192 recovery mistakes with either ranking.
A single receiver accounted for all 66 final errors avoided relative to six positions. The wider
early search still won on total mistakes. A cutoff within identical copies can select by index.

**Check what the shortcut displaced** [C61]. At 25% discovery
noise Adjusted beat Fixed, degree-preserving Shuffled, Raw,
Open and Wide on live and independent final tests in each of
four seeds with both report schedules. Final fair errors were
204 versus 5,435 for Raw and 5,092 for Shuffled out of 16,384.
All 204 came from the three lists missing the useful pair.
Wide spent 3.6 times the pair calls.

**Check whether losers can compete again** [C63]. With observation
errors until separation, the adjusted list contained both originals
in 88 of 96 cases. The true pair took the lead in all 88. Three
lost it after corrupted reports and received no more checks for
83 to 136 scenes. They account for 190 of 794 final fair errors.
Choosing the least used pair can exclude a former leader for
a long time. Compare time since last check at the same cost.
[Inspect the traces](/home/user/data/research/column/exp_00063/003_noisy_practice/comparison.html).

[C65] transferred this competition to XOR with alternating rates.
Grouping by current or prior activity beat fixed, shuffled and
unrestricted wiring at two pair checks on live and final tests.
Wide used 3.6 times the checks and won on lifetime mistakes, 385
versus 704. It also reached zero final fair errors.

**Measure the price of closing links** [C66]. Without rhythm
or initial copies, all ten intact shortlists settled on XOR
within 6–20 updates. The other 22 produced every final mistake.
Keeping 276 pairs eligible at two calls made 528 final errors
versus 2,788 with six pairs and 3,740 with pooled ranking per
8,192 answers. Open needed more CPU and memory. Use it as the
quality reference for learning which connections to reopen.

**Revise a short list with accumulating evidence** [C68]. After the
first 128 observations, rerank four senders at 256, 384 and 512 using
all observations. Retain votes only for surviving pairs. All 32
admissions of the target pair led to a correct XOR leader in 5–24
steps. Across six layouts the final test saw 373 errors per 12,288
versus 3,540 for permanent wiring, 4,500 for a recent window and
924 for all pairs. Calls matched and all started at 276 pairs. After
128 only six pairs remained in restricted methods. Sender work
quadrupled relative to C66. All three final failures previously had
a correct leader. Measure both gains and evictions at every revision.
[Trace each change](/home/user/data/research/column/exp_00068/001_reopen/comparison.html).

**Reserve locally verified inputs** [C69]. At later revisions
protect a leader with all four entries seen and zero contradictions
to a two-input rule. On eight layouts this avoided seven evictions,
with 136 final errors per 16,384 versus 373 without protection.
Protecting every leader tied on that test. Neither fresh layout
threatened a correct leader. After changing one XOR operand,
only 17 of 64 recovered. The other 47 never had both new inputs
together. Check access separately from the accuracy of stored votes.

**Separate stale inputs from stale votes** [C70]. After a leader
with at least 32 checks and a complete, consistent rule first errs,
compare clearing sender counts, vote histories, both and neither.
Three extra revisions alone raised recovery from 17 to 55 of 64.
Clearing sender counts reached 59 and cut final errors from 1,137
to 654 per 16,384 answers. Two layouts worsened live. Vote reset
alone reduced old forecasts from 12,057 to 382 while increasing
live errors from 10,608 to 10,758. Every sender list was unchanged.
The alarm has only been tested with clean feedback.
[Inspect the missed pairs](/home/user/data/research/column/exp_00070/001_reset/comparison.html).

**Budget pair histories from the first scene** [C72]. Initialize
four random senders and their six pairs. Keep all 24 individual
sender statistics available for revisions. Peak histories across
eight receivers dropped from 2,208 to 48. Sampled learner storage
fell by at least 94.36%. Both starts solved the same 128/128
stationary and 118/128 changed XORs with sender resets. Permanent
random lists solved two in each. Start compact if you can afford
299 extra early mistakes per 16,384 predictions.
[Inspect memory and learning](/home/user/data/research/column/exp_00072/001_six/comparison.html).

**Compare recent and lifetime access** [C64]. At two checks per
scene, try the challenger waiting longest instead of the least
used. With noise until separation Wait rechecked all 38 displaced
true pairs within five scenes and 36 returned. Count saw 21 exits
and rechecked 14. Live errors fell from 2,683 to 2,256 per 40,960
and final fair errors from 1,667 to 1,020. Three seeds worsened
live, missing the adoption rule. Replaying the three C63 losses
from the same states, one immediate check repaired none. Switching
permanently after the loss repaired two. Wait adds 96 bytes of
timestamps across eight restricted receivers plus their clocks.

**Check whether the trigger detects the event** [C67]. Use Wait
only when all pairs have lost priority. The switch followed the
duration of past noise. It stayed on for 89% of live steps after
long noise and 8% after short, never changing on the step after
any of 67 correct-leader losses. Long-noise errors per 57,344 live
answers were 3,277 for Local, 3,187 for Wait and 3,764 for Count.
Local beat both on the fresh total but hurt one of four fresh seeds.
Keep Count for reference and stop this schedule comparison.

Measure time to find the cue, time to find its inputs and errors while searching separately [C26] [C27].
Giving the most accurate challengers extra turns increased visible errors from 628 to 900 [C28].

### Restoring a saved pair

When a well supported leader first fails, keep its two sender
IDs and its complete table [C70] [C71]. When a different trusted
leader fails, spend the next four challenger checks on the frozen
pair. Restore it only if all four answers agree. Compare restoring
just the addresses after the same verdict, checking without acting,
and continuing ordinary search. Charge for the space, for missing
the usual challengers and for reading inputs outside the list.

After A → B → A, errors on the first 32 scenes fell from 1,251
to 590 per 2,560. Reopening the inputs with a new table made 801
and tied the final result, 76 of 80 solved. Only 54 could try the
test. All passed on return and four also passed by chance on C.
The empty-table control uses the old table to decide acceptance.
Each rule was XOR. [Inspect the four checks](/home/user/data/research/column/exp_00071/001_recall/comparison.html).

**Exchange signs at fixed confidence** [C73]. Assign XOR or
its complement to each pair. On conflicting returns the first
32 scenes cost 351 mistakes with saved votes, 813 with the other
rule’s signs and 475 with empty votes per 1,536 answers. The
empty ballot caught up within 32. Borrowing the opposite rule
left 13 additional receivers unsolved. When the signs matched
the two histories were identical. Testing before reopening saved
409 errors against automatic reentry on novel rules but just
three on fresh layouts. Six of 67 tests were false acceptances.
[Inspect the vote swap](/home/user/data/research/column/exp_00073/002_borrowed/comparison.html).

**Keep only the signs** [C75]. Restore one vote per pattern
after four checks. On true returns every prediction matched the
full ballot. It saved 304 early mistakes against starting empty.
With wrong signs this reduced live mistakes by 3,734 versus full
confidence but still cost 5,554 against empty. All nine additional
failures had corrected their tables. The old contradictions
prevented protection at revision and the inputs were evicted.
[Trace a corrected vote](/home/user/data/research/column/exp_00075/001_one_vote/comparison.html).

**Use a remembered answer until the first observation** [C77].
Match initial priority with four filled entries but keep the
observed counts empty. Use only real reports for consistency
and protection. This preserved all 337 early corrections on true
returns. When one entry changed, 26 returns passed verification.
Those cases cost 99 errors with guesses, 467 with counted votes
and 167 with empty tables. Both recall rules retained every
corrected pair here. Only forced opposite signs exposed evictions,
zero versus 30. Just one partial acceptance was fresh. Feedback
was clean. [Compare first corrections](/home/user/data/research/column/exp_00077/001_remembered_guesses/comparison.html).

### Composing learned binary messages

For two messages learned from **images**, see [C116]. A third
reader combined the continuous outputs of frozen visual comparisons
at a lower practice budget than learning the addresses again.

Train the six-pair cells [C72] on adjacent XORs. Freeze the leaders.
Offer eight answers and 16 distractors in shuffled positions to
another layer [C74]. Each upper cell learns to predict the parity
of four raw bits using two disjoint lower pairs. Check forecasts
with actual messages, true answers, independently resampled messages
and plain inputs. Then replace only the messages on frozen tests.

The learned and true messages gave zero errors per 8,192 predictions.
Resampling gave 4,024 and raw inputs gave 4,143. On 4,048 disagreements
the prediction always followed the donor. Both stages got feedback,
all 128 valid message vectors appeared during upper training and the
extra layer cost 40,960 versus 16,384 pair evaluations per layout.
[Swap messages](/home/user/data/research/column/exp_00074/001_messages/comparison.html).

**Count valid explanations before judging transfer** [C76]. Hold
out half the joint vectors while preserving all four patterns of
each local pair. With one valid pair all 32 cells generalized,
16,384/16,384. When two pairs agreed throughout practice, both
were valid. Every receiver learned both tables. Paired receivers
chose the same leader and needed opposite answers on the new
vectors. Half were perfect and half failed every trial. Both
groups followed the donor on every disagreeing swap. An answer
can depend on the messages and still use the wrong pair.
[Compare both splits](/home/user/data/research/column/exp_00076/001_held/comparison.html).

**Switch only on evidence that separates two answers** [C78].
Both valid solutions already ranked first and second. Read both
frozen tables. When they disagree, switch if the leader is wrong.
One clean disagreement repaired all 16 wrong choices. Count caught
up at the fourth event, with 64 live mistakes against 16. Updating
both top readers let the older one return after 16 familiar scenes
and undid all repairs. A false familiar report changed nothing.
One false disagreement displaced every correct choice. Requiring
confirmation prevented these losses, adding 16 mistakes on clean
reports. [Watch the reversal](/home/user/data/research/column/exp_00078/003_routes/comparison.html).

**Compare updates and scenes separately** [C79]. Training both
layers together removed the supplied transition. At 32,768 pair
updates per layout it solved 19/32 paths versus 32 for Staged.
All 3,329 frozen errors had a required input outside the shortlist.
At 2,048 scenes, twice the updates for Concurrent, both solved
all paths and followed every donor on 8,142 disagreements.
Staged paid for 8,192 additional lower reads per layout. Both
layers still received their own correctness reports.
[Follow an input](/home/user/data/research/column/exp_00079/001_concurrent_messages/comparison.html).

**Let each reliable cell give its updates to another cell** [C80].
Every 128 scenes check for 32 or more reports, all four input
patterns and no contradiction under a two-input rule. Freeze
that reader, keep sending its answers and start an upper learner.
All 64 stopped correctly. Reusing another layout’s schedule at
the same total cost froze 23 incorrectly. Against switching all
at 1,024, this reached six stable paths earlier on all eight layouts
and cut late errors from 410 to nine. Both finished with 64 paths.
The same number of updates cost 11.7% more pair evaluations over
the full run. Early answers also increased total live mistakes.
Use only for stationary tasks with reliable local reports.
[Inspect each stop](/home/user/data/research/column/exp_00080/001_local_readiness/comparison.html).

### Learning from two readers

**Return correctness reports along the learned connections**
[C81]. After [C80], keep the two upper XOR readers of each
message frozen. Remove direct feedback to the lower layer.
If both readers miss on the same scene, wake that sender
and infer that its guess was wrong. Apply this rule on every
later update. With one hidden input replaced, all 80 runs
matched direct feedback through every update. Delaying the
inferred answer by one scene recovered zero rules. All 80
recovered by 640 updates, with 19,674 errors in 194,510 affected
live answers and zero in 81,920 final ones.

The argument requires reliable readers, separate partners and
at most one wrong sender per cycle. In a four-cell cycle three
errors look like one on the remaining sender. Flipping the only
correct message restores every upper answer while making every
message wrong. Score both levels.
[Try changing the messages](/home/user/data/research/column/exp_00081/003_reader_feedback/comparison.html).

**Separate when to restart from which corrections to trust**
[C82]. Pass each reader’s report across the other learned
connection. Use the four reports only if all are correct or
exactly two adjacent readers fail. With two substitutions,
Relay recovered 192/192 and made zero final errors on 180,224
affected answers. On adjacent senders the original rule recovered
34/64. Withholding the same number at unrelated times got 18/64.
On opposite senders the original rule restarted every unaffected
neighbor. With the better restart rule, even blind withholding
got 64/64. Across cycles all methods agreed. The extra exchange
doubled message deliveries and Relay made 59,220 live errors
versus 50,764 with direct supervision. Only clean four-cycles
with at most two wrong senders.
[Inspect ambiguous cases](/home/user/data/research/column/exp_00082/001_ambiguous_feedback/comparison.html).

**Start one directly taught cell per connected component**
[C83]. Keep the learned XOR readers and reset all lower cells
on a new raw layout. Once a neighbor is reliable, their shared
reader's correctness tells a cell whether it was right. This
recovered 32/32 rules twice, including 24 learned solely from
upper reports per placement. Placing both anchors in one cycle
left 16/32 idle. The experimenter chose anchors using the graph.
Lower reports fell 71–76%, total reports rose 5–7% and live
errors more than doubled. Starting early with unreliable neighbors
matched the final result once.
[Trace the spread of supervision](/home/user/data/research/column/exp_00083/001_learning_from_anchors/comparison.html).

### Learning relative predictions from changes

**Separate finding a rule from agreeing on its sign** [C84].
On a single-bit walk, toggle a relative answer when both learned
XOR readers' true answers change. Rank raw inputs by simultaneous
changes. Fit four-entry tables with the initial answer set to zero.
All 32 lower cells learned their relative rules by scene 384.
Ordinary ranking learned 23 by 1,024. Shuffling the walk learned
none. Each edge kept its initial answer. Passing those constraints
along learned links aligned the signs and corrected all 8,192
errors in 16,384 independent upper tests. Four of eight cycles
chose the opposite sign on every member, equally valid on every
output. This needed 32,768 upper reports and no direct lower labels.
Both layers had been taught when the original readers were built.
Live predictions stayed near chance before alignment.
[Inspect both orientations](/home/user/data/research/column/exp_00084/001_relative_messages/comparison.html).

**Fit the difference when a mistaken toggle can persist** [C85].
With two bits changing, 4.4% wrong reports corrupted 48.8% of
the accumulated targets. Count disagreements with the changes
predicted by each candidate function instead. Exact rules rose
from 1 to 27 of 32. Even on the other method's contacts, direct
fitting recovered 29 tables. At four flips it learned just 15
rules online. No layout passed the combined frozen and live
limits with multiple flips. With a single change both methods
finished perfectly. Accumulating with immediate sign agreement
made 2,042 live errors versus 4,502 for direct fitting.
[Compare signal errors with the resulting tables](/home/user/data/research/column/exp_00085/001_transition_votes/comparison.html).

**Withhold ambiguous changes** [C87]. When only one of the two
learned readers changes its answer, advance the input history
and pay for both checks but cast no vote. At four flips Agree
learned 47/48 lower rules versus 18 using all reports and four
with matched random withholding. The two new layouts made zero
upper errors. At two flips all 48 rules worked. Every accepted
false toggle there left the correct input pattern unchanged,
adding the same cost to all functions. By the end no learner
passed the old zero-contradiction check under either noisy
condition. One correct table lost to a more experienced rival.
[Inspect the surviving evidence](/home/user/data/research/column/exp_00087/001_agreeing_readers/comparison.html).

**Check the input choice and the function separately** [C89].
Every 128 scenes, require complete coverage and 32 accepted
checks. The best fit must beat the next by four errors. Require
the leader to use the top two inputs, with second at least four
coincident changes above third. Freeze that cell. All 188 stops
were correct across 192 cases. Reassigning the same times froze
26 wrong rules. This saved 19–23% of all pair evaluations with
identical final forecasts to continuing. Four cells kept the
wrong leader and both fresh four-flip layouts missed transfer.
These thresholds have no general statistical guarantee.
[Inspect the two margins](/home/user/data/research/column/exp_00089/001_margin_stop/comparison.html).

**Try overriding a wrong leader** [C92]. Allow the two
highest-ranked inputs to win if the learner has retained that
pair and it meets both C89 margins. All six replacements were
correct. Five leaders would have recovered 128 scenes later.
One saved 506 upper errors on the motivating layouts. Both
methods missed the same 524 test answers on fresh four-flip
layouts. Fixing 201 live messages corrected 373 answers but
lost 29 where errors had canceled. Check whether a strong
alternative receives enough lessons to qualify.
[Inspect the six decisions](/home/user/data/research/column/exp_00092/001_ranked_stop/comparison.html).

**Spend a spare check on a promising but overlooked pair** [C95].
Keep testing the leader. If the second input ranks four counts
ahead of the third but the leading pair of inputs needs more
evidence, reserve the other check for it for 128 scenes. Keep
the ordinary rival when that pair already leads. On four-bit
walks all 224 rules froze correctly. At equal work 223 were
right against 183 with the least observed rival and 163 with
a random reservation. On 16 fresh layouts upper test mistakes
fell from 1,532 to zero. Three layouts supplied that gain.
Five of 28 had more live mistakes. Four trained upper XOR
networks provided the reports.
[Trace each check](/home/user/data/research/column/exp_00095/001_second_check/comparison.html).

**Localize the problem before reopening practice** [C98].
On four-sender XOR cycles, reopen a cell when both its readers
err and the two other readers succeed. Orient the new rule to
the opposite of the just-sent message. This repaired all 140
changes and left 756 unaffected cells untouched. With two
opposite changes, using only the direct reports caused 153
false starts and 9,214 upper errors against zero. With at most
one change per cycle the methods tied. Three simultaneous
errors can implicate an innocent sender. Monitoring cost 16
extra bits per scene, including when nothing changed.
[See why all four readers can fail](/home/user/data/research/column/exp_00098/001_reopen_practice/comparison.html).

**Save the departing pair, table and sign** [C100]. Ask the
two neighbors for evidence on demand. Check the old function
against four usable bits before restoring it. All 56 returning
cells restored correctly on first use. Median release took
8.5 scenes against 386.5 for relearning. Blind restoration
tied on returns. Four checks rejected 51/56 new replacements
yet only one of four novelty comparisons passed. In mixed
changes, avoiding 23 false recalls cost 1,148 extra errors on
the new rules. A new starting pair and different practice
times both matter. On C98's opposite changes, synchronous
queries cost 24,720 edge transmissions versus 1,146,880
for always forwarding.
[Check each choice](/home/user/data/research/column/exp_00100/001_rule_return/comparison.html).

**Cross initial inputs with the start of practice** [C104].
For C100’s mixed changes, keeping the same initial pair still
left 1,012 or 1,504 extra mistakes when a rejected memory
opened practice sooner. A fresh walk through those layouts
reversed the result. Earlier practice saved 1,716 or 1,048.
The decision also changes which reference and later examples
the learner sees. Changing both neighbors together can change
the feedback. Do not choose a timing policy on one walk.
[Compare the error histories](/home/user/data/research/column/exp_00104/001_fixed_start/comparison.html).

### Sharing computations by counting requests

**Ask which pairs other readers could reuse** [C86]. Start both
layers empty. Each reader finds its four inputs by simultaneous
changes on a single-bit walk. Ask each possible pair how many
readers requested it. Choose two disjoint pairs maximizing the
smaller count, then the sum. Share identical senders. Fit sender
tables from changes, then reader tables from correctness reports.
All 48 readers worked on every input. Sixteen intermediate signs
were reversed with no effect. All controls were exact too.

Eight shared senders per layout was minimal. Shuffled counts
used 10–15 on five layouts but also reached eight on the sixth
with four different paths. Direct four-bit tables cost eight
total lookups against 16 and made fewer live errors, but used
128 entries against 64. Measure reuse on new combinations before
preferring the extra layer.
[Compare both solutions on 8602](/home/user/data/research/column/exp_00086/001_shared_pairs/comparison.html).

**Keep different solutions for the next task** [C88]. Freeze
both groupings and teach each a four-entry readout from the same
reports. Choose the one with fewer contradictory votes. Across
all eight-of-sixteen practice subsets on 24 new compositions,
unseen error fell from 24.12% for either grouping to 17.76%.
Training lookups doubled. A direct table missed 26.92%. If
neither grouping could solve the task, all 831,040 strict
preferences hurt on unseen inputs. In 454,720 of those cases
the chosen route had no conflicts. Both routes missed four of
the 16 inputs, so each practice error saved cost a test error.
This exact reversal depends on testing the complementary subset.
[Force the other choice](/home/user/data/research/column/exp_00088/001_transfer_pairs/comparison.html).

**Reuse an old reader on two overlapping pairs** [C91].
Combine the messages for ab and bd using a frozen parity
reader. The repeated bit cancels and the answer encodes ad
up to sign. All 70 such messages worked. Fit a third readout
using the same eight reports. Held error fell from 36.59%
to 10.42% where this supplied the missing grouping. Paying
for the same calls on the old connections gave no gain.
Total error fell from 17.76% to 11.40%. We supplied the
wiring rule. Practice cost nine calls against six on 35
eligible readers. Thirteen with identical pairs could not
benefit. In 583,240 ties a perfect new route lost priority.
[Trace the reused calls](/home/user/data/research/column/exp_00091/001_crossed_pairs/comparison.html).

**Find new connections by rejecting copies and inversions** [C96].
Try each old operation on all six pairs of incoming wires.
Require each candidate to have sometimes agreed and sometimes
differed with each old signal, zero and the other candidate.
With 32 independent scenes this recovered 560/560 missing
message pairs without addresses or labels. Transfer error
matched supplied wiring at 11.40%, versus 13.64% at random
for the same cost and 17.76% without additions. One-bit walks
gave 404/560 at 32. Every first connection came when the third
distinct relevant bit changed. Search costs 384 extra calls.
Only two novel signals were possible with these frozen parity
readers. Test distractions before relying on novelty alone.
[See a learner wait for evidence](/home/user/data/research/column/exp_00096/001_unfamiliar_messages/comparison.html).

**Require two ways to produce a signal** [C97]. When two
distracting wires join the four useful ones, require another
pair of disjoint wires to give the same signal up to sign.
At 32 independent observations, all 1,120 eligible connections
were correct. Error was 11.40% versus 15.46% with matched
old-answer validation and 17.16% random. All 1,167 wrong
additions by unrestricted old-answer validation reconstructed
the answer perfectly. Dropping that test saved 7,200 of 8,160
calls without changing the primary choices. Walks reached
802/1,120. Distractors lacked their own second grouping.
[Flip only the distracting wires](/home/user/data/research/column/exp_00097/001_distracting_wires/comparison.html).

**Ask whose task the signal solves** [C102]. With four
rival wires and two valid groupings for both tasks, require
two disjoint derivations and reconstruction of our own answer.
With 32 independent observations, 960/960 recovered versus
457/960 using derivations alone. At matched cost held error
fell from 11.51% to 6.67%. Dropping validation would save
25,088 calls. Across all readers abstaining on ambiguous
choices removed 256 wrong additions but raised error from
11.25% to 11.40%. On slow walks, 819 correct and 53 wrong
pairs survived. Only the former had witnesses with four
different observed histories. That was discovered afterward.
[Explore two competing circuits](/home/user/data/research/column/exp_00102/001_rival_messages/comparison.html).

**Check for copies of the same evidence** [C106]. Require
four wire histories distinct even up to complement across
the two derivations. At 32 scenes on one-bit walks this
removed all 49 and 44 remaining mistakes and kept all 788
and 833 correct pairs. Held error rose 0.026 and 0.024
percentage point. Committing at the first acceptance every
eight scenes through 64 matched final recovery with 38–40%
fewer calls. Gains over evenly distributed waiting at equal
cost missed the one-point threshold. The guarantee depends
on signed parity and one change at a time. On independent
redraws, early commitment locked in 41 and 47 wrong pairs.
[See two accidental matches](/home/user/data/research/column/exp_00106/001_distinct_witnesses/comparison.html).

**Reconsider which wires explain a signal** [C108]. Collect
eight more scenes after the first match. If independent draws
give way to one-bit changes, choosing again on the full history
cuts mistakes from 295 to 43. Also requiring the first proof
to remain valid stops seven more, loses 304 correct choices
and raises held error by 0.39–0.47 point. In 70 cases the
original wires worked with a different proof. In reverse order
choosing again made no wiring errors. Every second decision
here followed the change. Simply waiting at least 16 scenes
was competitive in the first order.
[Watch a witness fail](/home/user/data/research/column/exp_00108/001_provisional_wires/comparison.html).

**Ask where plausible explanations disagree** [C94]. Count
every minimum-error combination of a route and its four-entry
readout. Choose the offer with the largest minority among their
forecasts. On four disjoint test rows, error fell from 11.40%
after eight reports to 9.40% after one random question and
7.50% after a chosen one. Voting instead of the original
priority rule gave 7.55%. On representable tasks the chosen
question reached 0.64%. When no route could express the answer
it cost 38.64%, against 36.04% random and 35.02% without asking.
Contradictions on every route revealed 86.01% of these cases.
Screening four offers costs four times the calls for one.
[Try a harmful question](/home/user/data/research/column/exp_00094/001_asking_once/comparison.html).

**Ask a neighbor for a missing distinction** [C99]. When all
current routes contradict practice, find an existing sender
crossing the two local pairs. Use its bit to make two new
routes with frozen reader calls. Start votes on the next
observation. Error on missing groupings fell from 35.02%
to 24.46% after eight reports, versus 29.49% with a random
message and 33.36% with a redundant one. No change on 944
representable tasks. Starting with the bit gave 8.85%. Waiting
saved 12.97% of total training calls but left just 3.03 more
reports per request on average. Wiring used a parity prior.
[Inspect what changed](/home/user/data/research/column/exp_00099/001_borrowed_pair/comparison.html).

**Use a task that really needs the right grouping** [C90].
Make each hidden sender indicate one two-bit pattern or its
complement. Keep XOR on top and change one raw bit per scene.
All 96 tasks had one viable grouping up to signs. Counting pair
requests picked that grouping on all 88 correctly discovered
input sets. It solved 87 tasks versus 24 with shuffled replies.
A direct table solved 88 and made fewer live errors. Eight
readers missed an input by the 256-scene cutoff. One correct
forecast relied on an unseen entry's default. Only eight of
twelve layouts passed. The XOR teaching assumption remains.
[Inspect the first missing signal](/home/user/data/research/column/exp_00090/001_hidden_logic/comparison.html).

**Wait for evidence about every input** [C93]. On a clean
one-bit walk, announce when four distinct positions have changed
the answer. Form groups when all readers have announced. All
192 input sets were right. With the same 1,024 scenes, solved
readers rose from 175 to 187. Reassigning the same waits lost
on both groups. Frozen errors fell from 1,827 to 113. The eight
late layouts made 1,218 more live mistakes. Five failures lacked
one output key each. A direct table solved 191 with zero frozen
errors. This assumes known input count and reliable changes.
[Compare the waits](/home/user/data/research/column/exp_00093/001_ready_pairs/comparison.html).

**Release a rule when all rivals have failed** [C101].
After discovery, track which of five possible two-input
functions still explain every observed change. Freeze when
only one remains or after 256 scenes. This closed all five
gaps in C93. Across 48 layouts, 382/384 solved against 375
with a fixed wait. Every rotation of the same waits lost.
Waiting for everyone after freezing tied on test errors but
cost 6,918 more live mistakes. All 251 remaining errors came
from one forced choice. A direct predictor starting on local
evidence made zero final test errors and fewer live mistakes
on every layout. The layered system beat it on both frozen
measures only at scene 640.
[Follow practice and release](/home/user/data/research/column/exp_00101/001_unique_rule/comparison.html).

**Keep waiting on a tie only when the delay is justified**
[C103]. Thirteen more lessons removed all 251 known errors.
Only one of 1,536 fresh senders needed the extension. Its guess
was right, so waiting cost 45 live errors for equal final
performance. The comparison with locally starting Direct at
640 failed in one fresh group. At 768 and 896, Wait led on
both frozen measures in both groups. Local still made fewer
live mistakes on all 192 layouts, 112,262 versus 214,732.
[Find the slow layout](/home/user/data/research/column/exp_00103/001_wait_for_evidence/comparison.html).

**Learn when an unchanged answer is informative** [C105].
With one input changing, an upper gate can hide changes to
a lower rule. Track the four patterns of the other pair's
inputs. A response to our own change proves the reader can
distinguish our outputs under that pattern. Only then trust
future silence in that context. All 3,162 silent lessons were
valid. Recovered 374/384 lower rules versus 325 trusting all
silence and 349 at random with matched counts. Grouping was
supplied. Excluding lower XOR removed the clear advantage.
Direct made 25 test errors against 1,050 with two layers.
[Trace the enabling inputs](/home/user/data/research/column/exp_00105/001_visible_changes/comparison.html).

**Keep the last observation in each context** [C107]. Store
two input bits, the teacher answer and validity in each of four
slots keyed by the partner's inputs. Compare across gaps and
trust a silent response only in a context that previously showed
sensitivity. Versus adjacent comparisons at matched cost, 14
wrong choices corrected and none lost. Across 48 fresh walks
test errors fell from 2,152 to 446. This uses experience memory.
Full records made identical fresh forecasts with fewer rule
checks. Direct lookup made 21 errors. True pairs were supplied.
[Replay a comparison](/home/user/data/research/column/exp_00107/001_context_bits/comparison.html).

**Test reuse on unfamiliar pairs** [C109]. Freeze C107
including mistakes. For each new task search 28 pairs of
signals and eight gates using only right or wrong feedback.
At 32 examples this solved 7,956/9,216 exactly. Learning
the detectors again solved 6,760. Shuffling learned tables
at equal cost solved 424. Supplying the four relevant raw
bits and searching partitions solved 8,665, though the
learned signals won on unseen raw patterns. By 64 examples
learning again led. All 1,092 failures with intact detectors
at 32 had a tie at zero mistakes. No candidate could solve
the other 168. Price the old training and 224 checks per
example. Original groups, gate family and task starts given.
[Inspect the remaining ties](/home/user/data/research/column/exp_00109/001_recombine_detectors/comparison.html).

**Ask where good predictions disagree** [C110]. Score the
32 offered inputs by the smaller side of the vote among
the best candidates. Buy four answers, rechecking after
each. Against a random selection doing the same work,
1,015 versus 292 wrong ties corrected. Held errors fell
from 18,853 to 6,052. Stopping when a tie ended, no perfect
fit remained or votes agreed used only 2,350 of 36,864
reports. It kept every exact solution but missed 220 more
answers on impossible tasks. With reliable binary feedback
either answer to a disagreement leaves a perfect fit.
Only a unanimous mistake can eliminate the last one.
Active relearning from raw pairs sometimes won.
[Inspect the offered inputs](/home/user/data/research/column/exp_00110/001_request_examples/comparison.html).

**Request raw evidence after every candidate has failed**
[C111]. Start with familiar detectors. After 32 reports
and after each of four chosen questions, check whether
any rule still fits perfectly. If none fits, ask for the
raw pairs on all paid rows and fit a larger rule family.
On 96 fresh layouts all 84 switches solved their tasks.
There were 1,486 held errors versus 4,146 staying, 3,337.79
for blind requests at equal cost, 5,845 always using raw
inputs and 6,298 switching without history. Just three
layouts triggered. Four impossible tasks escaped. This
requires reliable feedback and up to 612 bits of experience
per task. One earlier task regressed.
[Inspect a contradiction](/home/user/data/research/column/exp_00111/001_request_input/comparison.html).

**Choose questions using the memory you actually kept**
[C112]. Leave all 228 requests and the remaining answer
budget fixed. With the first 21 raw examples, choosing
questions from current disagreements solved 207 tasks
versus 159 with the full-history reader's fixed questions.
Full replay solved 224. Recovering 90% of the improvement
in each group needed 21 initial or 22 recent records with
adaptive questions, 30 either way with fixed questions.
Only ten affected layouts. No clear winner between first
and recent. Matching the full result still needed the first
30. Pay for the buffer even on tasks that never switch.
[Try the memory slider](/home/user/data/research/column/exp_00112/001_recent_history/comparison.html).

### Overlapping patch messages

Use a shared cell to read each 16 × 16 patch, with eight pixels
of overlap. Write three learned values at each of 4 × 4 locations.
A second shared cell compares two supplied groups of these values.
In [C113] the 467-parameter sender and 453-parameter receiver
solved 7,680/7,680 held side comparisons and 3,840/3,840 new
diagonals per start. Replacing the second endpoint scored half.
Starting the queries with opposing contrast gave perfect answers
at step 64 on both starts. Random starts caught up by 768. A linear
sender with the same nonlinear reader also passed. The task supplies
the routes and reuses every truth assignment. Test a variable
cue before claiming learned wiring.
[Inspect the plane](/home/user/data/research/column/exp_00113/001_patch_logic/comparison.html).

[C114] learned two addresses from request pictures using only final
answer feedback. One start solved every held comparison with the frozen
C113 readers. The other answered every side correctly when restricted
to sides but only 75% when all pairs were available. The same failure
appeared with a linear sender. **Test a claimed address with all routes
available.** [Toggle the choice set](/home/user/data/research/column/exp_00114/001_cue_endpoints/comparison.html).

[C115] let all six pairs compete while still asking only about sides.
The two matched rules both evaluated all six. Only All included all
six in the loss. It recovered the missing 240 addresses and all 5,760
previously missed answers on 11402. Both starts got 23,040/23,040 on
fresh scenes. Exchanged cues gave half. More early errors preceded
the improvement. The list of candidates and groups was supplied, and
the linear sender passed too. [Inspect the choices](/home/user/data/research/column/exp_00115/001_all_endpoints/comparison.html).

[C116] sent two ordered comparison values to a third cell.
Frozen routing solved all 73,728 withheld answers per start by 48
updates. Relearning addresses scored 47.20% and 49.61% and caught up
by 240. Shuffling a connection gave half. Continuing to update an
already fitted selector lost one start. Each primitive had been learned
earlier. Test a new combination separately from a new primitive.
[Swap the board roles](/home/user/data/research/column/exp_00116/001_recursive_reuse/comparison.html).
[C117] delayed selector training until update 49. All four trials
finished with perfect answers, yet missed addresses for 7–12 updates
each. Immediate updates lost half the answers on two starts. Freezing
retained all addresses. Probe after every update when the cost of a
wrong route is high. A sparse schedule missed all four temporary losses.
[Step through the failures](/home/user/data/research/column/exp_00117/001_release_selector/comparison.html).
[C118] reduced the selector rate from 0.005 to 0.0005 after 48 frozen
steps. The four C117 replays kept every address through all 192 active
updates. Weights changed on every step. The original rate lost routes
on 36 steps in total. Both rates finished with perfect final answers.
Fixed meanings leave adaptability open.
[Compare the two rates](/home/user/data/research/column/exp_00118/001_selector_rate/comparison.html).
[C119] exchanged the two top symbol meanings. Neither learning rate
acquired both changes on any start by 480. Restart learned on all
four but disrupted the untouched addresses. A permutation of frozen
outputs recovered all four after one complete 256-answer table.
This used a known change time and one shared remapping.
[Try the mappings](/home/user/data/research/column/exp_00119/001_selector_swap/comparison.html).
[C120] supplied one correct answer per image pair. Filter the 24
possible permutations after the first contradiction and wait until
one remains. All 276 changes were identified after 2–11 answers,
median four. Unaffected meanings stayed intact. While waiting, 173
of 818 errors gave an answer that every remaining map ruled out.
The rule assumes one change, noiseless feedback and reliable readers.
[Inspect the surviving maps](/home/user/data/research/column/exp_00120/001_selector_online/comparison.html).
[C121] tested 5% symmetric feedback noise. With a known error rate,
a one-change prior and 24 allowed address permutations, a 99% posterior
threshold recovered stably in 3–19 answers on all 1,104 changed
histories. One confident mistake affected two unchanged symbols for
three questions. Restarting exact elimination found all maps by
24 but stayed correct from then on in just 214 histories. Measure
the whole path after acquisition. Clean labels favored elimination.
[Follow the noisy decisions](/home/user/data/research/column/exp_00121/001_selector_noise/comparison.html).

[Back to the problem list](#find-a-tool)

## Transformer fundamentals

[Trainer](llm-fundamentals/dev/README.md) · [Evaluation](llm-fundamentals/dev/EVAL.md)

### Reference training and checkpoint tests

Before changing a model, reproduce a tiny language task, compare forward and backward calculations against a
reference, then save, reload and generate.

Separate inference [F2], training [F3] and device checks [F4]. The first small GPU run lacked checkpoint saving
[F5-GPU]. The self-contained trainer adds it [F6]. Treat its example losses as expectations. *Related* [F1] ·
[F5-CUDA]

### Banded feedforward weights

Test locality by allowing connections within a diagonal band. Mask gradients and reapply the mask after the
optimizer step. Try the expansion and contraction separately.

Masking the expansion hurt in [F8]. With bandwidth 256 on the contraction alone, validation loss was 2.3269
versus 2.3852 dense [F9]. Mask density alone tells us little about runtime. *Related* [F7]

### Causal block summaries and crossed channels

[Long-context catalog](LONG_CONTEXT.md) groups methods by bottleneck
and compares published hierarchical search with this repository’s
pooled history. Count the cost of finding a block as well as reading it.

[F143] packs QKV, output and feedforward weights into 128-wide groups.
Alternate AB/CD with AC/BD. Read the recent blocks exactly and use one
pooled key and value for each exponentially wider band of older blocks.
At fixed width this costs O(T log T) for T bytes. Cross beat fixed and
random grouping on two short TinyStories fits with 49% fewer parameters
than Dense. Local alone had slightly lower loss. In separate fits, erasing
the distant summaries cut repeated-digit accuracy from 97.27–100% to 12.5%.

Compare actual update times against fused full attention. Cross took 44%
longer for 8 × 2,048 but ran 2.90× as fast at 1 × 32,768 on the 4090.
Peak allocation was higher at that length. The long runs timed disposable
updates only. [Explore the crossover](/home/user/data/research/llm-fundamentals/exp_00143/001_crossed/comparison.html).
[Research notes](llm-fundamentals/00143-crossed/research.md).

[F144] captured the **whole GPU update** for both models. Change the
batch and rate in place. Verify optimizer steps and compare eager
displacement. At 8 × 2,048 replay cut Cross time 26.7% but it still took
15.4% longer than captured Dense. At 1 × 8,192 Cross ran 1.66× as fast.
These are disposable timing updates. [F146] trained 100k times per fit.
At 0.0015, both readers learned then deteriorated. At six minutes
Cross led by 1.736 bits/byte on one start and trailed by 0.171 on the
other. Both final comparisons favored Dense, but neither model wrote
coherent stories. Inspect stability before rating an architecture.
[Read the samples](/home/user/data/research/llm-fundamentals/exp_00146/001_stories/comparison.html).

[F148] crossed execution mode with peak learning rate on the 3090.
On the same Dense start, 0.0015 led at 7,700 updates but collapsed by
15,400 in both modes. At 20k the two runs at 0.0003 were within 0.00134
bits/byte of each other at 0.841–0.842. Confirm the full model stays
healthy before comparing capacity. [Inspect all four traces](/home/user/data/research/llm-fundamentals/exp_00148/001_rate/comparison.html).
[F149] tested 0.0003 for 100k updates. Dense reached 0.754 at
50k but collapsed by 70k. Cross collapsed by 20k. A check at
20k on Dense alone would have qualified a failing schedule. At 20k
Cross had 0/512 concentrated queries on layer one and 256/512 on
layer two. Inspect all layers when diagnosing a failure.
[Inspect the reversal](/home/user/data/research/llm-fundamentals/exp_00149/001_stories/comparison.html).
[F151] scaled each query and key to unit RMS before pooling.
At 0.0015, Dense and Cross both avoided the earlier failure through
20k steps on one start. They scored 0.84477 and 0.96283 bits/byte.
This costs 35.3% and 33.1% more time per update respectively.
Restore the normalization during inference. It adds no weights.
[Inspect the trajectories](/home/user/data/research/llm-fundamentals/exp_00151/001_scale/comparison.html).
[F152] identified 512 held stories and 32 near controls for a paired
name change. Both CPU reconstructions matched. The F154 Dense fit
failed the prerequisite. No model scored. [F158] changed the character name earlier in each of 512 stories.
All four primary readers solved all 32 near pilots. At 640+ bytes
the pooled readers gave the right answer in both variants in 0/128
cases each. Cross scored 84–86% on unaltered versions and just
50% on balanced variants. Full attention preserved a signal. Dense
got 52 and 63, Exact 41 and 44. Neither cleared 64 on both starts.
[Inspect both versions](/home/user/data/research/llm-fundamentals/exp_00158/001_names/comparison.html).
[F154] sustained Cross for 100k at 0.00012. Dense collapsed by
30k. Cross reached 0.94129 bits/byte but quickly lost track of
characters. Removing remote summaries cost just 0.00097 bits/byte.
[Read every sample](/home/user/data/research/llm-fundamentals/exp_00154/001_stories/comparison.html).
[F156] normalized both models for 100k and added crossed controls.
All eight fits stayed healthy. Tree pooled older blocks with full
channels. It led Dense on both starts (0.691 and 0.692 versus
0.705 and 0.699 bits/byte) at similar speed, with 5–7% more peak
memory. Grouping channels cost 0.088–0.095 even with full attention.
Only 1/16 samples from each of Dense and Cross held together by
one masked model review. Quality at predicting bytes is a limited
proxy for story consistency.
[Read and compare the models](/home/user/data/research/llm-fundamentals/exp_00156/001_stories/comparison.html). [F157] replaced the deferred plain
[F153] 8,192-byte trial. Cross ran 1.42× as fast and led at
six minutes but finished 0.08444 and 0.04931 bits/byte behind
Dense at equal data. Recompute loss with the class axis contiguous
and check it against FP64. Strided reductions on the same logits
exceeded our per-byte tolerance.
[Compare 8k training and stories](/home/user/data/research/llm-fundamentals/exp_00157/001_stories/comparison.html).
[F159] separated the costs on one 4090. Pooling with full channels
ran 1.00×, 1.50×, 1.99× and 2.66× as fast as Dense at 2k, 8k, 16k
and 32k respectively. Grouping channels increased time with both
types of attention. Measure the whole update including optimizer.
[F160] swapped all older summaries with disjoint passages at the
same offsets. At 8k the wrong story cost 0.002514 and 0.000031
bits/byte versus 0.010359 and 0.000352 for zeros. Neither start
showed a matching effect above 0.005. A nonempty unrelated slot
can recover most of the erasure loss. Use both controls.
[F161] Tree led Dense at 8,192 by 0.05717 and 0.05059 bits per
byte. Both had 3.22M parameters, the same initial weights per start
and 1.6384 billion target bytes. All 128 held blocks favored Tree on
each start, even with older summaries zeroed. Erasing them cost
0.00034 and 0.00063. Tree trained on a 4090, Dense on a 3090.
Use [F159] for the same-device timing. In the masked 8k review
7/16 Tree and 2/16 Dense samples were fluent. Neither reader kept
a consistent story in any sample. The paired-name result in [F158]
is from the 2k models. [Read every continuation](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/tree.html).
[F162] kept 16 exact positions per older range. Giving capitals and
their next three bytes priority recovered 106 and 112 of 128
paired names at 256–511 bytes in frozen Dense. Random got 1 and 9,
full attention 107 and 116. Ordinary loss went up by 0.41 and
1.22 bits/byte. The mask used a task-specific clue and inherited
copy skills. [Inspect direct access](/home/user/data/research/llm-fundamentals/exp_00162/001_landmarks/comparison.html).
[F163] reserved four initial keys in the same budget. It barely
changed loss relative to ordinary capital priority and gave no
consistent benefit over keeping bytes 64–67. In 63/128 far stories
the name was entirely in those first four positions. That overlap
accounted for every additional far success over Capitals.
[F164] tried all 16 layer patterns. Only restricting layer two
or layer three alone stayed within +0.05 bits per byte of full
attention. Restricting layer one alone cost 0.165 and 1.941.
Every configuration kept at least 94% of the 256–511 name count.
Check interacting layers separately. All passing patterns remain
quadratic. [Toggle layers](/home/user/data/research/llm-fundamentals/exp_00164/001_layers/comparison.html).

[F165] **isolate width from sequence length.** Keep ordinary causal
attention. On the 4090 at width 2,048 and length 512, crossing
128-wide groups inside each map (Butterfly) gave 2.39× throughput.
Rotating one pairing per map (Cycle) gave 3.89×. Fixed gave 4.09×.
At width 256 all three lost to Dense on median update time.
Butterfly scales as D log D for projections. Cycle needs log₂(D/64)
maps for full reach. All keep quadratic attention over tokens.
[Inspect the paths and timings](/home/user/data/research/llm-fundamentals/exp_00165/001_cost/comparison.html).

[F166] **Change partners when keeping the wider stream.** On 20k
updates of 4 × 512 open TinyStories bytes, Cycle beat Fixed by
0.061–0.144 bits per byte with identical starts. At width 2,048
Cycle took 191s versus 743–744s for Dense but lost by 0.140–0.143
bits per byte. Butterfly traded time for quality there and still
missed +0.05. It traded places with Cycle at 1,024. Use measured
learning curves. [Compare both starts and unfiltered stories](/home/user/data/research/llm-fundamentals/exp_00166/001_stories/comparison.html).

[F167] **Use a smaller Dense baseline.** A speedup at equal
width disappeared at similar parameter count on the same GPU.
On a 4090, Dense 512 finished 20k updates in about 68 seconds
against 191 for Cycle 2,048 and had lower loss on both starts.
Dense 1,024 spent another 13 seconds over Cycle and improved
by 0.109–0.111 bits per byte. All seven comparisons favored compact
Dense under the joint time and quality rule. These runs change
residual width and head count. [Inspect both starts](/home/user/data/research/llm-fundamentals/exp_00167/001_budget/comparison.html).

[F168] **Separate full-context use from next-byte loss.** Frozen
Cycle 2,048 chose the correct whole name in both versions in 93 and
101 of 116 stories after gaps of 256–511 bytes. Dense got 95 and
103. The first paired 95% interval reached −10.34 points, outside
the −10 margin. Eleven Cycle-only and thirteen Dense-only successes
explain the uncertainty. At 1,024 channels Cycle trailed by nine
and eight stories. [Try both names](/home/user/data/research/llm-fundamentals/exp_00168/001_names/comparison.html).

[F169] **Trade stages against local fan-in.** At 1,024 channels
and exactly 12.86M parameters, one 256-wide group stage per map
beat multiple 128-wide Butterfly stages by 0.032–0.071 bits per
byte in 250 versus 352 seconds. Changing partners once per layer
won one start and lost the other. The primary half-gap test split.
At 2,048 Cycle256 recovered 62–64% of the gap but still lost to
Dense 768 on time and loss. [Compare schedules](/home/user/data/research/llm-fundamentals/exp_00169/001_groups/comparison.html).

[F170] **Change the spelling and keep the story.** On 225 matched
stories, check both forms of an unseen spelling pair. Use the actual
input and target rows to exclude even substring exposure. Resample
by spelling pair. Cycle scored 219 and 222 familiar, then 205 and
196 invented. Fixed dropped to 141 and 191. Dense 512 reached 216
and 221 invented. Cycle always preferred Qumy over Qiqy in all 14
stories on both starts. With only 16 novel pairs and one familiar pair,
this cannot isolate the effect of frequency. [Compare versions](/home/user/data/research/llm-fundamentals/exp_00170/001_transfer/comparison.html).

[F171] **Measure cached decoding separately.** On one 4090 after
511 bytes at batch one, Cycle 2,048 took 0.239 ms versus 0.660 for
Dense 2,048. Dense 512 took 0.201 ms and only 4 MiB of KV against
16 MiB for both wider models. Poison cache slots, check that the
prefix survives, erase old values and compare to ordinary logits.
A single cached query must see the whole prefix. [Inspect all seven rounds](/home/user/data/research/llm-fundamentals/exp_00171/001_latency/comparison.html).

[F172] **Let the dense baseline change width.** On a 4090 at
512 bytes, compact Dense 768 trained in 135s versus 226–227s for
Cycle256 at 2,048. Dense also processed one cached byte in
0.236–0.237 ms versus 0.273–0.274 ms and slightly improved loss.
Cycle256 used 9.8% fewer weights. Keep this baseline when
testing any faster packing or mixed channel maps. [Compare the eight studies](/home/user/data/research/2026-12-29-channels/index.html).

[F173] **Match training time as well as updates.** On the same
4090 at width 2,048, giving Cycle and Butterfly the time spent
by Dense in [F166] reversed the 20k-update order twice. At about
743 seconds the mean open next-byte error was 16.70% for Cycle,
17.12% for Butterfly and 17.31% for Dense. Cycle saw 3.89× as
many bytes, Butterfly 2.39×. The decay horizon also changed.
Compare compact Dense at equal time before generalizing [F167].
[Inspect elapsed-time curves and stories](/home/user/data/research/llm-fundamentals/exp_00173/001_clock/comparison.html).

[F174] **Measure the best possible coverage first.** In two frozen
8k readers a four-leaf beam retained 91–92% of the maximum remote
probability available at that budget. The strongest distant leaf
was present 75–77% of the time against 38–40% for Recent.
Even perfect selection captured only 17–19% of total remote mass.
Keeping disjoint rejected nodes as means with a log count reduced
relative output error from 0.63–0.65 to 0.19. The history used
full attention. Check all-layer predictions and a summary-matched
Recent control before crediting search.

[F175] **Use the selected history at every layer.** On 16 open
8k report rows per start, the frozen F157 readers with search
and disjoint summaries beat the same budget with recency by
0.00581 and 0.02086 bits/byte. Both lost about 0.061 against
Full. The gap grew to 0.117–0.125 in the last quarter. Dropping
skipped summaries raised error from about 18% to 44–57%.
The per-query gather implementation was much slower than Full.

[F176] **Localize damage by restoring the computation.** Even though
some layer-one heads had large relative errors, restoring only
layer two recovered 52–53% of the F175 loss gap on both starts.
Restoring layer one recovered just 8–13%. Replacing all first-layer
remote detail with per-byte means cost 0.19 and 0.43 bits/byte
above Mean+. A full layer still makes the reader quadratic.

[F177] **Compare learned grouping with nearby time intervals.** In
layer two, keeping eight means per skipped region in time order
saved 0.00552 and 0.00671 bits/byte against one. Clustering keys
beat Time by 0.00170 on one start and lost 0.00057 on the other.
Both remained over 0.05 above Full. Test attention outputs and
ordinary loss separately. The latter includes error propagation.

[F180] **Share the addresses, rescore each query.** At 8K, using one
search per 32 queries with eight means per rejected node cost
0.00425 and 0.00931 bits/byte versus fresh search. It beat fixed
recency on one of two starts. It took 2.17–2.40 times as long as
Full even after a 16-fold improvement over the unshared reader.

[F181] **Time the whole prompt with a strong baseline.** Tree32 saved
4.24% at 32K on a 4090 with matched BF16 graphs. It still cost
1.97 times Full at 8K and added 0.067 bits/byte. Time32 missed
both gates. Check memory and cached decoding separately.

[F184] **Check the association with swapped values.** Swap the labels
of two distant records and ask both questions. Full recovered a
present digit on 368/384 and 384/384 inputs. It never answered
both questions correctly on one assignment. Require a competent
dense control before testing a change in access.

[F185] **Give a distant value local context before looking it up.** Add
half the previous byte embedding on input. Two adapted starts went
from no complete groups in F184 to all 96 on both probes. Delay two
also solved one start. The input change damaged the pretrained
language loss. Use these copies for the synthetic task only.

[F186] **Separate what the query sees from what the prefix retained.**
Change just the last read in every layer. A fresh query helped both
readers but neither passed. Literal markers solved one reader. Even
full final attention recovered only 71/96 groups on the other.

[F187] **Spend additional attention on a suffix.** On two synthetic
associations, one dense last row failed on one start. Restoring
32 positions in every layer first cleared all gates. Restoring
1024 solved every group. Confidence retries passed but missed
19 and 24 errors at confidence above 99%. Count the initial
sparse pass as well as every retry.

[F188] **Preserve one outlier before averaging.** In each subgroup,
keep the key farthest from the mean and its value. Average the
rest with count n−1. Both frozen synthetic readers qualified with
fully sparse attention. They solved 81–96 of 96 groups against
1–9 for equal-sized time splits and 3–17 for random exceptions.
No result on physical storage or video follows.

[F189] **Confirm rare-event benefits on ordinary text.** On TinyStories
the exceptional-key rule improved all 32 passages at both starts by
0.00982 and 0.00552 bits/byte over equal-time splits on average.
Native Full remained 0.030–0.034 better and 2.8–3.1 times faster.

[F190] **Restore a completed sequence from a short learned message.**
Eight layer-two states through one vector left 4.06% relative
squared error with positions versus 33.63% without. Frozen top
choices agreed 86.72% at boundaries. This compresses latent states.
The message is much larger than the original eight bytes.

[F191] **Test a new reader without updating the sender.**
A fresh decoder restored 89.86% of unseen groups exactly from
Ordered versus 4.41% Set and 0.41% Mean. Reassigning messages erased
all exact hits. This took supervision and a wide channel.

[F192] **Measure stored bits with both recipients.**
Four bits per coordinate retained 86.51% exact unseen groups
and 4.86% relative state error. Two bits left only 42.22% of
groups. The 128-byte payload exceeds raw text by 16×.

[F193] **Qualify each pairing before modifying a message.**
The overall 79% on unedited phrases hid just 24.61% exact on
big cat. Three alternatives exceeded 96%. The edit test stopped.

[F194] **Locate failure with matched phrases.**
The unedited code for new dog. produced ned wog. 295 times in
1,024 contexts. Direct new cat. reached 92.48%. Keep these cases
to isolate the source, encoder and reader before testing edits.

[F195] **Use a counterfactual name at native capacity.**
8K Tree got 13 and 3 pairs versus Dense 95 and 98 at 256–511
bytes. Zeroing remote entries gave 14 and 3. The stories are short
and reused. Extending trained context did not fix the failure.

[F196] **Check whether one update repeats.** The farthest-key tournament
recovered 97.30% of the maximum squared distance on two validation rows.
One-step graph and eager deltas differed by 3.81% at worst. Even Dense
missed the 2% limit. Timing was withheld.

[F197] **Cross the trained readout and the representation.**
Both direct probes read 1,024/1,024 instances of each phrase on the source.
On decoded states the new probe raised big cat. from 277 to 935 but
new dog. from 192 to only 344. A better reader can fix one failure and
leave another below the gate.

[F198] **Measure order and useful capacity separately.**
A second ordered codec restored 67.37% of bytes versus 24.46% without
positions. None of 4,096 whole groups survived. Keep the eight child
messages for 99.50% bytes and 85.96% next-choice agreement.

[F199] **Test deterministic replay and cost at the target length.**
Ordinary eager repeats differed by up to 3.80% in the first update.
Deterministic comparisons were exact. Key ran at 1.68–1.69× Dense
throughput on synthetic 8K training batches. At 2K it gained just 2%.

[F200] **Swap the past while holding recent states fixed.**
Both name choices followed old states under both recent contexts 94/128
times for Raw, 64 for Children and zero for Ordered. Four exact states
at the known position restored 92 versus zero at random. Charge the
cost of locating that detail before treating it as a method.

[F201] **Compare short matched training curves before scaling.**
At 6k on 8K TinyStories the Key reader used 1.249 bits per byte,
TreeRandom 1.313 and Dense 1.821. Key ran at 1.68× Dense throughput.
All hierarchical readers learned faster early. No long-memory claim.

[F202] **Compete within intervals and test a matched random survivor.**
At 8K, a tournament by key distance plus one mean for the rest
trained at 1.68× and 1.71× Dense speed, improving ordinary loss
by 0.061 and 0.055 bits per byte. Key answered 13 and 14 medium
name pairs versus random 4 and 4. Dense answered 97 and 95.

[F204] **Change the selector before crediting a memory read.** A query on
decoded roots chose four exact states for 16 strict wins versus 92
with known locations. First-page access scored 87 versus query 40.
Check early-position bias and count both stored and read bytes.

[F210] **Locate the layer that needs direct access.** In two frozen readers,
one wider fourth layer kept 92 and 90 medium name pairs versus Dense
95 and 98. The other individual layers kept at most two each. Ordinary
prediction loss more than tripled. Check both tasks after each intervention.

[F212] **Test a requested reread on the actual reader.** Retain raw K/V
from the cheap forward. Open all past keys at each layer for four
queries. Search gained four and six pairs over its base and displaced
controls. Local went from zero to 97 and 99. A request flag told
the model when to read. Extending the exact span hurt Local.

[F213] **Compare an exact layer with its narrow counterpart.** Three Key layers
plus a 512-byte exact lookback in layer four reached 1.1681 validation
bits per byte at 1.69× Dense in a short pilot. With only a 128-byte
lookback it took about the same time to reach 1.2811. Wider local
attention everywhere reached 1.1744. Check recall after full training.

[F214] **Train a wider exact final layer and measure its reach.**
Keep three Key layers and use four preceding 128-byte blocks at
the end. Bridge recovered 112 and 107 medium names. Narrowing
the trained window gave one each. Erasing lower summaries left
110 and 105. Both got zero at gaps of 640 bytes or more on the early stories.

[F215] **Ablate content and count separately.** Eight averages weighted by
the number of old keys recovered 92.92% and 89.42% of lost text
quality in the cropped reader. Unit votes and weighted zeros failed.
The required 90% recovery missed on one start. Only one far pair
on each start survived.

[F216] **Audit when a request arrives.** Seeing a capital and reopening
three queries retained 88 and 93 medium pairs in a cropped reader.
One byte later it retained 12 and 9. The initial itself was supplied.
Ordinary loss worsened and the final quarter got no requests.

[F217] **Change the absolute location at fixed gap.** A late full read
recovered 97 and 99 medium pairs near the opening but only 11 and
23 after adding 6,144 bytes. Search alone got 119 and 118 there.
Dense far recall improved too. Separate position signals from
the amount and content of preceding context.

[F218] **Change the index separately from the answer.** Decoding eight
child messages to find a four-state address raised strict old-name
wins to 26/128 from 16 for a root. Transferred addresses gave nine.
A raw scan gave 26 and a known address 92. Charge the extra decoder
work and retained index.

[F219] **Reopen only the final layer.** At an explicit request, restore
raw K/V attention on four query positions. Native Key went from
13 and 14 to 110 and 107 medium pairs. All layers together got
90 and 89 but made correct names less probable. Timing was given
and the first mention usually came early.

[F220] **Allocate by distance before searching.** Split older positions into
doubling age bands, keeping 32 means per band with counts. This
improved both starts versus uniform resolution and ran at 2.24×
Dense prompt throughput. Fold64 recovered only 10 and 18 far pairs.
All widths missed the joint quality test.

[F221] **Separate position codes from actual history.** Push an
entire story later with an ordinary prefix. Then give the original
story just those position vectors. Far Dense recall went from 41
and 42 to 107 and 105 with the prefix but fell to 6 and 8 with
the codes alone. That artificial start also changes the relation
between time and available history.

[F222] **Spread raw reads across several candidates.** With a
16-position budget, four separate reads chosen by rising attention
gave 67 strict old-name wins versus 29 for a single region and
26 with addresses from another story. Eight reads got 77. Keep
a first-page control. It won at 64 positions on this biased sample.

[F223] **Spend detail first at the window edge.** Moving votes into
the nearest excluded band improved over equal allocation by
0.01919 and 0.01959 bits per byte, keeping 1.72× Dense prompt
speed. At larger cost Fold128 kept 30 and 38 far pairs versus
Dense 33 and 41. It barely exceeded the 1.25× speed target.

[F224] **Check whether full reads make retrieval worse.** In Key,
a four-query final-layer request at a known time got 110 and 107
medium pairs early, falling to 13 and 17 behind 6,144 bytes.
Restricting the same request to recent keys gave 68 and 85.
Compare correct spelling costs as well as the number of wins.

[F225] **Count correct answers lost when expanding attention.** Four
requested reads gained 36 and 25 far wins from zero. On medium
pairs, they lost 99 and 96 previously correct answers and gained
only one and zero. Keep the original local answer as a separate
control when deciding whether to use remote evidence.

[F226] **Mix candidate byte probabilities offline.** On the same
teacher-forced streams use a fixed share from each reader
before adding log probabilities. A 10% share from a requested
full read preserved 121 and 119 medium answers but recovered
only two and one far pairs. Swapping the earlier source lowered
average correct cost too, despite zero far wins.

[F145] **separate finding a digit from choosing by order.** When two
remote digits differed, Dense chose the first 582 times and the second
583 times in 1,344 conflicts. Both Dense pilots missed the 90% gate.
The study stopped before testing pooling. Qualify clean and decoy
tasks separately. [Inspect the two-digit failures](/home/user/data/research/llm-fundamentals/exp_00145/001_rare_cue/comparison.html).

[F150] practiced on 128 copies, then 16, then one. Cross recovered
1,497 and 1,521 of 1,536 single digits even before the last phase.
After 2,400 updates both got every case. Direct got 951 and 1,328.
Erasing remote summaries gave 12.5%. The longer cues exposed the
answer 29.4 times as often. Separate ordering from exposure before
crediting the progression itself.
[Explore errors by digit](/home/user/data/research/llm-fundamentals/exp_00150/001_thin_cue/comparison.html).
[F155] matched the batches. Before any singleton practice, descending
passed on 4/4, alternating on 1/4 and reversed on 0/4. Alternating tied
descending once, ruling out the proposed ten-point lead on every start.
After 480 common single-copy updates all 12 fits scored 1,536/1,536.
At the end all passed and erasure gave chance. The digit stands out
among uppercase letters. Test a less distinctive cue in natural stories.
[Compare orders](/home/user/data/research/llm-fundamentals/exp_00155/001_order/comparison.html).

[F147] shortened the cue. At 128 copies Cross and the exact reader
with matched groups both solved every case. At 16 copies Cross got
929/1,536 and 1,536/1,536 while Exact stayed perfect. Removing remote
summaries restored chance. For one digit, Dense went from a perfect
pilot to 50% on the first main start. This stopped that comparison.
[Inspect the per-digit errors](/home/user/data/research/llm-fundamentals/exp_00147/001_typed_cue/comparison.html).

### Searching a tree of past tokens

[F587] limited every prefix of a mixed workload to a quarter of the original calls. With one return in 16 jobs the eight-call reserve kept 86.15% of the net benefit at 21.89% of permissions. A one-call reserve kept 43.24%. Retention dropped below 80% on frequent returns.

[F585] physically skipped calls in a batched replay. Detect saved 10.01% on intact windows and 4.37% on interrupted ones. Peak saved 10.57% and 5.30%. Common local work took roughly 78–80% of Original with existing indexes.

[F583] found 130 more sources than Sample on the F571 panel with 1.17% extra total time, at 8.84 times Recent. Packing cut 7.88 MB per bank but missed the 2% total speed target.

[F578] kept every F571 visit and both choices on 12,288 trials. Early stopping with packed 24-bit addresses cut pair storage by 35.36% and comparisons by 76.64%. Native lookup time fell 10.8%.

[F577] confirmed value selection on different stories. Two-thirds protected Value saved .02546 bits per interrupted ID versus Age4 and cost .00016 intact. It retained 109.1% of the source advantage of protected Full with 26.89% of the exact cache, though F558 short prompts predicted much better on these histories.

[F571] added 130 correct reader pairs over Sample with .001231 more balanced bits. Letting unordered pairs consume the whole budget lost 172 reader hits against the split. Each pair index added 22.28 MB.

[F568] kept the largest value vector and its key per quartet using 26.89% of the old exact reopening cache. This saved .03111 bits per interrupted ID vs .02355 with all 32 and .01624 with shifted offsets. Intact cost .00115 missed the .001 limit. Spreading quarter coverage over heads and layers saved .01737.

[F566] found that spreading visits across 16 clues instead of eight increased uncapped matches from 2,041 to 3,465 but cut actual lexical hits from 1,870 to 1,517. It cost 142 final pairs and .001397 balanced bits.

[F561] found an arrival advantage of 1.497 percentage points among pairs at 98,304 records. Uniform sampling recovered 55.4% of the pair gap but 31.8% of the forecast gap. Mix met its targets on later stories only.

[F559] saved .02355 bits per ID with 32 exact keys after interruptions against .01660 with the original eight. The added gain after subtracting Removed was .00515. Averaging the 32 keys and values into eight slots gave .00664 savings, well below sampling one of each four positions at .01761.

[F555] put 1,319 sources in two slots by alternating distinct proposals from two narrower searches. Full tree and lexical search alone reached 1,160 and 1,155. Shared gained .002797 and .001878 balanced bits per subword over those controls.

[F553] confirmed Found on different stories. It put 178 more sources in the Even pair than exact cosine and 69 more on RareKeys. Shared saved another .003181 and .001262 balanced bits per subword respectively. Even added 24 harmed missing continuations.

[F552] retained 100.3% of the benefit associated with the source using 1,024 regular anchors without word detection or masking at inference. Protected retrieval saved .01660 bits per ID after interruptions and cost .00055 intact. Measured word hits fell from 1,096 to 488 of 3,702.

[F548] found that requiring real inclusion during training recovered 1,023 Rare first hits versus two for size-matched forced insertion. The same 16 candidates ranked by exact cosine gave 927. On Fold Found gave 1,138 versus 907 by cosine.

[F547] stored unit directions and found 908/3,072 first versus 745 for sums. The same reader saved .00333 [.00193, .00477] more bits per subword present. No extra query work.

[F545] found a failure after forcing the true source into each training set. Combine chose 2/3,072 first on Rare. Simple cosine on 16 tree candidates gave 907 versus 745 with summed keys.

[F543] saved .01548 bits/ID on 2,048 interrupted 128-ID endings without announced repeats. The protected tree retained 90.25% of the scan gain with 12.81% of comparisons. Removing the source left .00461 savings. Intact text cost .00065 bits/ID extra.

[F541] kept .519 of .810 bits per transfer target under a .05-bit worst-case floor. The strongest safe scalar blend kept .244. First choices rose from 40 to 43 versus 65 unprotected. Small losses became more frequent.

[F540] found 737 first hits with recursion versus 745 with averaging on 49,152 records. Halving the wide budget lost 41 first hits [−61, −21].

[F539] found that adding visible-word likelihood to cosine won 89 vs 76 under exchange but 98 without the extra score. Adding likelihood to Key achieved 106 vs 88 exchanged and 104 without. A query signal can still disrupt a stronger ranking.

[F538] found 778 earlier records with summed directions versus 616 in direct search and 455 by following the best later event, all at 2,684 comparisons. Supplying the later event gave 799.

[F536] gave 97 reader wins on the F533 panel with clustered one-to-one training versus 98 raw and 99 with an exchanged question. F522 Joint reached 107 but kept 106 with the wrong question.

[F535] found that Guard cut ordinary extra bits from .001791 to .000857 on 65,536 forecasts but expected .000860 under equal-count uniform acceptance. The cost on 349 names without a matching remote spelling was .01455 against a .010 limit.

[F534] raised earlier-group hits from 75 to 127 of 384 on ordinary words held out as locator training centers. Next-word cost fell .810 bits [.584, 1.053] and correct first choices rose from 40 to 65. Random competitors gave 122 hits. Missing-source means passed but 99 of 384 removals lost over .05 bits.

[F533] confirmed the learned parent’s shortlist gain on different stories, 235/384 against 210. First hits rose by four and raw reader wins by three. Early gained eight wins while Later lost five. Adding the stored scalar gave 104 wins versus 107 for means.

[F532] found 312/384 groups with event links versus 267 with displaced links. Only 150 won the final comparison versus 147 for displaced links and 156 for direct question terms.

[F530] found that a local comparison kept 279 of 294 same-prefix Conflict wins against 218 with Learned and 263 with the same number of exchanged permissions. It retained 78/82 useful distant wins. Exact copies are an unusually favorable case for declining ties.

[F529] kept 240/384 correct groups among eight versus 199 for averaging, adding 17 [8, 27] first choices. The same 49,536-parameter correction was reused throughout the tree. Weighting alone broke even on first choices.

[F528] raised interrupted reader wins from 105 to 119/384 with the stored passage score. All 14 net gains came from early introductions. Retrieval failed the later floor. Among 384 true sources the score reduced correct identities from 149 to 136.

[F526] retained 21 of 24 net tree gains with a stored scalar. Hard Group reached 147/384, full scan 192. Scalar alone scored 57 on full banks and 350/384 target cues were near paragraph breaks.

[F525] trained a 32-token caller that kept 82/88 interrupted answers and all 31 full-vocabulary pairs at 14.13% ordinary calls. Against calibrated name mass the gain was 14 [6, 22].

[F523] confirmed the mined locator’s full-scan advantage with the frozen reader. Hard Scan kept all 103 previous interrupted wins and added 24, vs 109 total for Random. It retained exactly 266/295 intact wins. Hard Group gained 30 and lost 20, net +10 [−4, 24].

[F522] raised Hard Group hits from 126 to 150/384, but displacing only the correction’s questions still gave 148. The extra matching test failed. The correct address was absent from 185 lists.

[F521] kept 51/88 interrupted preferences with a .10 trigger and 13/31 both-first wins. Trigger added .000183 bits in 15,360 ordinary forecasts. Unconditional averaging kept 87/88 preferences but only 16/31 first choices.

[F520] found 157/384 groups with one mined negative per query, versus 132 originally and 137 with matched random training. Group reached 126 versus 112, with an uncertain difference. Of its 126 hits, 98 overlapped successful supplied-address reads.

[F519] found no gain from multiple trees at 280 actual scores per question. One, two and four trees solved 24, 23 and 24 of 128 interrupted pairs. Four nominated 33 possible wins. One kept 22 of 27 Scan wins and 76 of 83 intact wins at under half the scan scores.

[F518] found 370 combined wins versus 364.974 expected after reassigning hard choices within story strata. The attribution test was inconclusive (one-sided p=.0952).

[F517] kept 285/295 intact and 87/88 interrupted wins when mixing the short-distance proposal with Age4. The nine extra combined answers missed ten.

[F516] confirmed fixed-age retrieval on 384 other stories. The tree found 112 groups and solved 88 interrupted pairs. It retained 274/295 intact wins.

[F515] moved the same learned-address keys from age 256 to 128. Group solved 19 of 128 interrupted pairs against eight at 256 and zero with actual positions. It kept 76 of 83 intact Age4 wins. Shuffle tied at 19. Scan solved 27.

[F514] confirmed a fixed virtual age of 128 on 384 other 16K interruptions. Supplied addresses solved 297 pairs versus 153 at age 256 and zero with displaced groups. The same 231/238 original-distance wins survived.

[F513] found a 208-story advantage [189, 226] and .14120 bits saved when Search16 kept its own schedules instead of another input’s. Candidate counts matched on every head.

[F512] reused F444 proposals in Age4. Moving Group’s eight supplied keys to age 256 solved eight of 128 interrupted stories against zero at real positions, missing the ten-win target. Group retained 81/83 intact wins. Shuffle and Scan solved ten each.

[F511] placed exact groups 256 tokens before each question. It solved 39/128 and 153/384, against zero with displaced groups. It missed 80% retention twice. Exploratory age 128 solved 90/128.

[F510] supplied the correct eight IDs to Age4 at 16K. Advancing their rotary slots by the exact 15,360-ID interruption gave 70/128 paired wins versus zero at the real positions and zero for both displaced controls.

[F509] found equivalent mean loss within ±.002 against an independent history at width four on 43,008 other targets and 14,336 original ones.

[F508] confirmed wider search on the other 384 stories. It kept 256/275 answers with .00936 extra bits. All 182 gains over recent selection came outside its direct reach.

[F506] saved .11033 bits at 16K with 512 previous exact positions. Age4 met the preservation rule with 77/78 original dense answers.

[F505] kept at most 16 groups per scale plus the two exact local blocks. Limiting the old weight to 3840 words cut loss by 1.90297 bits at 16K.

[F504] passed dense replacement at width 16 with 73/78 original wins and .01115 extra bits, compared with 65/78 and .04433 for width eight.

[F503] changed only rotational frequencies. Three controls all fell short of 90% recovery and missed all interrupted pairs. Graded was best for word loss at 4.97909 against 2.14265 reset.

[F500] replaced two blank lines by single line breaks. Dense shifted toward the matching name on all 64 short pairs and solved five. LLTT solved one. No reader reached 16 and no distant answers were scored.

[F499] kept the dense rotary positions through pooling. Adding group mass then saved .03373 bits. Under local ranks it cost 2.43979 bits. Matching 78 dense wins still exchanged 13 stories each way.

[F495] stopped before comparing distant names. All five readers got 46–58 of 64 pairs with a nearby name and none across a short book. Blank lines also marked document boundaries in training.

[F494] read a transmitted address on 384 additional pairs. Interrupted wins rose from two to 87 versus 30 for both controls. Ordinary prediction saved .01832 bits, but the name-like upper bound was +.07873.

[F492] checked the same 14,336 predictions. Tree then local and Local beat Dense reset by .02977 and .03985 bits at 65K. Changing the earlier 61K changed 154 and zero first predictions.

[F489] sent one address from F461 to F420. Interrupted 4K wins rose from one to 25 versus 13 for displaced supervision and ten for nearby addresses. Intact wins were 84 versus 81 unassisted.

[F485] taught one head to find 165 interrupted 4K mentions with 0.4844% of Transformer weights changing. It solved 27 pairs against 12 under displaced training and seven under ordinary training.

[F480] gave Local the best ordinary 4K cost at 2.02693. Local retained 66 intact 16K pairs, versus 63 for Tree. LLTT improved recall over Local but saved only .01601 bits over Tree.

[F475] got 109 interrupted first choices with a single nomination and 133 with a distributed correction at lower cost. Every variant beat displaced gates and missed the ordinary and interrupted limits.

[F473] fed back 256 actual samples. The compact rolling tree cleared a 1.10× speed ratio from 16,384 and reached 4.68× at 262,144. At the latter length a separate 2,048-step tree run took .361–.363 ms per subword.

[F470] found no joint pass under absolute evidence or interruption supervision. All three variants cost at least .00529 extra bits per ordinary wordpiece. The best kept only 151 of 162 required interrupted pairs.

[F468] advanced the compact tree with at most five reusable graphs, matching 10,240 samples exactly. Switching key precision changed 31 of 32 continuations within 256 draws. Common openings lasted 95 tokens at the median.

[F465] learned to improve 4K interrupted first choices from 40 to 122 of 768. The cost on ordinary text was .00648 bits per subword. Priors of 1%, 10% and 50% all missed the joint criterion.

[F464] cut tree KV from 439 to 293 MiB at 65K. First choices agreed on 2,033 of 2,048 queries but 1,234 had at least one changed path.

[F462] bounded extra loss to .04 bits on every word. Actual interrupted names gained 2.067 bits at 4K. Top-ten hits rose from 216 to 360 but top-one stayed at 40/768, with 92 strict paired wins.

[F461] trained a head to choose the earlier address while the whole reader learned. It opened 168 of 256 interrupted cues, against 47 with a displaced address and 43 without auxiliary training. Paired wins were 34, 13 and seven.

[F459] found a hidden cost of .18380 bits per ordinary subword for Relative. Typed kept 169/179 interrupted wins at 4K by count and protected non-name probabilities. Eligible positions still cost .61756 bits each.

[F458] measured 4.92–4.93× throughput for appending known tokens at 262K in fixed CUDA graphs, 3.02× at 131K. Python dispatch gave 1.19× at 262K. Graph setup, sampling and prefill were excluded.

[F456] closed each chronological group once, preserving 2,038/2,048 full tree choices at 65K. K and V used 439 MiB against 256 dense. Check the loss tail as well as the mean.

[F454] used two complementary 50% schedules. All mixtures gained 11–16 intact wins over all interruptions and still trailed intact practice by 18–26 at 4K. None solved more than one interrupted pair.

[F452] checked 384 more stories with different breaks. Relative got 270 intact and 170 interrupted at 4K, preserving 90% of each stronger view. Its advantage over the displaced weights was uncertain. The beam missed 16K retention.

[F450] used the best local and remote locator scores. At 4K Relative got 80 intact and 55 interrupted pairs. Hard selection missed retention at 16K. The advantage over fixed blending is unresolved.

[F448] weighted two contexts by their fit to 32 visible IDs. Adaptive mixing solved 85 intact and 16 interrupted pairs at 4K. Equal mixing solved 82 and 48.

[F446] upweighted one repeated word in each of 32,768 stories. At 4K the dense reader gained 32 interrupted pairs at a cost of 34 intact. The tree gained seven and lost 37. At 16K neither solved a break.

[F445] held lookup fixed and copied 49 IDs into short context. Interrupted wins rose from 26 to 60/128 at 4K. The word alone gave eight. Intact wins fell from 85 recent to 62.

[F444] limited search to eight branches. At 16K that cost 18.83% of the scan comparisons but solved 12/128 interrupted pairs versus 17 with a scan. Shuffle solved ten.

[F441] trained a separate locator on 131,072 masked repetitions. It raised interrupted 4K pairs from 1 to 26/128 versus six with word counts, losing eight intact wins.

[F438] forced the earlier name group to open at the query. At 4K it solved 55/128 interrupted pairs versus 1 freely and 15 with a neighboring hint. At 16K it solved 45 versus 1 and 5.

[F435] reset the same stream every 1K or 4K. Dense gained 52 intact 4K wins with fewer resets, the tree lost nine. Longer training recovered zero and one interrupted pairs respectively.

[F433] recomputed the fused tree during backward. Both 800-step runs were over 9× faster than the original gathered tree with 8.98% of its peak memory and within two paired wins. Dense still trained faster at 1,024.

[F431] kept 76/128 tree wins against one Dense when filling before the story at 65,536. Both scored zero interrupted pairs. No answer query opened the distant name at any inserted length.

[F429] found a 1.31× prefill speedup at 65,536 and 4.47–4.49× at 262,144 over FlashAttention on the 3090. Both passes were slower at 32K. The tree needed 22% more temporary allocation.

[F427] reserved four recent branches at each level, saving .01996 bits at the cost of 25 wins net. Reserving two kept 366 but saved only .01352. Early4 worsened both.

[F423] fused the walk and reduced prefill from 82.82 to 7.07 ms at 1,024. Dense took 3.00 ms. The gap narrowed to about 7% at 32,768, where Dense still won twice.

[F420] adapted the whole model to recursive attention over 800 matched updates. Learned and Dense each won 377/512, sharing 329. Learned spent .0972 extra bits per ID. Fixed recent descent solved five at about the same text loss as Learned.

[F415] solved 285 of 512 name edits with learned summary keys versus 261 with averaging and 371 with full attention. Latest solved five. The learned selector opened the cue on both prompts in 489 stories but lost 206 of those pairs.

[Study and reproduction](FOLD_STUDY.md) · [Inspect a query](/home/user/data/research/2026-12-29-fold/index.html)
· [Offline guide with sources](/home/user/data/research/2026-12-29-fold.zip)

Use this when summaries preserve ordinary predictions but hide a specific
detail. Start with [F248] for the trained 8K reader and [F247] for
one-byte updates. Keep the same weights and disable search to measure
what reopening the tree contributes. Check exact key and value storage
separately with [F255] and [F256]. Requalify full attention at any new
length before interpreting a retrieval failure.

[F227] **Move the same stories deep into the prompt.** Adding 6,144 bytes
kept gaps and block offsets fixed. Fold128 got 83 and 78 far pairs
against 106 and 103 for Dense. Its 1.26× prompt speed used 773 MiB
at peak against 262 MiB for Dense. Front64 gained 22 and 31 far
pairs over Fold64 at identical slots.

[F228] **Test beyond the singleton band.** All medium names fit the
last exact window. On fresh stories with shuffled offsets, Fold128
retained 59 and 68 far pairs versus 109 and 114 for Dense, with
zero new wins. Only 28 of 128 far first names fit even the nearest
extra band as individual entries. Use both gaps and report coverage.

[F230] **Keep nodes fixed and choose the read boundary.** Opening recent
children beat equally costly old ones by 0.01588 and 0.01806 bits
per byte, at 1.57× Dense prompt speed. It recovered 113 and 103
distant pairs against 83 and 78 for Fold128. The final layer
could see 115 of 128 first names individually. Check a larger
exact window before crediting compression.

[F231] **Use changed details to audit ordinary training.** In 5,000
matched updates Fold128 beat continued Dense by about 0.0036
bits per byte. It missed all four distant-name targets. On
scattered prompts it reached 52 and 68 pairs against 101 and
116. Its training took 2.68× the time despite faster prompt
inference. These were short continuations on reused training data.

[F232] **Delay merges to implement recent-first reading.** The fixed
schedule needs at most one merge per layer at a block retirement.
Streaming 8,192 bytes used 8.75 MiB versus 64 MiB for Dense, with
3.67× throughput on one 3090. Loss was higher. Arbitrary reopening
requires extra storage for discarded nodes.

[F233] **Separate memory access from average loss by layer.** Restoring
only layer four recovered 92% and 87% of the net deficit on far
names. Restoring only the earlier stack recovered 6% and 17%,
yet closed most of the ordinary text gap. A single Dense layer
is still quadratic. Use this as a diagnosis before spending extra
reads on the entire network.

[F234] **Check both truncated and compressed histories.** Against an exact
window at the same score count, Recent saved 0.702 and 0.556 bits
per byte. Dropping all pooled nodes hurt even more. Of 46 far
names actually pooled at answer time, Recent kept just 12 and
14 versus Dense 36 and 38. Inspect which entries remain intact.

[F235] **Stop if the reference struggles too.** Moving every earlier
spelling beyond the last individual key left Dense with 47 and
56 wins in 96 cases. One start missed the 48-win floor. Separate
agreement with exact attention from successful retrieval. No
compressed model was scored on the report stories in this test.

[F236] **Reopen selected means in the last layer.** Starting 32 paths per
head, following the stronger child and retaining every sibling
raised 85 and 87 pairs to 109 and 110. Displacing the starts gave
87 and 88 with matched dots. Four paths already got 108 on both
starts. Check runtime on ordinary queries and transfer beyond
this open story set.

[F237] **Keep the cold children addressable.** Archiving evicted siblings
retained all 256 original leaves and 221 parents, at 0.14% median
write overhead. One leaf cost 26 µs to fetch. Count 110.5 MiB of
pinned host storage plus 8.75 MiB of GPU history. The 2.23 ms
full last-layer read exceeds one ordinary streamed byte.

[F238] **Evaluate selective access again after learning.** Training
all four Recent layers on ordinary text brought down average
loss, while scattered far pairs fell from 85 and 87 to 81 and
85. A full last layer at the end gave 93 and 107 but cost 13
and 17 pairs on the shifted prompts. Monitor both placements
for changes in the usefulness of old detail.

[F239] **Separate approximation from answer quality.** On 96 long
contexts, four paths reduced divergence to an exact fourth-layer
read by 77.7% and 85.6%. Displacing those paths lost nearly
all of the benefit. Queries were chosen just before names.
F235 stays blocked for recall.

[F240] **Charge for every query.** A device-resident heap and
four-path update kept all F236 Key4 choices unchanged. It
processed 8K prompts at 1.75× FP32 Dense throughput on a
3090. It took 6% longer than Recent and more than four times
the peak memory of Dense. Test optimized lower precision
before extrapolating to training or generation.

[F241] **Validate search on both sides of adaptation.** On
the trained Recent readers, four paths regained 21 and 24
net scattered pairs. Moving those paths by half a node
gained none. A full last layer lost 13 and 17 shifted pairs
while Key4 gained two each. Check ordinary inference on the
same checkpoints before claiming both benefits together.

[F242] **Test details unavailable as individual keys.** In 256
new stories all previous spelling bytes were pooled in layer
four. Query-chosen paths gained 124 and 120 pairs over the
fixed tree. Displaced paths gained zero and one at the same
dot count. The first letter lay in groups of just two or
four in 255 cases. Test larger groups separately.

[F243] **Budget extra reads from the strongest pooled score.**
Subtract the initial log normalizer from the best unweighted
pooled logit. Searching on the highest tenth of calibrated
scores retained 91% and 81% of the name gain but just 42%
and 34% of the ordinary reduction in JS divergence to Full.
Check the actual rate separately on each kind of traffic.

[F244] **Match precision and optimized kernels.** On the 3090,
BF16 Key4 with graph capture was slower than Flash Dense
at 2K, crossed over by 4K, reached 1.26× at 8K and about
2.65× at 32K. Only 8K has a quality check. These original
weights still cost 0.022 and 0.028 extra bits/byte.

[F245] **Evaluate one reader on both goals.** Ordinary Recent
training followed by Key4 at all eligible positions achieved
186 and 221 of 256 paired spellings against continued Dense
168 and 211. Loss on 32 separate passages was about 0.004
bits/byte lower at 1.44× Dense throughput. FP32 peak memory
still exceeded Dense by over four times on the RTX 4090.

[F246] **Hold placement fixed when varying depth.** Grouping
twice as many neighbors per entry still met the spelling goal
with four paths per head. At fourfold and eightfold width,
32 paths met it. At sixteenfold neither search sufficed.
Count the work of reading parents and following children
separately. Saving scores at one stage can cost more later.

[F247] **Use the same fast kernel for the control.** Retaining
all final-layer children on device and opening four paths
each eligible step cost about 3% versus Recent. Dense took
203 instead of 3,102 microseconds per byte with the new page
reduction. Key4 reached 1.15× matched Dense speed. The
earlier 3.67× streaming result does not generalize.

[F248] **Use trained Key4 as the 8K reference.** At 8,192 bytes,
F238 ordinary training plus F244 BF16 Key4 produced 184 and
222 of 256 strict spelling pairs versus continued Flash Dense
168 and 212. Its average loss on 32 passages was about 0.004
bits/byte lower and its throughput 1.26× Dense. Its graph
pool was 256 vs 174 MiB. Recheck quality if length changes.

[F249] **Requalify even a strong baseline at new positions.**
Prepending real text beyond 8K reduced trained Dense to zero
and one of 128 pairs at both 16K and 32K. Its ordinary
loss reached 4.87–5.36 bits/byte. Neither longer prompt
qualified for comparing the tree. Keep raw speed separate
from demonstrated useful context length.

[F250] **Spend more splits early and reconsider siblings.**
At 8× width, opening 32, 32, 16, 16, 8, 8, 8, 8 groups
in successive rounds gave 199 and 204 wins versus 182 and
189 in reverse order. Keep the same number of scores and
votes. Charge for ranking too, about 6,438 padded input
entries per head in this implementation.

[F251] **Test the intervals the reader actually chose.** Retain
only the paths whose starting means include a byte of the
earlier name. They preserved 123 of 124 and 119 of 121 rescued
pairs. Restoring those parents lost 117 rescues on each start.
These are privileged diagnostic interventions. The original
query selects its four paths without earlier address hints.

[F252] **Move positions without adding keys.** Reassigning
8K bytes the next 8K of position codes erased all Dense pilot
wins and raised loss to 4.27 and 4.29 bits/byte. Wrap, Uniform
and Selective all missed the longer pilot conditions. A code
offset alone suffices to induce failure in these starts.

[F253] **Keep earlier siblings available.** Ranking only descendants
of the first 32 groups preserved all paired decisions at 8×
and 16× with 14.40% and 14.49% of the original ranking inputs.
Keeping just the latest children missed the bit limit.

[F254] **Check both ends after extending context.** Training at
16K for 1,000 steps cut Dense loss by over half in the new
region but yielded just 3 and 6 of 128 paired recalls. All
six reader and start combinations regressed on the old 8K
passages. Recheck the original range before accepting a fix.

[F255] **Preserve the link between keys and values.** Child scores
with parent values kept just 42–43% of Key4’s net gain.
Swapping values between final siblings brought accuracy below
the starting tree. Child values with equal parent scores
recover the parent mean by construction.

[F256] **Keep one sibling difference.** The parent already stores
the mean. Save half the difference and add or subtract on descent.
With exact keys and 68 bytes per difference, Detail8 used 13.28%
of the retired FP32 value bytes and matched all 512 Key4 pair
decisions. Test deeper descents and streaming speed separately.

### Packing subwords into learned summaries

[F680] Check the direction of a representation error with one-slot replacements and matched angular perturbations. Across four readers, all 631 errors after masked S2 recovery with RP involved Billy as first mention. Restoring the true first vector or rewriting from decoded words fixed every error. Changing the probe seed did not fix the bias. These readers share a design and training set. All four parents were fixed.

[F679] Remove an input before writing, measure shared mistakes, and score the readout per identity even on perfect passages. With S2 hidden, ordered reconstruction plus masking recovered 4,095/4,096 complete triples and 97.71% of familiar transfers. Rewriting through text recovered every triple and transfer. Agreement alone reduced missing-middle triple recovery from 93.53% to 83.57%. All 141 role errors after masking involved Billy despite perfect transfer text.

[F678] Include both a cheap slot join and a decode-and-rewrite control when testing overlapping summaries. The frozen S2 reader recovered 6,144/6,144 familiar transfers. A binary root using only the endpoints matched it after decoding and rewriting the middle. Joining the inner slots recovered 55.58% of transfers and zero complete windows. The original probe failed on shifted grammar.

[Study](SUBWORD_STUDY.md) · [Design](LEARNED_SUMMARIES.md#from-subwords-to-summary-vectors) · [Proposed test of meaning across merges](RECURSIVE_SUMMARIES.md)

Start with the source text. Recheck names and distances after
tokenization. Use a separate decoder invocation with no access to
source tokens when testing what the summary carries. Compare the
number of positions and the actual bits in the message separately.

[F257] **Verify the text interface first.** A training-only 10,000-piece
tokenizer needed 24.21% as many positions. All 1.65 billion open bytes
round-tripped exactly. Record byte and token distances after conversion.
A fixed window sees about four times as much text on average.

[F258] **Recheck cue exposure after retokenizing.** The uncompressed
reader won 118/128 nearby, 93/128 farther and 160/256 transfer
pairs. A 128-token window covers every nearby cue and none of the
other groups. Verify cost reductions on long vocabulary axes. The
initial FP32 passage check failed. The repeated run with analytic
controls and FP64 reporting passed.

[F259] **Replace each message separately.** Two continuous summary
requests learned to carry different halves. Replacing the first
damaged the last four tokens. Reversing slot order preserved
99.72% token accuracy. Exact spans reached 97.96% against
98.10% for contextual means. Both cost 1,024 bytes for 16 bytes
of IDs. The three-byte pair collapsed to a constant.

[F261] **Separate a better start from a better objective.** With
a trained language prior the original hard pair stayed active and
recovered 35.91% of tokens. Both continuous methods still missed
every reversed-order event. Text embedding magnitudes also grew
eightfold, so the discrete gain cannot be attributed to language
alone.

[F262] **Check discrete collapse at fixed bits.** Training the selected
symbols from the reader avoided the constant pair seen in F259.
Adding a mild penalty on uneven soft usage raised 5k validation
accuracy from 35.38% to 50.41%. Spread recovered 52.81% of report
tokens at 24 bits, yet only 6.25% of complete spans.

[F263] **Unpack the whole tree.** One shared writer and reader per arm
recovered 98.28% of IDs from 64 via contextual averaging, against
95.38% with learned requests. Both chose the correct sibling almost
perfectly. Whole spans separated them more clearly, 49.95% vs
14.70%. Both FP16 roots cost eight times the original IDs.

[F264] **Split code vectors into independent groups.** With four
4,096-way choices per slot the packet took 12 bytes and recovered
93.88% of the original eight subwords, 67.59% of full spans.
G1 at three bytes recovered 6.62% of whole spans. G4 had no
conflicting packets on this panel but directly unpacked only 14.90%
of the controlled F260 transfer events.

[F279] **Score a deep tree by frequency.** A single 1,024-byte root
restored 71.24% of 256 subwords including 87.62% of the frequent
100 and 40.71% of everything else. First expansion cosine was
0.965. No complete passages survived.

[F311] **Split by phrase exposure.** Of 16,384 short test windows,
46.61% occurred in training. Among absent phrases G4 scored
51.26% exact and Mean 96.91%. The 64- and 256-ID passages
had zero full matches. Count lost perfect answers alongside gains.

### Pricing a discrete memory tree

[Study](SUBWORD_STUDY.md#pricing-a-discrete-memory-tree) · Unique packets can still lose detail. Ordinary lossless codes were cheaper than the corrected neural record in F282.

[F266] **Count bits at each edge.** Rounding Mean once to four bits per
number kept 93.56% of subwords. Rounding every edge left 60.73%.
All 2,048 one-bit roots were distinct, yet only 10.05% of tokens
survived root rounding. Train through the deployed channel.

[F270] **Train through the actual wire.** At 64 bytes F270 raised
64-token recovery from 10.05% to 69.86% with no exact blocks.
Ramping the rounding made little difference. The 128-byte arm
got 91.78% of IDs but only 4.00% of passages.

[F272] **Protect the starting alphabet.** Shared end-to-end categorical
training reduced held-out leaf accuracy from 93.90% to 29.45%.
Recovering 32.07% of immediate leaf symbols gave only 0.043%
intact child packets. Check preclip norms, near-tied dictionary
vectors and a copy baseline using the undamaged starting model.

[F274] **Check child recovery separately.** F274 froze the leaf and
dictionary at 93.90% recovery. No complete packets survived parent
decoding. All 2,048 roots were different. Keeping one genuine
leaf instead still beat the learned parent at all larger spans.

[F280] **Measure whole-span survival.** At 96 bytes for 64 subwords,
85.45% of IDs and only six of 2,048 complete spans survived.
Another seven bytes for ternary levels gained 0.49 points. Both
used distinct packets throughout.

[F282] **Charge for repair.** The 64-byte sign root with a mismatch mask,
corrections and direct fallback used 107.93 bytes per passage.
Base-10,000 took 107.01 and Huffman 76.70. Corrections assume
exact replay of the original reader.

[F291] **Match hard channels by transmitted bits.** Learning
64 grouped IDs per 64 subwords beat matched scalar rounding
by 0.55 points but still reached only 86.06% at 96 bytes.
All fields varied. Fourteen of 2,048 texts survived exactly.

[F298] **Charge every rounding step.** Under the same root budget
of 96 bytes per 64 subwords, trained root-only rounding gave
85.45%, hard writes 70.49% and hard writes and expansions
60.20%. No exact children emerged from the last path.

[F305] **Check the original at every rewrite.** Mean had 1,025
stable errors among 2,048 passages. Hybrid drifted to 73.65%
and Edges to 22.28% over 16 passes. Keep an exact original
for critical words even when successive copies agree.

[F319] **Recheck the gain after quantization.** Starting
F291 from Eight gave 86.55% correct IDs at 96 bytes, up
0.49 points. Only 12/2,048 entire passages survived.
All 2,048 root packets differed.

### Practicing unpredictable symbols

[Study](SUBWORD_STUDY.md#practicing-unpredictable-symbols) · An old recording can become unreadable even if every target remains writable. Gains can reflect frequency, missing context or an easier route to copying.

[F292] **Count types as well as tokens.** Test whether familiar IDs
are still readable in at least 24 of 32 fixed placements. F263
Mean lost 810 of 5,281 eligible IDs completely. Real stories
confirmed 763 of 776 represented losses. Test at the original
leaf before blaming the deeper decoder.

[F295] **Intervene on both sides of a tied table separately.** Restoring
all old rows after learning destroyed ordinary readback. Restoring
only input lengths fixed 22 markers and broke 68. Preventing drift
during training is a different intervention.

[F296] **Include infrequent inputs in reconstruction practice.**
Replacing one subword in 64 on both sides cut losses from 813
to 274 and raised exact passage reading from 49.95% to 57.08%.
Freezing the text table preserved more words at eight but
only 21.34% of complete passages.

[F314] **Practice copying unpredictable symbols.** Four and eight
random IDs per 64 improved exact clean reconstruction from
49.95% to 80.52% and 89.99%. Both eliminated the 813 primary
losses. Neither read even 1% of old leaf markers. Test both
versions of the wire.

[F321] **Repeat the change with different passages.** A
second identically initialized pair got 1,134/2,048 complete
passages without substitutions and 1,864 with eight. Both
copied the changed text. Their starting leaf checkpoint,
corpus and tokenizer were shared with the earlier experiment.

[F324] continued [F314] with or without replacements through two more levels. Random preserved 89.99% of 64-ID spans exactly, versus 51.76% clean. At 256 IDs it lost 4.52 points of token accuracy, 64.45% versus 68.97%. One 256 or two 128 messages never recovered a passage exactly. Four 64s restored 351/512 versus 57/512, at four times the root cost. Keep shorter children available.

[F335] shifted half of [F324] packet supervision to generated descendants. Correct leaf cosine rose from 0.445 to 0.937 and wrong sibling cosine rose from 0.245 to 0.762. The target margin shrank. Token readback fell from 68.97% to 68.52%, despite similar shorter messages. Compare distinguishability and actual reads.

[F343] held [F324] at 1,024 bytes per 256 IDs. Two 128-ID messages at 8 bits per coordinate recovered 91.68% versus 68.97% with one FP16 root. Four 64s at 4 bits restored more distinct ID types, 2,051 vs 1,613 of 3,930. At 512 IDs four eight-bit messages got 91.54% for 2,048 bytes. No exact passages. Packed source is smaller.

[F346] trained across a four-bit bottleneck on 64-ID messages. Recovery reached 98.78% vs 92.04% in the clean pair. The pair practicing unpredictable IDs reached 99.70% and 276 intact 256-ID passages, versus zero with matched FP16 practice. The complete record still costs 1,024 bytes against 448 packed.

[F357] trained 128-ID messages directly at three bits. Readback improved by 50.44 points but reached only 76.04% in 384 bytes. Four bits reached 84.53% in 512 bytes. All 512 records were distinct and none were intact.

[F367] kept storage fixed and doubled the number of roots. Four 64s beat two 128s by 5.70 and 6.21 points at 384 and 512 bytes per 256 IDs.

[F396] kept old messages readable while learning forecasts at two resolutions. The old writer encoded current text for the changing decoder. Complete old reads rose from zero to 1,920 of 2,048.

[F403] found that protecting the original format for a second extension kept 1,946 of 2,048 oldest records readable. Protecting only the latest kept 1,757 despite 99.742% ID accuracy.

[F411] recovered 185 more original records than latest-only practice and 17 more intermediate records than original-only. The two frozen writers split each batch, keeping one practice loss per input.

### Reading messages after the writer changes

[F493] compared the selected passage with Recent on the last 24 visible IDs. At a gap of 96, 546 of 588 new permissions were correct. Both panels more than doubled Selective gains, but kept 35–38% of Soft. At 524,288 the original lead chose 24 true records versus 18 at the same count.

[F490] kept earlier forecasts fixed and charged for eight shadow predictions. At 524,288 a second chance retained 79.21% of Soft savings versus 76.02% for permanent silence. The low starting weight retained 99.72% but caused many small penalties. Only seven of 1,192 harmed missing cases cost more than .1 bit.

[F488] read exact stored passages from F481. Pair kept Full forecast savings at both large sizes. At 524,288 it saved .02691 bits per subword versus .01834 after single-tag search. Selective cut missing-source harm from 1,192 to 7 of 1,536 but kept 76% of Soft gain.

[F486] found the right passage won 3,499 of 3,499 times offered on adjacent text but only 2,328 of 3,150 after hiding 96 subwords. Supplied addresses still saved 0.206 and 0.207 bits per subword. Selective used just 298 correct winners.

[F483] calibrated on F471, then on F476 cut high permissions on absent questions from 201 to 31 of 3,072. Removing the small weight on refusals reduced harmed questions from 2,654 to 25. This kept 89.39% of the present gain, just below 90%.

[F482] found that G0 itself offered only 93 of 1,536 targets in an all-G0 bank. G5 queries on G0 keys found 117 and rebuilt keys found 447. Keeping every old encoder could not preserve a good ranking that had never existed here.

[F481] used unordered pairs of eight fixed tags to keep all 221 Full hits and add one at 524,288 records. F479 retained 107 at the same 608-visit limit. Pair cost 3.76× the address bytes and lost 417 Full hits on the smallest bank.

[F479] searched the shortest lists first and rescored eight tags per reached record. A 512-visit cap got 402 correct top-eight lists versus 408 exhaustive at 65,536. At 524,288 that rule managed 136 versus 221. Full itself fell from 67.1% to 14.4%.

[F476] confirmed eight rare IDs beat sixteen by 77 targets out of 3,072 and 0.00781 bits per subword on fresh stories. High weights on missing records reached 6.54%, above the 5% target.

[F474] found that mapping query coordinates can make old keys dominate. Chained ridge offered 325 oldest passages versus 1 without alignment, but just 41 newest versus 503. Within an all-old bank ridge fell from 117 to 92. Both mappings failed six-date balance.

[F471] put 993 of 1,536 targets in the top eight with 16 rare subwords at 32 bytes plus one 40 KB table. Rebuilding kept 99.78–100.24% of the benefit. All words with fixed weights found 995. Eight rare IDs led at 1,030 on the repeated panel.

[F457] found 1 of 1,536 oldest passages exactly with saved mixed keys despite 1,476 direct reads. Rebuilding recovered 425. Lexical recovered 913 and kept 99.40–99.93% of literal gains at 117.57 extra bytes per record.

[F442] kept every archive above 94% exact with the first and preceding writers. The original writer alone passed too. Latest fell from 1,945 correct oldest reads to 11 while continuing to improve at ordering.

[F437] confirmed both probability blends on 1,536 different stories with old thresholds. Updating weights kept 100.07–102.49% and capped excess costs at two bits per question, yet slightly hurt over eight in ten missing cases. Strict missed one retention bound.

[F436] kept 94.50–94.57% of present savings with stricter refusal on F430. Updating a blend kept 99.96–101.36% and capped losses at two bits per question, but cost two reads and hurt over 1,700 missing cases slightly.

[F430] found that refusing weak matches raised savings on adjacent passages from .07687 to .15710 bits per target. Missing cost .00685 against a .005 limit. Two learned slots recovered 51 targets and displaced 71 lexical hits.

[F425] removed exact quotes. Reindexing brought older coverage among eight back to 124 of 531 against Fresh’s 125. Always using that winner cost .11590 bits per target over Recent. A lexical index reached 320 and saved .08964.

[F422] found four slots per date could recover at most 71.31% of older hits available from full refresh. Recomputed keys recovered 53.93%. With 128 slots the gain was 95.01% at a full rebuild every eight uncached queries.

[F419] standardized scores by writing date, recovering 833 old hits and losing 913 intermediate hits. Even knowing the target date left original retrieval at 15.00% against 45.02% from full refresh.

[F417] found zero of 8,192 original targets first in mixed banks despite 1,942 of 2,048 exact reads by address. Rebuilding all keys from the two old formats restored 45.02% on original targets against 45.14% from current text.

[Study](SUBWORD_STUDY.md#reading-messages-after-the-writer-changes) · Reading a message, reusing an old edit and preserving the search coordinates are separate tests.

[F288] **Edit a frozen packet.** Add a paired difference from other
sentences and demand exact readback including the other seven words.
F259 transferred all same-position edits. Moving positions nearly
eliminated the effect. F263 lost Kate on every example before editing.

[F289] **Teach the live reader two formats.** Send current text
through both the live writer and a frozen copy. When learning
synopsis search, accuracy on old packets rose from 33.82% with
current-only practice to 98.63%. New packets read at 97.23%.
Check both directions and full passages.

[F317] **Recheck edits across versions.** After fixing F288’s
missing-name problem, Uniform accepted 99.57% of its own
noun changes but 3.20% of old changes. Freeze kept 48.83%
of old changes. Neither read any entire old sentence.

[F318] **Check the conversion on archived bytes.** A map trained
on 16,384 unrelated pairs transferred zero exact edits into Uniform.
Rigid transfer to Freeze reached 76.02% edits but only 0.12% exact
sentences. Direction agreement alone is insufficient.

[F320] **Keep the original writer for practice.** Encode each
new training block with the old writer as well. Give the
same live leaf reader both formats. Old markers rose from
36/7,808 to 7,727 with no experience log. A frozen model,
extra training work and 56 fewer exact passages were costs.

[F322] **Cross old and new writers in both directions.**
On 8,747 eight-ID phrases absent from the original training
stream, Dual decoded 8,733 original recordings. Old decoded
8,477 of those but zero from Dual. Eight read none from Old.
A versatile newer reader need not preserve the old coordinate
system.

### Finding related words across stories

[Study](SUBWORD_STUDY.md#finding-related-words-across-stories) · Familiar words can give high accuracy without event understanding. Check exact excerpt overlap as well as document overlap.

[F267] **Test neighborhoods across words and positions.** All continuous
models unpacked every animal and action in a designed gallery.
Searching Vector for related animals across voice and position
scored 25.26% against 25% chance. Dense contextual means reached
37.47%. Report direct recovery and changed-position search separately.

[F268] **Check what your probe labels actually denote.** A 64-episode
open panel passed strict story and overlap controls, but “cat food”
and “fake rabbit” passed too. Freeze a blinded sensitivity subset
before testing any summary.

[F269] **Separate retrieval and decoding.** In natural stories a vector
could reproduce every animal marker while selecting a related word
only 25.59% of the time. The stricter blinded subset reached
23.75% against 25% chance. Use uniform choice and report decoded
success independently of the chosen address.

[F273] **Score predictive skill and search separately.** Predicting
the next two slots on ordinary adjacent spans won 56.92% of
four-way continuation choices. Animal retrieval tied the raw
message at 25.59%. The shuffled-target control retained 8,113
distinct keys but only 0.0000066 centered variance.

[F277] **Separate temporal discrimination from meaning.** Symmetric
contrast lifted four-way successor choice to 75.98%, including
73.53% on pairs with no shared IDs. Natural animal search stayed
at chance. Count variance too. Rotated training collapsed toward
a constant with 8,113 distinct messages.

[F290] **Find related words across changed contexts.** Move the
target, remove shared stems and require a different animal word. Next
got 60.42% against 25% chance on four word pairs. Check concentration
too. A 3-byte key got 50.89% but gave 11.01% the same packet.

[F299] **Pair adjacent text without labels.** The next 16 IDs helped
a key match dog to puppy across unrelated contexts. Four-way choices
reached 49.70% against 28.27% with rotated partners. Distracting names
reversed that advantage. Practice reading both old and current writes
to keep over 97% token fidelity.

[F309] **Search actual training windows.** Distinct stories and
disjoint content stems still admitted 25/768 exact 16-ID
matches. Two also matched the adaptation passages. Reject
the panel before scoring and resample without model feedback.

[F310] **Check broader word neighborhoods.** Adjacent reached
26.30% versus 17.58% with neutral words. Synopsis led at
34.90% yet returned no full snippets. Both achieved 26.43%
joint selection and exact text using the same stored root.

[F313] **Repeat overlap checks after replacement.** Three rounds
were needed under fixed word and position constraints.
Twenty-eight distinct training windows accounted for 224
candidates. Keep all selection independent of reader scores.

[F315] **Check whether counts already explain related-word search.**
A positive PMI table scored 27.86% against 26.30% for Adjacent.
The gap includes zero. Counts used 80,000 bytes per excerpt.
Knowing the relevant position raised count accuracy to 65.89%.

[F326] learned a 512-symbol vocabulary by matching adjacent passages. Compare 16 sorted 9-bit IDs by intersection. On 768 cross-word choices the 18-byte address found 29.30%, or 25.91% with exact return via a separate packet. After removing shared subwords the address found 32.54%. Rotated pairs found 10.88% on the intact panel. A shared set works without assigning each symbol a definition. The difference against ordinary co-occurrence was uncertain.

[F328] added 32 fresh words from eight groups. Each query competes with 372 opposite-position passages after removing exact-word matches. Word co-occurrence alone gave 28.28% related in the nearest ten against 9.68% at chance and 17.08% after noun replacement. The original eight-choice task gave 27.21% against 18.75% for rotating partners. Keep the neutral and count references for learned keys.

[F330] froze one symbol per group on familiar words and tested four new ones per group. Correct classification reached 26.15% in natural excerpts and 20.57% with equal contexts, versus 12.50% by chance. Only three groups met transfer criteria. Deleting the eight IDs hurt matching by 1.92 points more than matched deletion. Removing 304 lowered instrument retrieval by 8.47 points, but that ID also responded to unrelated words.

[F331] confirmed [F326] on 32 new words. Literal 18-byte intersection found 35.27% among eight vs 27.21% for counts. Among 372 choices, precision in the nearest ten was 35.94%, versus 45.77% for [F312] dictionary geometry and 19.82% for dictionary ID matches alone. Averaging contexts revealed several clean groups but toys and plants were weak. Aggregation uses known word identities.

[F334] found 38.16% classification with four IDs per group against 26.15% for one. The simpler four by prevalence reached 38.07%. Full binary and continuous prototypes gave 50.26% and 53.52%, respectively. With the noun inserted into the same contexts the binary prototype led slightly. Targeted deletion hurt the intended group more than matched removal, concentrated in two groups. These probes use labels and a reused panel.

[F340] separated [F332] retrieval and prediction heads, improving the eight-way forecast to 56.15% with uncertain lookup gains. Blocking the predictive gradient before the tree scored 23.18% and 25.13% search and 52.94% on the forecast, passing the relative rule only as a diagnostic. No entire old roots were readable.

[F344] asked for the past and future of the same passage. With equally near alternatives [F332] Mixed scored 50.70% and got both right 2.93% of the time, despite 84.79% against another record. Sibling did better at 54.99%. Keep the reversed request and both same-story neighbors.

[F345] trained on both real alternatives for each interior span. Ordered beat Coin with randomized labels by 5.79 points [5.12, 6.47]. Eight-way recognition reached 59.47%, direction 56.14% and exact fresh root reads 90.19%. Reversing the request changed the choice in just 15.24% of cases.

[F350] clustered 64 known noun responses without giving the algorithm categories or a cluster count. Averaging [F326] 16-symbol packets over identical contexts gave 39.39% dendrogram purity vs 18.14% shuffled. The closest other-bank noun was related for 27/64 vs 8 expected. Weather and instruments formed recognizable branches. Compare continuous (47.63% purity) and natural contexts (53.74% binary).

[F351] replaced the target noun with “thing” in all 1,536 excerpts. Grouping 24 occurrences by original word yielded 43/64 related neighbors and 52.03% purity using [F326] binary outputs. Plain surrounding word counts reached 48/64 and 61.07%. Input table rows alone found 28/64. Context and individual words both carry structure.

[F353] repeated [F350] on seven recursive Transformers. At identical surrounding text the Paired search projection reached .436 purity and 59.38% other-set accuracy. The stored message reached .226 and 31.25% while retaining every Paired passage exactly. The projection makes useful structure easier to access.

[F354] gave [F345] separate past and future heads. Independent direction accuracy rose from 56.14% to 86.93%. Assigning each real neighbor to a different request reached 92.14%, versus 52.97% when borrowing another passage’s query. Fresh copying reached 91.31% of whole 64-ID pieces.

[F356] extended [F353] to a 64-subword message. The average of four keys from reconstructed children gave .4935 noun purity and 62.50% opposite-set hits. Applying the same projection to the parent gave .3234 and 45.31%. The relevant piece survived intact in 95.20%.

[F358] expanded [F353] to 3,072 fresh contexts for familiar verbs and adjectives. The Paired key reached 46.88% and 70.31% under identical surrounding text. A single natural occurrence gave 23.1% and 20.7%. Subtracting a second read with the word replaced brought that to 37.3% and 47.3%.

[F359] ranked the 24 orders of four fragments without their original positions. [F354] Split recovered 56.73% exactly among 8,192 touching passages. Leaving 16 IDs between fragments reduced that to 6.15%. Sentence openings scored 8.89%. Every method restored over 99.98% of the individual fragments.

[F361] trained a direct predictor of the mean key from four reopened pieces. Parent retrieval rose from 2.37% to 17.48% over 1,024 records, comparing well with 16.81% after expanding. The original child keys averaged at write time gave 58.08%. These differences were hidden by matched-context word averaging.

[F362] separated search and directional projections. Private raised both word scores by four to five points with 87–88% direction, missing the 20% word floor once. Isolated gained six to seven points on words but lost over five points in direction on one run.

[F363] matched 94/128 noun meanings with the paired key, 78 with bags and 89 even after replacing the word. A preceding subword got 107/128 grammatical roles against 67 for the key. Situation matching can dominate interpretation of the word.

[F364] re-encoded the recovered words. Parent search rose from 16.81% to 57.82%, even though 7,399 of 8,192 parents already had every word. Predicting original keys from a parent reached 43.33%. Test the address separately from the words.

[F366] changed training distance under the same directional and copy losses. Near reached 60.79% touching order. Half separated examples raised gap order from 6.27% to 7.57% while touching fell to 40.84%.

[F368] kept both competing meanings and exactly the same words. The Paired key followed first position almost every time. It got 245/256 aligned and 7/256 reversed. Supplied actor slots and local keys got 81.25%.

[F369] priced all 24 orders directly. Full text gave 98.57% touching and 11.28% gapped. Scoring only the last 12 costs per fragment gave 67.96% and 14.86%. Penalizing each implausible join can hurt when the original joins are missing.

[F371] found that the F354 heads only got 5.21% exact on 32-ID parents. Opening 16-ID children gave 34.30% versus 56.23% originally. Reading back and re-encoding restored 56.23%.

[F372] stopped before training. One sentence with a different name corrupted a verb and a preposition in both orders. Actor and noun survival are different controls from whole sentence recovery.

[F373] trained the same two forecasts at child and parent levels. Ordering 32-ID pieces rose from 5.19% to 49.01%, with a 5.81-point loss on shorter pieces.

[F375] learned to align stored child messages from artificial pairs sharing their leading symbol. It got all 5,120 actor matches and 81.25% and 83.01% choices, matching supplied actor slots. A deterministic first-ID read did as well on these panels.

[F377] found that the matcher from F375 followed name order on a transfer task. Reversing the relation dropped fixed-position choices from 768/768 to 0/768 with perfect text recovery. F258 reached 25.33% across inverse cases.

[F378] trained directly on role-preserving pairs. The readout scored 99.71% with new symbols and familiar patterns. On inverse cases with new verbs it scored 33.20% and 19.53% with the preposition fixed.

[F379] trained a small reader on fixed F354 messages using order alone. Pair comparisons raised exact order from 13.31% to 17.64% across gaps. The original local predictor got 6.18% there.

[F382] used hidden verbs and adjectives to retrieve a new instruction. Four contexts gave 8.99% correct from 64 possibilities against 1.56% chance, but TF-IDF gave 9.84%.

[F384] used the best local path score to choose a reader for new ordering questions. The switch averaged 28.74%, below local forecasts at 29.79%.

[F385] tested a fixed combination on previously used nouns. With four contexts the mixture led TF-IDF by 2.34 points [−1.30, 6.25]. Switching on ambiguous literal cues lost eight choices.

[F388] isolated what a new reader can use. Adding hidden prediction to copying raised touching order from 37.34% to 61.22%. Sibling with gaps reached only 5.86%.

[F390] sorted 881 of 3,840 sequences of eight touching fragments with a short-fragment specialist. Adding candidate parent forecasts on the shared tree broke more orders than it repaired.

[F394] found no transfer gain on new gapped examples from mixing distances or specialists. The blended writer lost 7.37 points on touching pieces.

### Testing who did what to whom

[F677] Track original positions through overlapping parents. Separate coverage, proposal and ranking errors. At ten pieces, both correct events were proposed in all 13,824 cases. Sentence-guided overlap kept 12,648 pairs versus 5,356 using every window. Only lengths eight and nine met the per-stream floor. At eleven the required span exceeded one leaf. No schedule passed every length.

[F676] Merge duplicate paths by original occurrence at every level. Overlapping local groups preserved 61,362/61,440 handoffs per order versus 51,135 at matched cost. Merging by source positions kept both events on 30,320/30,720 recursive tests. Unkeyed overlap repeated the winner in all 30,720 cases. A word key lost every genuine repeat. The unrestricted scan matched keyed overlap.

[F675] Separate coverage, selection and repeated copies at each level. Across eight cuts, step two preserved 80,700/81,920 events versus 30,317 with disjoint text. Including sentence ends in 15 windows preserved 81,686 versus 60,578 at regular step four. Step two lost 69 aligned successes. Upper overlap never changed a single maximum. The punctuation control exploits exact eight-piece sentences.

[F674] Check that each role came from the event itself when boundaries move. Both fits passed all 18 checks on 80 reserved pairs. The refitted 12-byte record preserved 81,856/81,920 aligned transfers at 64 subwords versus 75,550 with E5 alone. At shifts 2–5 all 1,105 correct answers borrowed words from unrelated text. One record also discards a second event.

[F673] Calibrate complementary scores on training clauses before adding them. Combining two frozen pointers and keeping one clause solved 98,216/98,304 long transfers, gaining 7,330 and losing none against E5. All 88 errors came from 11 repeated “took” cases. The 12-byte message has room for a single event.

[F672] Count source mistakes even when the right name repeats in the background. A 12-byte E5 pointer solved 90,886/98,304 long transfers. All errors were on “took”. At eight, “took” scored 609/1,536 versus 1,536/1,536 with TinyStories contextual. The latter chose all three words from the transfer in only 40,145/98,304 long cases.

[F671] Keep two scores for a summary. Cross the matching decisions with exact identity recovery. At eight pieces, contextual E5 solved 2,717/3,072 shifted constructions against 524 with contextual TinyStories. E5 solved just 478/1,536 “took” cases. At 64, 6,428 quartets passed cosine alone and 42 passed role recovery alone.

[F670] Train the writer for the property to preserve. Locate the first failure at leaves or parents. The shared event writer solved 11,807/12,288 familiar transfers at unseen positions at 64 subwords versus 2 for F668 direct. At those positions it solved 4,061/6,144 new-verb cases and 210/6,144 shifted constructions. Failures began before merging.

[F669] Expose both name orders and check a different construction before transferring a cosine key. Paraphrase training solved 2,400/3,072 groups at eight subwords versus zero for noisy copies. New verbs passed 768/768. Double-object and passive wording passed 96/768. At 64 only 92/24,576 groups passed and none at withheld locations.

[F668] Separate access to a role from damage during reconstruction. At 32 subwords the direct reader solved 6/12,288 transfers at an unseen position. Decoding the same roots with grammar rules solved 12,043. At 64 only 68,868/98,304 decoded triples had all three literal fields intact, even given their locations.

[Study](SUBWORD_STUDY.md#testing-who-did-what-to-whom) · Scripted cases, supervised readouts and the promise of different answers can inflate apparent understanding.

[F260] **Use a reversed event as the distractor.** Both continuous
channels unpacked all 4,216 transfer clauses exactly. Each picked
the right event on all same-order comparisons and the wrong one
on every reversed-order comparison. A position-matching control
did the same. Split by word order before interpreting neighbors.

[F265] **Predict a consequence to choose what to reopen.** A small map
of fixed detail to a simulated return made all 4,216 opposite-order
queries pick the right event. Predicting the same futures in name
order missed every one. Check changed donor, recipient and object
separately. The simulator supplied indirect role supervision.

[F271] **Challenge a learned search key with a full gallery.** The F265
return key found 4,224/4,224 new-name events in familiar grammar
even though only 2,121 predicted returns decoded exactly. With the
recipient immediately after “gave”, it found 0/2,112 on either
actor panel. Isolate each role and change the sentence pattern.

[F285] **Cross the noun and the relation.** Offer a wrong object,
a reversed transfer and both. Reverse the order of mentions independently.
Synopsis matched the object 80.44% of the time but the roles only
49.87%. Test the detail reader separately from similarity.

[F297] **Check where a probe works.** Withhold both people and
two locations when fitting a role comparison. The F263 readout got
97% on an isolated event and 68.97% on a full passage. At unseen
locations that latter score fell to 50.23%.

[F300] **Reuse a local readout after expansion.** Compare its
child scores before taking a decision. Held-location accuracy rose
from 50.23% to 68.49%, while seen positions regressed. Check both
directions because identical candidate backgrounds cancel only one way.

[F302] **Check relational access after improving names.** One uniform
replacement per 64 more than doubled readable handoffs to
34.93%. Matching roles after expanding the root stayed near
68%. Assigning both queries together helps under an extra
one-to-one matching assumption.

[F316] **Test copied names and relations separately.** Four random
substitutions raised ordinary role selection from 67.90% to 78.07%
with a refitted readout. The old readout got 50.85%. Two queries
with a one-to-one constraint got 99.77%, a different task.

### Training a search key on paired text

[F478] confirmed literal second-place selection on 3,072 fresh questions. Correct choices improved from 819 to 956. Using capped postings first and learned ranking second found 988 without the tree, at roughly 9.6 times the extra record reads.

[F472] used literal overlap to rerank only the second of two finalists. Correct choices rose from 653 to 727 and 500 to 556. It beat the original and a shifted-score control on both reused panels. Giving the second place entirely to literal ranking raised the counts to 792 and 619 but missed one missing-source margin.

[F467] moved an equal search allowance between depths. More early slots lowered mean savings on both open panels. More late slots reversed direction across them. A full scan would find only 92 and 65 net extra finalists. Even already reached 487 and 359 true records discarded by ranking.

[F460] raised true selections from 39 to 75 of 238 by closing a half page. Older stories lost ground. The overall saving changed by only +.000018 bits. At 24,576 records bounded groups matched eager retrieval exactly using 29.8% fewer projections and kept 93.17% of static savings.

[F455] gave recent records twice the slots but selected only three more true sources among 87. Completing content groups raised correct selections from 16 to 35. Fixed pages reached 33 at O(N log N) total work, with only 17 of 82 on the earlier unfinished page.

[F451] kept a single global beam over growing blocks. Log used 7.01 times fewer projections than resetting at every flush. Its newest four chunks received just 5.99 of 192 record scores. Fixed chunks saved .023954 bits against .024572 for Log.

[F447] kept all 1,396 long histories in full batches. No selected source changed. One correct selection crossed the weight threshold. Regroup gained .004822 bits over Wide with the source and .000310 without it.

[F443] repeated both improvements on different open stories. Regroup won 608 more short trials and 115 more at gap 96. A sensitivity check removing partial batches left the long missing-source lower bound just below the limit.

[F439] stored the sum of two normalized half keys as one FP16 vector. Ranking by it added .003139 bits saved per subword. Rebuilding the hierarchy by it added another .003615 at one key per record. On the two F432 banks, correct choices rose from 2,565 to 3,212.

[F432] used the same 1,214 scores for wider search or checking chronological predecessors. The second choice added 204 true winners and .002055 bits saved per new subword but cost 6 MiB extra per bank. A switch by anchor confidence trailed always checking.

[F426] batched balanced splits at each depth on GPU and matched all 576 paired predictions. The build took 4.15% of serial time and the full test 21.74%. Ordering by time alone saved 62 ms overall but lost 21 older wins. This measures two fixed banks.

[F421] used genuine neighboring passages after similarity search. This gave 71 older paired wins against five with unrelated predecessors. Splitting search between similarity and time gave 74, an uncertain three-win gain on the same F407 and F413 panels.

[F416] found that using all 1,214 scores on the grouped tree saved .02048 bits per new subword, ahead of splitting 1,214 scores between similarity and time at .01858. Time saved .00850 with much cheaper rebuilds. The split advantage over scrambling the second tree was uncertain. The rolling bank interleaved unrelated stories.

[Study](SUBWORD_STUDY.md#training-a-search-key-on-paired-text) · Teacher-written synopses and curated pairs supply information unavailable on a raw stream.

[F275] **Count the hard cases before running a reader.** Shared stems
alone solved 98.37% of ordinary four-way synopsis searches. Against
an equally overlapping rival, character trigrams still got 60.27%.
Check that the excerpt can reveal the synopsis in the first place.

[F276] **Compare opened and stored children.** On matched synopses,
Mean recovered 98.85% of passage IDs but opened search got 53.42%.
Original children got 53.91%. Reconstructing the text for lexical
search worked on ordinary episodes where exact words sufficed.

[F278] **Use the 128 matched groups.** F278 reached the full quota by
adding three sources. Trigrams alone got 61.04% against an equally
overlapping rival. Prefer paired gains over lexical baselines and
report the 668 exact-word decisions as a subset.

[F281] **Hold the passage fixed.** F281 provides 262,144 training
passages for comparing continuation and explicit synopsis supervision.
Every batch shares a hero. Word-ID cosine alone got 52.06% versus
78.60% on the reserved pairs. Compare on a common downstream test.

[F283] **Separate search and restoration.** On frozen roots a synopsis
key gained 9.57 points over Raw and 6.64 over the next-span key.
It found 59.67% of close rivals and opened the right text intact
34.08% of the time. Trigrams got 61.04% on address alone.

[F284] **Check both interfaces after learning search.** Supplied
synopses pushed hard matching to 67.29% versus trigrams at 61.04%.
New roots recovered 0.58% of IDs, old ones 14.41% in the updated
reader. Even shifted training destroyed detail.

[F327] trained the tree to copy and predict a missing sibling from an EMA teacher. It identified 39.49% of held-out neighbors versus 12.59% displaced. Exact 64-ID recovery was 94.14% vs 95.70% with copying alone. Related words stayed near chance at 12.63%. All updated readers lost compatibility with earlier roots, even the copy control. Remember to measure address quality separately from forecast accuracy.

[F332] added a direct contrastive loss to [F327] copying. Word grouping rose to 22.53% and 25.39% on the two panels, missing the first threshold. Adding the EMA forecast objective reduced those rates to 18.36% and 21.61% even as local prediction reached 52.23%. Fresh whole-passage recovery remained above 90%. Do not optimize forecast alone as a proxy for indexing.

[F337] used frozen [F326] scores as the branch target. Forecasting a hidden neighbor reached 16.41% and 23.70% on the two panels with 93.55% exact current roots. Directly imitating the visible target did better at 20.70% and 30.34%. Even it missed the first panel and lost 5.03 points of copying. Hidden prediction was unnecessary for this particular transfer.

[F341] kept original [F339] keys unchanged across 256 sealed batches of 384. With eight merges pending, a global search over nine grouped runs found 58.32% of ten nearest neighbors at 430 comparisons. Cheap chronological joins found 13.49%. The fully grouped tree reached 72.34%. The latest small runs missed many matches. Check snapshot timing and run sizes.

[F347] rotated the latest six [F341] runs across six placements. Plain recovered 21.88% for late records vs 66.78% when they were older. Three protected rounds raised late reach to 28.56%, with an overall change of −0.82 points [−1.09, −0.56]. The exploratory sibling-score gap recovered 27.04% late and 56.79% overall versus 56.77%.

[F405] found the first branch to be a major bottleneck in 8,192 stories. Top 16 reached 61.53% coverage, but opening one path returned just 5.55% complete answers in place.

[F410] rescored 16 candidates by child similarity. Reading one path gave 7,026 complete answers at the right address against 3,638 with only the initial score.

[F412] used 382 comparisons per quote to recover 2,905 answers, 41.35% of dense. An arrival index at the same budget recovered 571.

[Follow-up synthesis](TREE_MEMORY_STUDY.md) ·
[Try the index and fallback comparisons](/home/user/data/research/2026-12-30-tree/index.html).

[F414] cut index bytes by 74.30% with four-bit keys and nodes. Keeping exact words took 186 bytes per indexed passage versus 506. The reader saved .01929 bits per new subword versus .01876 with full keys.

### Searching and reopening compact records

[Study](SUBWORD_STUDY.md#searching-and-reopening-compact-records) · A compressed address cannot recover details by itself. Choosing the right class in a small gallery does not ensure scalable lookup.

[F286] **Quantize the address separately.** Store both sides as
actual bytes. With 48 bytes the fitted key passed at 65.23% on matched rivals.
Random signs reached 66.94%. Count the shared 4 MiB dictionary and
separate detail store. Compare actual decisions as well as similarity.

[F303] **Require the chosen packet to open.** On four pairs
of animal words, Both found 167/336 correct neighbors and opened
150 exactly from the same roots. Next located 203 but read none
intact. Compare to uniform search using the same reader.

[F304] **Measure useful retrieval at a fixed record cost.** A
96-byte message located 61.33% of hard pairs. It returned
53.74% of target passage IDs vs 43.48% from uniform choices.
The 1,024-byte fit still returned 4.40 points more.

[F306] **Separate shared symbols from vector similarity.**
Keep exact symbol matches while permuting each field dictionary.
The 48-byte Synopsis address fell from 50.30% to 25.07%. Zeroing
all equal-field cosine contributions retained 50.30%.

[F307] **Search generated descendants.** Pack all four possible
answers into one root. Predict and compare all four children.
Related animal lookup held at 50.31%, but exact returns fell
from 44.64% to 31.72%. Choosing a half first lost 6.15 points
of address accuracy.

[F308] **Check a second branch against equal work.** Reopening
close calls 54.56% of the time gave 30.47% joint retrieval against
30.67% full. It beat a matched lottery on exact returns. The
location advantage remained uncertain. Count extra comparisons.

[F312] **Test the meaning of short IDs by removing exact matches.**
48-byte Synopsis scored 37.63% over eight groups. Dropping equal
fields kept 37.37%. Counting literal matches gave 14.99%. 3 bytes
kept 34.24% but only 567 distinct addresses in 768 excerpts.

[F336] grouped 384 [F331] addresses offline. At 78 interior scores plus 24 leaf scores it recovered 64.19% of the full top ten, versus 27.41% in source order and 26.16% for 102 random leaves. Precision was 46.80% versus 45.77% full. FP16 interior vectors cost over 14 times the packed leaves by themselves. Do not infer a speedup.

[F338] packed [F336] routing messages. At 102 total scores Fit48 recovered 63.40% vs 64.19% using FP16, preserving 98.76% of its recall. Direct signs cost 64 bytes and recovered 61.64%, needing no parent table. Fit12 remained inconclusive. Include dictionary read costs and check scaling before choosing.

[F339] scaled grouped search to 98,304 ordinary TinyStories passages. At 430 vector scores per query it recovered 72.34% of the flat top ten, versus 10.68% in source order. Width 64 recovered 89.74% with 1,470 scores. Stored parents cost 67.1 MB versus 4.72 MB of addresses. Matching a reference neighborhood does not imply useful prediction.

### Using a continuous memory journal

[F667] Verify another known detail when several events fit the same participant. Measure its reliability separately. Adding one predicted color token to the same role check raised rejection from 3,723 to 8,133 of 8,192 and grounded answers from 7,974 to 7,982. The color token was correct on all 4,096 records at a fixed position. The full grammar rule solved 56 more pairs.

[F666] Delete a distractor and the matching record separately. Count grounded answers and rejection on each matched cue. Checking the known role grounded 7,974/8,192 answers but rejected only 3,723/8,192 matched deletions. The role and color rule grounded 8,026 and rejected 8,158. Of 4,469 false accepts with the role check, 4,387 had the right person and role but the wrong color. The rule also changes the role readout.

[F665] Ask about the known side of an event to choose its source before requesting the other side. Compare a swapped prompt and a displaced choice. Checking the known participant in four E5 results raised grounded answers from 4,288 to 7,994 of 8,192 and complete combinations from 1 to 409 of 512. Wrong-role confirmation solved zero. A hand-written role and color key within four solved 429. Every archive had an answer.

[F664] Keep per-person practice fixed when changing partners. Separate finding both people from assigning their roles. Rotating partners raised the four-slot reader from 150 to 296 correct answers out of 672 on excluded pairs and unused colors. It solved 0/84 complete panels. Giving the first answer for both questions also scored 296. Text solved every panel.

[F663] Use six-bit rows as a compact persistence candidate with a raw graph control. Inspect common hits and individual lost query identities across orders. Six-bit graphs kept 557, 533, 536 and 538 of 580 exact old hits in four orders. All cleared the 522 floor at about 22.9% of raw disk size. Only 492 of the same hits survived every order against 493 raw and 460 at four bits. The native graph still expands to 504.5 MB.

[F662] Make a cue identify one item within the archive and give it many equally frequent answers across archives. Count correct evidence and correct answers jointly. A hand-coded index of recovered names, roles and colors chose 8,099/8,192 right events. It preserved 418/442 previously solved combinations with the address hidden. The archive boundary, grammar and question forms were supplied. Familiar names appeared with new partners. This did not test automatic role discovery.

[F661] Retest a compact graph across insertion orders and measure intersection separately from individual floors. Four-bit retrieval kept 545, 514, 520 and 529 of 580 exact hits. Last and Shuffle fell below the 522 floor. The same-ID intersection fell from 493 raw hits to 460 compressed. Even perfect ranking of the Last candidates could reach only 519.

[F660] Hold actor vocabulary constant and withhold combinations, distinguishing input normalization from projection updates. The four-slot projection solved 13/32 practiced pair and unused color panels but 0/232 when familiar people had new partners. Text solved all 232. On those new pairings the four-color answer count fell from 410 to 367 of 1,856 between 1,024 and 2,048 updates. No new pair was solved even on practiced colors.

[F659] Hold the actual reads fixed, then count possible repairs, repairs given the available cue, and realized repairs separately. On larger MuSiQue pools, releasing a protected result changed 31 hard returns but completed one set and broke one. Both rules recovered 143/1,165. The new slot made 18 additional misses repairable in principle. A matching title occurred for only 39 repairable cases under either rule.

[F658] Cross the precision used to build a graph with the precision used at every lookup. Separate unreachable targets from misranked ones. At 131,072 passages four-bit E5 keys kept 545/580 exact old hits at 16.96% of raw graph storage. Building and searching cost 89.13M scores against 122.42M for a scan. Raw graph search retained 558. The compact graph never scored 32 of its 35 misses at the base. Runtime still expanded every key to float32.

[F657] Build each summary hierarchy independently, switch score sources at frozen search decisions and average marginal effects across orders. Across six orders of changing search decisions, the middle cut accounted for 32 of the 35 extra article hits from predicting the true hidden paragraph. On open histories using that training at the last two cuts yielded 379/470 against 372 for the displaced targets and 376 for changing only the top. Both paired intervals included zero.

[F656] Cross familiar people in new pairs, require both wordings on the same pair and change one name while preserving all other words. On previously unpaired people from two learning phases, direct E5 features solved 442/512 combinations across both wordings, against 213 with the earlier readout and 483 on text. The aligned reader missed 41 combinations that text solved. All names were familiar, addresses supplied and the 81-token bank fixed.

[F655] Keep immutable earlier graphs. Separate a missed support from a question that the growing full scan also stops solving. Semantic search kept 96.21% or more of exact old hits at each of eight sizes. It spent 91.44 million similarity scores with construction, against 222.04 million for flat search. Only 539/580 exact hits survived all eight sizes against 540 with immediate chronological links. Deferral inspected 16.4% more edges. No real fallback occurred.

[F654] Continue both optimizers, compare the same held-out combinations and track successful identities across training. At 2,048 updates four training colors yielded 199/256 unused-color answers and 13/32 panels against 104 and zero for red only. Eight panels passed both final checks. Only one of the five panels solved at 1,024 stayed correct at every later observation. The varied reader scored 61/64 on red against 64 for red only.

[F653] For a fixed vocabulary combine the name projection and normalized word table in advance. Check all margins, then independently remove the candidate restriction. All 4,608 name choices and 6,144 reader predictions matched F651 under full ordinary token selection. Keeping 81 choices instead allowed a 664,848-byte readout with identical results. The compact matrix only handles the fixed word bank. Both variants retained all errors, including 41 missed panels out of 128 for new names with old verbs.

[F652] Spend similarity scores on semantic neighbors first. Reserving chronological links for a stall raised the worst placement from 520 to 529 of 580 on Cheap. It kept 493 common hits, up from 482 at the same 1,010 scores. Every lookup spent its full allowance on semantic search without using the fallback. The Path graph improved from 488 to 492 with an interval through zero. Simply reordering each list did not help.

[F651] Let the updated readout access raw E5 alongside frozen hidden features. Account for the joint moment and added parameters. A direct E5 path into two actor positions raised new-name, old-verb panels from 11 to 87 of 128. It kept 118/118 original successes and solved 120 New panels. Shuffling the added inputs yielded nine on the hard combination. Sending continuous actor vectors yielded 24 versus 87 with closest words.

[F650] Use unconditional slot replacement before asking either question. Restoring both original names raised new-name, old-verb panels from 11 to 119 of 128. The repaired reader matched text on all 4,096 choices. Restoring the verb and preposition alone changed no choice. The first name was wrong 162 times and the second 49 in 384 events. Control for how often each position was wrong.

[F649] Preserve the best waiting neighbors separately from the best results. Continuing from waiting graph candidates raised common old hits across four orders from 458 to 482 of 580. All 458 survived. The middle-rank control reached 474 at equal scores. The lead was uncertain. Last reached 520, two below the floor. Inspect incoming links after freezing selections.

[F648] Vary an irrelevant attribute while keeping names, questions, teacher and compute fixed. Training on four box colors raised answers on four unused colors from 99 to 153 of 256 at 1,024 updates. Complete panels rose from zero to five of 32. Red fell from 60 to 48 of 64. Only the final checkpoint passed. At 768 both unused panels came from one pair of names.

[F647] Test an entire input vocabulary, then cross the familiar word sets. All 11,520 full-vocabulary choices matched the 81-token pool. The protected projection kept 118/118 old successes and solved 84 New panels. Old names with new verbs passed with 99/128 panels. New names with old verbs failed with 11. Both names survived in 215/384 of those records. Count preserved meaning separately from literal wording.

[F646] Change one irrelevant input after a small fit, and require success at two checkpoints. Four slots learned 60/64 red-box answers at 1,024 updates. They scored 179/448 on the same people and actions with other box colors. The previous checkpoint missed the 48-answer floor by one. No complete panel survived the color change at the end. Distinguish learning the repeated requests from using the rule elsewhere.

[F645] Compare reading a new link with reading another original result. A second lookup raised complete evidence on the harder MuSiQue cases from 143/1,165 to 172 following a new link or 166 reading the original runner-up. Only 44 returns differed. The paired interval for Follow versus Parallel included zero. Protected slots blocked 299 of 405 four-source questions. Count actual disagreements, passage identities and displaced evidence.

[F644] Separate exact token ID, input bytes, margin and behavior. All 337 Qwen probes reproduced the input bytes and every next-token score. Two gaps between distinct inputs were below the required 1e−12. Only 252 of 256 unfamiliar token IDs were restored. The margin check stopped the ownership comparison. Check a close pair at high precision before deciding whether to abstain.

[F643] Before distilling answers into a short prefix, verify that the model can learn a tiny sample. On training questions the four-slot reader matched 34 of 64 answers after 128 updates. Text got all 5,376. The required 48 matches were unmet at this checkpoint. Two of eight panels passed. The full comparison stopped before transfer. One alternate wording failed all 16 text pilot panels.

[F642] Check whether an alternate route preserves retrieval when a link is removed. Preserving two-step paths kept 460 of 580 old hits across all four orders versus 458 before. The change gained 21 and lost 19. The paired interval ranged from −1.88 to +2.74 points. Last and Shuffle missed the 522 per-order target despite fewer isolated passages. Inspect actual search paths before assuming that zero incoming edges caused losses.

[F641] Check token identity and vector identity separately before using nearest input embeddings. Full vocabulary admission stopped at 252 of 256 out-of-pool self-matches. In Qwen 1,926 ordinary IDs share 56 input embeddings. All 81 training words passed. Four sampled IDs failed. No ownership questions were scored. Preserve the source for exact text. Use full precision to check close candidates.

[F640] Remap graph positions to original IDs exactly once. The cheaper graph kept 545, 514, 519 and 517 of 580 old hits in four orders. Only 458 were common, against 528 for stock and 45 for two trees. Each order cost less than a flat scan in similarity scores, but all three new orders missed 522 hits. Dual surpassed the cheaper graph when old targets arrived last. Use both common successes and matched endpoints. Do not count an oracle union as a deployable method.

[F639] Test a logarithmic budget on both graph insertion and search. A graph with hard limits on inserts and reads kept 545 of 580 exact old hits and used 90.83 million scores including writes. Flat used 222.04 million. Limiting search on the stock graph kept its 561 hits. Cheaper graph construction cost 16 net hits. No complete four-record chains were recovered. Keep the stock graph fixed to separate traversal losses from construction losses. One placement so far.

[F638] Compare protected continuous transcription against nearest training words. Using one list of 81 training tokens with the protected projection kept all 118 previously correct Old panels and raised New from 46 to 84. Rotating the predicted names erased every panel. Removing protection lost every Old panel. All words were familiar and the system reconstructed a fixed template. Keep the word list shared and test changed names. This tests reading at known addresses.

[F637] With fixed features, the old second moment gives the exact mean training output change for a linear update. A 528,392-byte second moment of hidden activations kept 112 of 118 Old panels, versus zero with no protection. Full learned 46 New panels and Diagonal 20. Neither reached 60 on New. Even without protection the fixed features gave just 41. The Old advantage over Diagonal did not exclude zero. Check seen output drift and held-out acquisition separately.

[F636] Freeze the writer and task model to isolate drift in the memory interface. The reader learned 101 of 128 new ownership panels. It kept only 59 of 118 old successes at 16 updates and none at 64. After 4,096 updates it answered 992 of 1,024 new questions and just 14 old ones. The records and both large models stayed fixed. A rollback restored every old output on both storage formats. Check acquisition before calling an unchanged interface stable.

[F635] Compare passage lookup with actual answers on actor reversals. Direct eight-bit coordinates kept 114 of 118 correct ownership panels. Four-bit kept 41 despite 99.45% retention in passage retrieval. All 384 four-bit records were distinct but names degraded. Product codes kept 93.16% of passage hits and zero ownership panels. Keep the exact supplied address, stale codebook and frozen reader fixed.

[F634] Keep the question and candidate addresses fixed. Four-bit coordinates kept 8,109 of 8,154 original top-four lookups for 388 bytes per key. Product codes kept 7,596 for 32 bytes plus a 786,432-byte book. One ID from 4,096 choices kept only 3,090. Residual product coding lost 14.14 points against direct coding despite better reconstruction cosine. Reopening 16 originals rescued four-bit retrieval. Charge all dictionaries and the original table.

[F633] Spend one extra call within each pair of arrivals. With half the second searches, low first similarity recovered 56.8% of 114 available old hits. A small score gap recovered 61.2% against 50% by chance. Low missed its 60% target. The gap fell to 53.8% and 50.1% after scattering the same passages. Use a fair coin and hindsight and verify identical charged work.

[F632] Test the same questions after moving their targets. Two trees retained 381/580 exact hits against 325 and 291 for single wider trees at 2,020 comparisons. Scattering the same passages reversed that lead. WideNear retained 211 and Dual 127. Dual preserved only 45 across all four placements. The complete rankings stayed fixed. Match original and total comparisons and count repeated leaves.

[F631] Count both index construction and query work. HNSW width 32 retained 561/580 old hits at 131,072 windows, averaging 739 comparisons per query. Time retained 267 and Near 199 at 1,010 each. Building the graph cost 428 million comparisons. Counting writes, the graph spent 1.94 times flat work across 6,296 requests. The graph links can change. Eight snapshots restored all past searches.

[F630] Match conditional changes and evaluate the actual answers independently. A four-slot prefix preserved the sign of all 192 transfer reversals in hidden states. Qwen got 392/1,024 ownership answers. The damaged control got 440. Neither solved a panel, versus 118/128 with supervised transcription. Direction uses paired teacher states during evaluation. One isolated observation can be much harder.

[F629] Use a generated entity literally as a new query. Repeating it improved 298/512 to 487 on the text pilot. Explicitly repeating a generated owner gave 3,938/4,096 correct owner and city chains from E5, versus 3,942 from text. Substituting the opposite generated name gave only 155 correct cities. A program supplies the address and rewrites the question. The reader missed 118 cities even after a correct recalled name.

[F628] Check the order of superficially interchangeable evidence. With a correct generated owner, asking about “that person” still got only 298/512 city answers. Qwen chose the first listed city 390 times. Zero of 16 complete panels on text blocked the recalled-vector test. Exchanging the generated name cost only 66 answers. The direct city pilot with a different prompt got 382. Treat comparisons across prompts as descriptive.

[F627] Transcribe a stored event to a fixed Qwen input template. One E5 event transcribed into eight Qwen positions gave 1,014/1,024 ownership answers and 118/128 complete panels. Text gave 1,015 and 119. Holding order fixed gave 512 and no complete panels. The direct city pilot failed even on text with 382/512 and zero complete panels. Main city testing stopped. This tests supervised transcription on familiar words with a supplied address.

[F626] Hold the first result fixed and follow a name in its body that was absent from the question. A title mentioned only in the first result raised complete MuSiQue evidence from 633 to 835 of 2,417. It fixed 209 and broke seven. Question-only promotion reached 647. Shifting entrants while keeping the same displaced paragraphs reached 626. Only 9/405 four-step questions had all evidence. The method saw every title in a supplied pool. No answer quality claim.

[F625] Use a same-article displaced target when predicting a missing vector. Compare independent depth, conditional retrieval and reconstruction. Masked prediction retrieved 7,948/8,439 article targets at the end of search but recovered 383/470 conversations against 388 for averaging. At the unseen merge it got 5,058 against 5,074 with a displaced target from the same article. It missed the primary test. The displaced objective beat retrieval alone at the unseen depth despite a worsening auxiliary loss.

[F624] Bound each open level and carry only one new parent. Charge pending roots and children together. At 131,072 windows both online trees used 1,010 comparisons. Time retained 267/580 exact old hits and Near retained 199. Both missed 90% retention. The first block favored Time. On newer targets Near retained 28/146 and Time seven. Old handles worked even as later queries lost access. Disjoint article swaps exposed only two hits of 192. An adjacent shift preserved 149 articles and hit 69 times.

[F623] Count earlier misses recovered into the candidate set separately from complete returns. Of 46 pair misses, widening restored all sessions for 27, but only eight reached the final four. Opening 16 pairs reached 392/470 on LongMemEval. Opening 40 groups of eight reached 388 at the same 127,168 comparisons. The wider last selection gained 11 and lost seven against 388 for the narrower tree. Its paired interval includes zero.

[F622] To isolate one selection, keep the summaries used to build higher levels separate from the scores used to open their children. Check exact selected windows before the changed decision. Learned scores only in the middle recovered 387/470 LongMemEval questions against 388 for averaging and 383 for the hybrid. Mean pair scores recovered six of seven targeted misses but kept only two of the hybrid’s five gains. Both conversation intervals include zero. On held-out SQuAD, middle-only scoring got 7,821/8,439 against 7,703 for averaging and 7,888 for the hybrid. Keep the two prior agreement groups in the audit. One gain and one loss there canceled.

[F621] Check the best surviving passage in every required record, including apparent final ranking losses. On LongMemEval, averaging kept all evidence on 388/470, the original Transformer on 379, the hybrid on 383, alignment on 377 and mixed-depth training on 380. All three changes improved held-out SQuAD retrieval but missed 390 on conversation memory. Mixed training cut lone-window wins from 64 to 2 of 64. Every method still got 46/58 on the supported subset. Seven of ten hybrid losses against averaging dropped at least one of the baseline’s best supporting passages when choosing pairs. The hybrid used the exact mean top selection and frozen learned scores at both lower levels. Alignment found 7,905 of 8,439 annotated article passages against 7,703 with averaging. One seed, reused open tasks.

[F620] Measure centered variation at matched sample counts before inferring collapse from lower scores. F619’s single-vector Transformer retained higher effective rank than averaging within all 500 LongMemEval histories at merge three. Its top choice agreed with averaging on 42.4% of queries over complete groups. Matching cosine rose from .108 to .913 after centering. A common shift changes competition with raw passages but cannot explain new winners among fully merged groups. The two-vector model also kept distinct slots. Check both a constant fixture and a rigid change of coordinates. High rank alone establishes no retrieval advantage.

[F619] Check absolute scores when raw passages compete with learned summaries. On LongMemEval, averaging found all evidence on 388/470, learned weighting on 384, a Transformer on 379 and two learned vectors on 363 against 361 for two fixed vectors. All five stayed below the comparison limit. At a fixed 16-window capacity on 8,439 held-out SQuAD questions, the Transformer gained 548 over averaging at its second trained merge and lost 230 at the unseen third. On LongMemEval an unmerged window beat every merged top vector in 64/64 singleton cases for both Transformers. Only one of the 64 reached the top 16 among the original passages on LongMemEval. The same 46 questions succeeded with means and the single-vector Transformer on that subset. Treat the bias as a warning. It alone does not explain the loss.

[F618] Track the best window for each needed session. Four levels found all LongMemEval evidence on 388/470 with 119,168 comparisons. Three levels got 391 with 150,117 and the original scan 392 with 133,692. The new top cut kept every required session on 470/470 yet removed a previous best window on six of the eight losses. Opening all top groups reproduced F617 for all 3,637 requests. The fourth level missed the target by two. All eight losses against three levels needed several sessions. Median cached lookup took .444 ms against .246 for the original scan.

[F617] Measure retrieval after fitting a parent. With similarity grouping, LongMemEval complete retrieval was 391/470 for the normalized mean, 390 for direct E5 and 388 for the learned parent. Averaging kept 384/392 two-level wins and used 150,117 comparisons. No reliable gain from the Transformer. In time order both child-only methods scored 378 against 381 direct. One merge and one training seed were tested.

[F616] Track the best window as well as its source. On 14 of 15 lost similarity wins the top groups dropped a previous best window even though every required session remained represented. Direct E5 summaries of four windows kept 368/382 chronological and 377/392 similarity pair successes on LongMemEval with 42.3% fewer comparisons. With all groups open, every MuSiQue ranking matched its two-level baseline. The similarity result was 390/470 with 150,112 comparisons. The original 480-token scan got 392 with 133,692. The top scan is still linear.

[F615] Run the flat scan again after changing window size. Shortening E5 windows from 480 to 120 tokens raised complete LongMemEval retrieval from 365 to 382/470 with time pairs and from 374 to 392 with similarity pairs. Flat rose from 392 to 407. Similarity pairs kept 383/407 short scan successes. They scored 3.47 times as many vectors as the long pairs and fell from 633 to 623 on MuSiQue.

[F614] Use literal pairs to test the first summary layer. One layer of E5 pairs kept 354/392 flat LongMemEval wins in time order and 365 in similarity order, up from 332 and 345 with deep routing. Each used 56.1% of flat comparisons. Scoring all old bottom groups instead almost repeated the scan because 94.9% of those groups had one window. Check the [coverage curve](/home/user/data/research/llm-fundamentals/exp_00614/001_pairs/index.html) before interpreting final retrieval.

[F613] Check retained wins before counting replacements. The E5 similarity tree kept 345/392 flat LongMemEval wins at 38.8% of comparisons. Pruning removed a required source on 43 of the 47 lost wins. Nine new wins hid the shortfall. Time grouping kept 332. Perfect selection on the surviving Group candidates could retain at most 349 wins. The target was 353. At 4,096 records Group searched faster but lost the literal bridge. [Compare the panels](/home/user/data/research/llm-fundamentals/exp_00613/001_tree/index.html).

[F612] Use the same [suite](MEMORY_EVAL.md) and preserve the whole record address when splitting long text. Flat E5 recovered full evidence on 633/2,417 MuSiQue questions against 307 for the notebook. It gained 440 and lost 114. On the isolated 16-record panel it got 16/58 versus one with unrelated questions and 16 at random. Keep a literal lookup option. The fixed copy reader fell from 24 to 20 of 24. The scan changes candidate access too.

[F611] Use the [associative memory suite](MEMORY_EVAL.md) to check the whole chain. On MuSiQue, the global notebook proposed every required paragraph for 1,580/2,417 questions. Only 307 kept every link in the first four, against 47 for recent and 46 for random. A correct list does not verify an answer. Host text explained all ten short NoLiMa hits. With an isolated target and a fixed prefix, the notebook missed every target at both sizes. Check short-range associations before interpreting a longer archive.

For a multi-step recall, fix one cutoff before searching. Change a relevant fact while the request is outstanding. The first lookup should use the old version and a second request should see the new one. [Release checks](llm-fundamentals/dev/continuous_checks/README.md) verified this for all 16 previously accepted names in the [F610] notebook. This checks version selection. A wrong story can still produce a consistent answer.

Use `./memory --demo --console` and inspect `timeline`. Save a snapshot before changing the writer. For the same weights and device, keeping the same groups of 32 reproduced both note views on 16,640 passages after a restart. Different groupings changed 5,595 entries. See [F610] and the [guide](CONTINUOUS_MEMORY.md).

[F610] With a supplied book, the reader recovered the story, person and updated city on 339/384 paired returns. Global search solved 115. Reopening four originals kept 339/345 of the full-list wins at 60.69% of ranking inputs. With the same per-question ceiling, reading in lexical order solved 327. The hint and candidate search both changed. The live command got 336/384 on stored history. Counting names matched the model. Writing and ranking with notes cost 10.11 times as many tokens as ranking originals over 384 queries.

[F609] Ranking and answering from short notes solved 63/192 returns versus six using the original search and 42 with improved word search. Ranking full passages solved 94. When 95 true sources reached the shortlist, predicting from original text selected 94. The top four notes included 91. Supplied notes retained 166/192 wins, below the 90% target. Exact name counts matched the reader. The pair directory added only one net shortlist hit over spaced words.

[F608] The reader recovered 192/192 stories with the right passage. Searching 16,384 passages gave six. A supplied group of three narrowed search enough to recover 172. Separate failure to reach a source from ranking and reading. In 126 cases a selected word matched, but newer postings crowded out the source. Supplying all three passages at once gave 72. Counting names gave 192 because each distractor contained a different option.

[F607] On new phrasings, fictional examples gave 421/768 correct requests versus 289 for abstract choices. A keyword rule got 368. Require agreement after changing both identities and record order, then count accepted mistakes. Four readings still agreed on 101 wrong requests. The gain over the rule was uncertain.

[F606] Four examples improved reliable interpretation from 206 to 339 of 768 questions. A keyword rule got 544. Give the executor the intended request as a control. It answered 24,528 of 24,576 valid cases with the right evidence. Every question about a location included the word “city”. Only 14 of 48 wordings worked across all items with examples.

[F605] With supplied evidence, labels improved 1,214 to 1,678 of 2,048 valid answers. Reversing the lines gave 1,862. Reverse the lines without changing the facts. Only 108/512 intermediate owners were right in both orders. Even a broken chain gave the original intermediate name 417 times. The city address was supplied.

[F604] Qwen chose sufficient evidence and answered correctly on 193/2,048 valid questions. Supplied records gave 1,214 correct answers and the F603 script gave 2,044. Measure stopping and interpretation separately. Qwen finished on the box color alone on 1,390 valid questions. The supplied evidence produced only 22/512 correct intermediate owners. Unknown was always right with no memory on adverse questions.

[F603] Ordered records gave 2,044/2,048 correct answers with the right evidence. Direct English gave 704. A grammar rule gave 2,048. Swap the original owners while keeping the ending fixed. Follow the predicted name to the updated visit and verify every stamp. The activity, event schema and question program were supplied.

Write each observed version once. Let one recall name the next key. Preserve evidence timestamps, earlier states and reasons for requesting clarification. A later version can update a location while two incompatible reports about the same handover conflict. Count every lookup and verify every stamp with a plain history scan. [Try the journal](CONTINUOUS_MEMORY.md).

### Combining two memories in a frozen reader

[F602] Saving the previous and current owners solved 120/128 panels per vocabulary. Asking Qwen later with all facts solved 104 and 87. Sentence means solved zero. Use paired role reversals with identical word bags. A frozen writer can record ordered roles for later questions. A template rule solved all 128. Roles, wording and the event address were supplied. Each vocabulary used 24 recurring name pairs.

[F601] Greedy vectors solved 254/256 familiar and 247/256 replacement panels with missing and conflicting evidence. Ordinary sentence means solved 254 and 256. Count competing links locally. Always include a plain mean when the correct relation can be found by word overlap. Thresholds used labeled pilot cases. Each clause had only one possible person and the records were supplied.

[F600] The original fit got every binary answer right and every first box wrong on familiar words. With four boxes it got 1,185/2,048. A positive start gave 2,040. Trace both choices. Greedy vector matching without fitting the six coefficients gave 17,408/17,408 in a follow-up. F596 had already learned the slots. Two supplied records, a unique answer and a fixed 32-name readout. No benefit over the strongest unfitted route.

[F599] A predicted owner recovered 77/128 complete scenes with updated schedules. The distilled helper and an exact join each solved 128. With replacement words they each solved 108. Changing the address after reading the first record beat the most recent relevant record, even with all misses charged. Check each internal choice. Two inverted decisions can cancel. The grammar, timing and query sequence are fixed.

[F598] The learned key found 1,024/1,024 familiar records and 924 with new words. Four stored word IDs supported 77 and 61 complete scenes out of 128. Charge missed retrievals even if the answer is right. Literal clause keys found all records in both streams. Four IDs stored only the payload. Current cues were continuous and fixed templates supplied structure.

[F597] At 131,072 writes a lookup visited at most 20 nodes. Discrete roles found 65,536/65,536 familiar versions and 64,032 with unseen words. A rule using the two changing words in each clause found every requested version. The consistent 96-bit projections found 86.84% and 51.51%. Fixed-width grammar, at most 5,880 written meanings per vocabulary. Logarithmic lookup only. No dense attention speed claim.

[F596] Paired events recovered every familiar role in three starts. Shuffled events also passed every local lookup. One start reversed both roles. A counting rule also solved 87/128 original scenes. The mean pairing gain missed 10 points in both primary tests. Two changing words per sentence and pretrained embeddings are strong priors. The product key cannot distinguish a common role reversal.

[F595] A saved conclusion solved 249/512 location groups versus 83 with one read of the original facts. Direct color matching solved 364. Match reasoning calls. Two owner queries on original English solved 273 groups. The gain over compressed inputs was uncertain. Two intermediate calls, explicit roles and supplied records. No clear advantage over discrete storage.

[F594] Teaching the word roles solved 88/128 scenes with changed verbs. Answer labels and teacher probabilities each solved zero. Keep substitution, order and reverse questions separate. Supervised lexical slots passed every paired lookup but only 24/128 reverse scenes. The positive control supplies the desired words and uses a fixed reader scaffold. Only one fit per objective.

[F593] The same vectors solved 26/128 scenes in reverse versus 94 with English. Changing both verbs left 0/128 forward scenes versus 84 with English. Check both directions, then separately rephrase each source. Comparing both alignments solved all 246 pure reordering pairs after lexical mapping. Neither alignment nor the product key transferred across all wording changes.

[F592] A frozen reader solved 76/128 complete scenes from continuous vectors with punctuation. Removing punctuation left 8/128. Compact text solved 87/128. Separate usable content from similarity. Both original and mapped vectors failed every reordered cosine comparison. The translation targets specify roles and words. The 37 positions equal compact text in length.

[F591] Both adapters solved 0/128 complete scenes after 1,024 updates. Audit each record through a one-hop question. The original decoder recovered all 492 records, yet the joint adapter scored only 504/1,024 against 961 for English. One frozen reader, two objectives and one seed leave better interfaces open.

[F590] Inverse English solved 88/128 complete scenes. Direct English solved 65/128 and missed the row floor. Compact text solved 87/128. Reverse either assignment, ask about both objects and split by clause order. Direct English got only 1/62 complete scenes in opposite order. Both records are supplied and names are scored as a pair.

### Reading compressed history for prediction

[F589] held 768 sources and continuations fixed. Ending recent text in another story raised Detect’s source benefit from .006568 to .043154 bits per token while prediction still cost .4178 more. Peak and Four passed. Detect missed the spending lower bound.

[F588] kept 74.26% of passage value at 24.04% of intact calls while the story introduction remained visible. The learned alarm missed the 80% target. Summing 32 costs kept 70.96%.

[F586] kept 85.82% of the passage benefit at 20.26% of intact calls on clean sentence returns. Summing 32 local costs kept 82.31% and their maximum 70.41%. The detector narrowly missed the lower bound on 80% retention.

[F584] confirmed transfer to 2,304 other returns. Detect kept 89.06% at 20.19% of the original intact requests. The maximum and sum of recent surprises retained 87.31% and 88.14%.

[F582] retained 82.98% of specific savings on unannounced returns with 19.98% of original intact calls. A threshold on the largest recent surprise kept 82.15% with 20.37%. Neither cleared the 80% lower bound.

[F581] found a suffix exception saved .00202 over cumulative evidence alone. A two-bit threshold kept 66.3% of Original at 1,458 intact calls.

[F580] found that positive one-passage weights under likelihood updates cannot change which complete continuations lose to Recent. Recalibration kept Visible at 93.23% of Both and raised its total losses on harmed missing trials from 570.6 to 680.2 bits.

[F579] found Four kept just 43.6% of passage-specific savings from the first returning word. Savings over GuardCopy on the first 32 positions fell from .04451 to .00212.

[F576] learned on separate F478 data to prioritize second reads. Visible kept 93.32% of Mix gains versus 89.89% expected at random. Address kept 93.38%. All missed 95%, saving 20.02% of hidden and 18.18% of output rows.

[F575] cut 15,525 calls to 123 on ordinary stories at 85.1% of source-specific interrupted savings. Testing for any positive evidence kept 93.7% at 1,617 calls.

[F574] retained .04514 of .04550 source-specific bits with a 5% prior on the full reader. Unedited stories cost .000036 over recent voting.

[F573] kept 88.43% of Mix savings with a score threshold and 90.14% when the closest contests received half a batch of second reads. Random assignment of half kept 89.89% in expectation. Always first kept 79.77%.

[F572] found passage reading added .04646 bits per subword over copying on interrupted endings. Literal votes still saved .01305 on top of reading.

[F570] found speaker lines accounted for 83.6% of phrase savings after frequency controls. Whole words outside those lines lost .08973 bits on the plays.

[F569] found rolling continuation votes saved .00358 with 512 vs .00193 with 16,384 on TinyStories. On the plays, 16,384 saved 1.91156 relative to a weak TinyStories reader.

[F567] found History slightly worse on 1,048,576 uninterrupted TinyStories tokens. The Shakespeare advantage nearly vanished against displaced memory.

[F565] measured the full F555 mixed reader over 128 questions. Mix saved .024690 bits in 115.8 ms, Even .021893 in 102.9 ms, RareKeys .022812 in 147.4 ms and Wide .027372 in 168.8 ms. Recent took 14.4 ms.

[F564] retained .04802 per interrupted ID at arbitrary clock phase against adaptive local, .04701 specific to having the earlier source. Serving 32.73% of intact endings with a read cost .00430 versus 512.

[F563] used the earlier 96 and 512 context forecast prices to skip 71.47% of intact and 25.51% of total calls, preserving 97.53% of interrupted gains.

[F562] checked 12,288 queries during growth. Refreshing the weights for only the observed terms preserved every lexical score. Near 49,152 records, insert and lookup together took 6.22% and 5.85% of F550 time on F478 and F542.

[F560] found 4,975 reads touching prior text using four lists versus 5,691 taking first place directly. Trail saved .00522 versus the current vote but cost .00322 versus First.

[F558] found that a conservative regular-grid read beat adaptive local by .07115 on fresh interrupted stories, .00186 on Removed. Against Local512 it paid .00440 intact.

[F557] matched all 12,288 Found selections while saving 24 MiB per bank by computing half keys for the 16 finalists at query time. Shared took 4.25% and 4.36% longer than storing halves and 11.21% and 11.50% longer than Exact.

[F556] saved .03893 bits per interrupted ID over replacing the retrieval view by 32 local IDs. Carrying confidence across address changes lost .04933.

[F554] found a local 96-ID prompt beat the long fallback and retrieval combination after interruption. The carried mix saved .09405 versus Local512 but lost .00781 intact.

[F551] found 231 added and 36 lost sources on the mean tree. The natural comparator improved Shared by .003801 balanced bits per token over exact cosine. Pointer also gained.

[F550] preserved all 12,288 ranked lookups and cut Shared time by 89.55% on F478 and 89.43% on F542. Native postings used 24.8 MiB per bank against 62.8 in Python. Shared still took over nine times as long as Recent.

[F549] repeated Shared on the F542 stories. It beat Three by .000532 bits with RareKeys and .000623 with Even. Pointer beat Count and unrelated passages but kept 58.61% and 39.85% of Three savings, short of 60%.

[F546] used each forecast pass to score visible words as well. Balanced savings on F478 rose from .021398 to .021883 and reader time fell 50.91%. Search dominated, limiting end-to-end time savings to 5.53%. The copy head used 20.8 ms downstream versus 66.7 for Shared.

[F544] kept 68.83% of three-view savings with one language model pass and 65,923 extra parameters. The attention head added .01273 [.01072, .01483] balanced bits over uniform copy.

[F542] held 3,072 new stories fixed. Changing from a tree to RareKeys raised fixed calls from 54.05% to 96.92%. A median of earlier scores restored the budget and halved harms but kept 67.64% of average savings. Cosine kept 79.00% on fewer calls.

[F537] used cheap candidate evidence to decide when to run the reader. It kept 90.01% of F531 savings and saved 26.58% of time while reducing missing harms from 1,451 to 561. Prompt-only selection resembled random calls. RareKeys admitted 96.8% at the same threshold.

[F531] replayed growing banks with a frozen reader. Learned passage weights beat Soft by .002242 balanced bits at 1.41% extra time. Sharing matching prefix computations cut total time by 14.12%. A more aggressive pass changed 29 of 3,840 decisions.

[F527] held the preferred passage fixed. Trust learned for each question saved .002572 balanced bits per subword over fitted constants with two old passages and .002299 with one. A 43-parameter linear score retained 96.86% of the larger scorer’s savings with both passages.

[F524] learned initial weights for Recent and two retrieved passages. Present savings reached .024317 bits per new subword versus .018757 for Soft and .021660 for the matched source classifier. Reading one chosen passage plus Recent saved .023797 at Soft’s reader budget.

[F507] added two learned columns for child size. Reversing sizes changed about 16% of primary packets. Correct counts gave no consistent benefit over reversal or erasure and no grouping passed. All 16 overall comparisons with F501 included zero.

[F501] practiced one of the two three-passage groupings on an eighth of cases. Both training schedules retained the two- and four-leaf results. Neither grouping met both three-leaf goals, even after practicing it. The ordering of the merges still separated overall quality from use of the earliest passage.

[F497] filled three passages into four slots by referencing one message twice. Repeating the oldest saved .192 to .229 bits on its exclusive repeats and cost .096 to .124 on the latest against dedicated Short. The overall gain missed .005 on all four panels.

[F491] practiced the same merge on both two and four leaves. One in four short forecasts preserved four-leaf gains and reduced the worst short upper penalty to .00776. Neither three-leaf bracket met both the overall and earlier-repeat requirements.

[F487] trained a single Q4 merge at two levels. Four leaves saved .01071 to .01214 bits over matched short practice. Swapping just the first leaf cost .14361 to .14824 on earliest repeats. Against a single direct merge, the worst upper penalty was .00602. Frozen transfer missed and shallow retention stayed inconclusive against continued practice.

[F484] shrank the pair of child messages to 28 bytes at four bits per coordinate. The worst upper penalty against unrounded prediction was .00274 bits across three panels. At equal storage Q4 beat Bit112 by .00846 / .00679 / .00881 bits. Three bits remained inconclusive.

[F477] found two FP16 children of 28 values each within .00524 bits of Direct at the worse upper bound, using 112 intermediate bytes and the same 28-byte delivered packet. At the same width, discarding magnitudes after training cost .02014 / .01955 bits. Widening FP16 showed little further benefit.

[F469] found strong disruption from swapping the older 28-bit child, yet only .00307 / .00339 bits saved over training on mismatched pairs. Doubling depth raised costs. Direct compression of both spans saved .03546 / .03869 over recency with more parameters and no intermediate code. Neither panel resolved Direct against Huffman.

[F466] replicated the 28-bit result on 8,192 new passages with .08555 bits saved over the latest 16 IDs. On 2,048 additional story pairs sharing identical keyword messages, swapping signs cost .24930 bits overall and .19835 on new targets. Huffman at the same bytes saved .16241 and .16018 more at about 25 positions.

[F463] learned 28 signs for 48 older subwords and appended 14 recent literals. At 28 bytes and 16 positions a second model saved .06114 and .08023 bits over 16 literals, and .03780 and .03547 over learning on native means. Huffman at 28 bytes saved .16072 and .16785 more with about 25 positions. Count extra weights too.

[F453] found Joint Blend saved .2841 and .3690 bits when reading four over matched additional training on one. Reading a single cost .0770 and .0711 extra. All twelve longer schedules passed with three older messages then 16 recent literals. MeanB Four saved .0886 and .0790 over 22 literal IDs.

[F449] found a failure when concatenating four F440 messages. Joint cost .2126 and .3254 extra bits over one despite saving .8500 and 1.0610 on rare early repeats over two. Keeping the last 16 IDs literal and appending them to three older MeanB messages saved .03949 and .02646 bits over 22 recent raw IDs.

[F440] used two trainable causal blocks and a positional projection to summarize 15 IDs plus a separate final literal. A second frozen language model with fresh adapters saved .1988 and .2028 bits over a recency-weighted mean. Joint restored 87.39% and 89.51% in order. Predict saved .0123 and .0111 more bits but lost about 30 points of ordered readback. The 514-byte message saved reader positions at a cost in bytes.

[F434] aligned two frozen writers with 2,048 known subword pairs. Ridge identified 3.14% and 4.39% of held-out words. Orthogonal identified 17.66% and 18.20% and recovered 70.79% and 73.82% of the prediction penalty, missing 80%. Inferring pairs from neighbors lost to a constant.

[F428] crossed two independently initialized language models. Changing the summary writer cost 1.5498 and 1.4627 bits per subword with unchanged adapters. New adapters reduced those costs to .0063 and .0170. The second upper bound missed .02 by .0023. Both models trained on identical text.

[F424] isolated the earlier words from the last literal. Changing the mean of 15 reader embeddings to the tree writer’s cost .2068 bits per target. Changing just the literal embedding cost .0352. Permuting the reader’s coordinates cost little after adapting. A tree with the last ID still lost .2978 bits to pooling.

[F418] found a forecast-trained tree saved .1673 bits per subword over copying when read by a separate frozen Transformer. With no target ID in the source it saved .1512. A mean of 15 reader embeddings plus the last one separately beat even the strongest tree by .4055.

[Study](SUBWORD_STUDY.md#reading-compressed-history-for-prediction) · Supplying the address or knowing the culprit block can remove the main difficulty. Compare exact recent tokens and the full available source.

[F287] **Keep the recent suffix as a baseline.** Replacing the last
eight decoded IDs with real text improved future loss by 0.262 bits.
The 110-byte result still trailed the 109-byte exact suffix by 0.158
bits per subword.

[F293] **Check a compressed prefix with paired edits.** A change in
every single message gave zero of 512 correct two-way name changes
through a trained adapter. Reopening the same messages as text gave
333. Compare recent real text at equal positions and at equal bytes.

[F294] **Rank optional detail by expected mistakes.** After an existing
root read, fetching the least certain quarter won 1.59 points over
uniform. From scratch two half packets gave 92.46% against 79.60%
for root plus quarter. Charge the initial read.

[F301] **Test retrieval against a recent suffix.** Search once
before predicting. Compare with a reader given the cue location.
Two learned reads tied 160 recent positions at 127/512 name
pairs and lost on text. Providing the address gave 352 pairs.

[F323] **Separate address quality from information survival.**
Opening all eight roots after improved copy training gave
372/512 paired name wins versus 374 with full text. The same
copier with two selected blocks got 146. Providing the clue
location gave 414. Even exact text at the selected locations
got just 149. Two recent exact blocks cost 0.141 fewer bits
per target than the selected two read via Eight.

[F325] tested one exact 64-ID passage beside 96 protected recent IDs. Switching only at a 20-bit match advantage found 108/384 paired name wins, below 116 for recent text. It added 0.006 bits per ordinary target and 0.014 with unrelated history. Supplying the cue won 329. Keep the balanced location and unrelated-story checks. A boundary detector could exploit the unrelated prefix in most name cases.

[F329] used the frozen next-token probabilities over words unique to each record. In 768 continuous histories with a guaranteed earlier mention this found 87.89% and saved 0.221 bits over the strongest cheap rule. On [F325] just reading the story start won 318/384 name pairs, better than the 204 from probabilities. On unrelated stories the probability selector cost 0.023 extra bits. Keep the boundary and no-clue checks.

[F333] used six probes for 32 older records. On 65,536 ordinary targets a conservative policy saved 41.40 bits on 210 opportunities but lost 37.29 elsewhere. Net gain 0.000063 bits per ID, interval spanning zero. Taking every hit hurt. Separate rare read quality from frequency and cost.

[F342] resumed one of four stories from a visible 96-ID suffix. Character triples reopened 92.02% and saved 0.142 bits per ID over the latest record and 0.082 over the suffix. Learned 48-byte keys reached 92.93%. Reading every record to predict the observed suffix gave 100%. Its first ID alone located 7,923/8,192 in a separate audit. Preserve the gap and no-clue controls.

[F348] moved the stored record 32 subwords further back while protecting the same 96-ID query and 32 targets. First observed ID recognition fell from 96.02% to 29.31%. Character triples still located 90.11% and saved 0.06678 bits over the suffix. Pricing all 96 observed IDs found 97.45% but required multiple passes over all candidates.

[F349] tested next-ID votes from ten neighbors with the same last 16 subwords as the reader. All pilot mixtures selected zero. Even a 1% weight cost 0.01249 bits for the 48-byte key, 0.01228 for the continuous key and 0.00294 for literal matches. Only the literal match beat its label shuffle reliably.

[F352] compared the same 4,096 interrupted stories with their source present or missing. At 6,144 records, grouping by signs put the right one in the first four 27.71% of the time versus 6.81% by order. Requiring a log₂(bank size) gain on the last 64 observed IDs before insertion saved 0.01038 bits per ID when present and cost 0.00019 when absent.

[F355] replaced the [F349] key with the language model’s predictive hidden state. Ten neighbors contained a correct next-ID vote on 63.26% of targets versus 12.41%. The pilot chose 256 neighbors and 0.5% weight, saving 0.000893 bits per ID [0.000266, 0.001605].

[F360] tested three gap sizes in larger paired memories. At 24,576 records and 96 hidden IDs the learned tree alone found 10.87% in its top four. Mixing it with a capped index of rare single IDs and pairs reached 24.09% and saved 0.00618 bits per ID with guarded insertion. Rare alone reached 25.20% and saved 0.00591.

[F365] looked for the same story across a gap of 96 IDs among 24,576 records. The averaged keys that succeeded for exact excerpts found 33/1,536 in four even with full search. Rare found 387. Pooling lists displaced 89 and added seven.

[F370] trained 128-coordinate keys to match separated passages. The random-distractor control found 442 of 1,536 in four among 24,576 records, versus 387 for Rare and 389 for hard negatives. Its prediction gain over Rare was uncertain.

[F374] tested a frozen reader on the recovered words. Shorter messages improved on deeper ones at each matched budget. At 824 bytes the better tree kept 250/512 paired wins against 372 for an exact suffix costing one byte less.

[F376] searched 1,214 vectors at width 64 against 24,576 in a scan. On 3,840 fresh queries, width 64 found 1,494 sources in four and Rare 1,109. Extra savings of .00088 bits per ID were uncertain. The scan saved .00189 over Rare.

[F380] used previous passages to fit an acceptance rule. Joint4 opened 762 correct records instead of 461 and saved .01281 bits per ID. Price2 used the best reader cost and its margin over the runner-up and saved .01272.

[F381] located a known quote inside a compressed 128-ID record 97.45% of the time opening one path. Only 12.24% of the eight-ID replies were exact.

[F383] checked two passages rather than four before reading one or neither. This saved .01192 bits per ID with a source, against .01272 for four, with 41.92% fewer reader positions.

[F386] confirmed that checking two passages instead of four kept 95.21% of the benefit at 41.92% fewer reader positions. Including search, measured time fell 32.95% on the test machine.

[F387] repaired 2,771 whole eight-ID replies but broke 1,745 with an intact quote. The gain over denoising was .865 points [.702, 1.025].

[F389] held two prediction checks fixed as memory changed, saving .01954 to .01353 bits across three hidden gaps. Missing-source costs stayed below .0016 per subword on average.

[F391] averaged accepted predictions with the suffix, retaining 97–99% of savings. Missing costs turned into small average gains for under 1.7% extra logical positions.

[F392] changed only the words sent to the reader at fixed acceptance. Soft saved .01876 bits with Tree, .01491 with Rare and lost .00561 after swapping winners between queries.

[F393] found that adding a hidden similarity term to text repair lost 505 whole replies. The best latent alignment was at a stopped checkpoint with just 102 complete replies.

[F395] found that keeping both predictions helped across all three gaps. A 96-subword gap raised the extra gain over hard decisions to .00688 bits per subword.

[F397] found that restoring unit length failed to rescue the hidden-only predictor. The decoder responded strongly to the explicit scale control.

[F398] found that splitting a 192-byte message raised exact quote answers from 12.24% to 21.31%. The correct location was reached 98.46% of the time.

[F399] found that a single recency decision accounted for 93.84% of the gain from ordering eight pieces. Sorting the rest saved another .02618 bits per subword.

[F400] found 105 name clues by reading two earlier records, versus just 15 in the selected record. Strict wins rose from 10 to 53. Recent alone got 116.

[F401] found that mixing both predictions accounts for 73% of the improvement at gap 96. Updating helped at gaps 32 and 96. The worst excess fell from 6.42 to two bits per trial.

[F402] found a use for ordering even with known recency. Optimizing earlier order recovered 71.15% of the available benefit. A single extra link saved half as much.

[F404] retained all 116 nearby wins and gained 28 distant ones. Only 8 were among the 46 earlier distant wins. The route reached only 10 of those 46.

[F406] showed that preserving old text does not guarantee searchable keys. Rebuilding keys from the old messages restored 39.38%, close to 39.51% from original text.

[F407] kept search fixed and extended only the fallback from 96 to 160 subwords. The reader kept 114 nearby and 45 older wins. It beat Recent by 12.24 points.

[F408] found a literal tail retained 85.66% of the original predictive gain against 45.65% for a learned root. Exact variable-length storage averaged 76 bytes per passage including direct offsets.

[F409] used a 128 by 128 matrix and offset on new queries. It raised first-place retrieval from 11.58% to 19.48% on the unchanged old bank.

[F413] confirmed the longer fallback on 192 new stories. It won 82 pairs against 59 for recent text, preserving all 22 earlier distant wins. Literal lookup reached 75.

### Offline attention replay

[F502] found Recent preserved all 78 strict Full wins and added five. Tree won 84 pairs overall but lost three. The imitation order scored seven of ten comparisons [7, 7] by retained decisions. No reader solved a pair across the 3,072-ID interruption.

[F498] ranked all ten pairs by KL from the frozen dense reader and seven by actual loss, a difference of three [3, 3]. Time8 best imitated Full, whereas Recent had lowest predictive cost among alternatives. Validation loss ranked all ten predictive pairs correctly.

[F496] kept a 4K subword model frozen. Time8 ranked first by attention fidelity and fourth by predictive loss. The screen matched six of ten pair orders overall and two at the end. It exactly ranked changes in top choices on this panel.

[F178] **Try new selectors without reloading the model.**
[Guide](ATTENTION_REPLAY.md) · [Inspect the matrix](/home/user/data/research/llm-fundamentals/exp_00178/001_replay/comparison.html).
Use a saved query and the existing KV prefix. Score both total variation
of the attention row and error in the value output. Count index probes
separately from selected entries. A previous query still hit the peak
remote block 74–75% of the time versus 78% for the current query, but
more than doubled output error. Later states in the archive came from
the original model. Confirm language quality in all layers [F175].

[F179] **Keep the current query when sharing a path.** In offline replay
one search per 32 bytes retained over half the value improvement over
recency with only 1.44 index probes per byte against 46. Peak block
hits fell from 73–77% to 58–60%. A 128-byte tile failed. These are
fixed full histories, with no measured model speedup yet.

[F182] **Resume a single search at increasing budgets.** Replacing a
summary by its children preserves a complete partition. In two
recorded 8K histories, 64 of 248 remote leaves brought output
error below 10% and full expansion matched dense. Individual reads
could get worse. At 16 leaves selection beat a permutation by
only 5.5–6.9%. [Run the example](ATTENTION_REPLAY.md#increase-a-querys-budget).

[F183] **Check how much perfect allocation could buy.** With 64 remote
leaves for four heads, choosing 8, 16 or 32 per head from partial
reads saved 0.70% and 2.34% of output error versus equal shares.
A fixed validation split won on the second start. Perfect choices
could save only 3.96% and 6.54%. See [design notes](ATTENTION_BUDGETS.md).

[F203] **Schedule maintenance separately from ordinary attention.**
Idle service moved 33.75% of foreground arithmetic and required 1.72×
peak storage. With overload 14 packets still needed service. Both
starts had lower late error without exceptional-key refinement.
One archived dense read matched the original answer.
The [append-only memory proposal](LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader)
extends this to a changing reader. F203 used fixed attention traces.

[F229] **Check whether selection beats a simple read order.** A large merge
increased error 20.85% and 29.72% on the same queries. Opening three
branches by mass helped against closed roots, but recent-first still
won overall on both starts. The third layer favored mass. These are
recorded head outputs, before the rest of the network responds.

[F205] **Separate candidate survival from slot allocation.**
QueryPool solved 64/64 clustered distractor pairs versus zero with
one slot per region. The two-candidate bank retained only 41 and 67
of 132 remote peaks on text. QueryFixed already used them all. Sharing
gained under 0.5% and time means won on late output error.

[F206] **Fund larger reads from past savings.** Disagreement chose a fine
read for one quarter of questions and matched Time8 work exactly.
Relative RMS rose 3.24% and 3.29%. Even the restricted oracle missed
the fixed result overall. The exact option raised peak work 13.55×.

[F207] **Compare temporal and similarity groups at equal size.**
Four levels of median splits beat random and lowered P95 errors.
Time16 still had lower aggregate error on both starts. A few
extreme improvements can coexist with a weaker general reader.

[F208] **Move time groups between intervals of one query.**
Tuned lowered replay error 3.52% and 3.38% versus Time8 at equal
charged cost. Width alone after the common beam saved 2.90% and
2.80%. The richer rule missed the 1% advantage over each simpler
control. Transfer to a full reader remains open.

[F209] **Compare richer groups with more chronological means.**
Two projected directions lowered late error by 3.05% and 3.10%
against Time16. Even Time32 gave lower pooled error at slightly
less peak storage. Time128 won at comparable total arithmetic.
A lower P95 hid worse extreme errors on the second start.

[F211] **Check transfer after a replay improvement.** Favoring short intervals
in the first two layers did not beat Time8 on the F189 text. F208
head-specific widths improved 28/32 and 32/32 passages but cleared
the 0.005 bits/byte margin only on start two. Tuned did not beat
width alone reliably. Full was faster.

### Local token mixing

Blend nearby positions in the residual stream by correlation, learn a position kernel at the embedding, or pull
co-occurring token embeddings together directly.

The residual blend helped on the larger data but did not rescue banded sparsity [F11]. The embedding blend’s
advantage depended on the learning rate schedule. With warmup and decay, the 355M model’s validation loss was
1.084 dense, 1.094 with blending and 1.254 with Hebbian pull [F19]. *Related* [F17] · [F18]

### Answer masking and delayed generalization

To tell memorization from rule learning, split equations into seen and unseen examples. Compare loss on answer
tokens with loss on the full sequence and plot both splits over time.

The proposed delayed drop in held-out loss [F10] did not appear cleanly in the mod-97 sweep [F12]. Some settings
generalized immediately. Others memorized. The log wrapper in [F13] records curves without modifying the trainer.

### Local losses between modules

To test whether a lower module needs gradients from the upper one, stop them at the boundary. Compare a local
prediction loss, a learned inverse and predicted gradients against frozen and end-to-end controls.

On letters the direct local loss recovered about 40% of the gain from end-to-end training over frozen random
features [V38]. Each module still used backpropagation internally. [Local learning at a connection](LOCAL_LEARNING.md)
asks how far a rule using only available activity and feedback could go.

[Back to the problem list](#find-a-tool)

### Locating interference by swapping modules

When a shared model forgets, freeze snapshots before and after the switch. Cross the embeddings, middle
feedforward bank and remaining layers, measuring both skills for every combination. Replacing the bank
can also change which units win. Track routing as well as loss.

Restoring the old bank recovered 42% of the Shakespeare loss increase with individual unit selection and
about 6% in the dense control. None of 24 combinations met both quality goals [F24]. Use this to locate
where interference shows up. A working repair still has to preserve the new skill.

[Back to the problem list](#find-a-tool)

## Predicting text with limited memory

### Comparing small experts at a fixed active width

For a **shared** Transformer, hold the number of active feedforward units constant. Compare individual
units with groups of units in the same bank [F22]. With 20,000 feedforward units, selecting 200 single units learned
TinyStories best and lost the most Shakespeare [F23]. The retention gain from grouping failed to repeat
on a second seed [F26]. Count the cost of ranking candidates as well as the units that win.

For **independent** models, fix the mapping from the last four characters to a predictor that reads eight.
Count unused models and separate endings shared between sources from those unique to the earlier text.
The larger feedforward bank beat 200 networks even with a different mapping or training order [F42] [F44].

The scores below are held-out bits per character. Lower is better [F62].

| Predictor after four passes each on Shakespeare then TinyStories | Final Shakespeare | Final stories | Mean |
|---|---:|---:|---:|
| 200 Transformers | 3.498 | 1.741 | 2.619 |
| 20,000 Transformers | 3.260 | 1.528 | 2.394 |
| 20,000 feedforward networks | 3.122 | 1.478 | 2.300 |
| Four-character counts | 2.572 | 1.712 | 2.142 |

Each Transformer had 3,935 parameters. Only one predicted each character. The larger bank used 100 times
the storage for weights and 6,385 models never trained. Its overall Shakespeare advantage included a better
starting score. On shared endings it **lost more ground**, 0.783 versus 0.708 bits per character. The reduction
in forgetting came from the 11.84% of positions with endings absent from stories [F62]. This comparison used
one seed and fixed routing.

### Backing off to shorter histories

Before adding a neural specialist, try a tree of next-character counts for suffixes of length zero to eight.
For an ending seen T times with D distinct answers, give its shorter parent's prediction p a weight of 8D.
An answer seen C times gets probability `(C + 8D × p) / (T + 8D)`. For an unseen suffix, use p directly.

Longer histories initially hurt because several levels could reinforce the same rare observation [F48].
The stronger contribution from the shorter history cut Shakespeare loss by 0.643 and story loss by 0.204
bits per character [F49]. The advantage over two neural memory systems persisted on fresh passages [F50].

### Choosing which endings to store

At a fixed size, rank each ending by how much it changes the shorter forecast, weighted by its frequency
and divided by its storage cost. Pack the counts and use the freed bytes for more endings. Compare with
keeping the most frequent endings and with repacking the same set without adding any.

At a budget of 3,883,640 bytes, mean extra loss over the full tree fell from 0.141 with frequency pruning
[F56] to 0.0087 with ranking and packing [F57] [F59]. Building the ranking still required full counts.
Two smaller trees beat pooled counts on all four mixed streams under that same limit [F76].

### Combining counts with a neural forecast

Mix next-character probabilities and score the result separately on each source and just after switches.
First compare replacing a neural snapshot with counts. That saved 243 MiB for a small loss on long visits
[F46]. Keeping passages intact increased the value of the old snapshot [F47].

A fixed 75% tree and 25% neural blend won the whole-stream comparison on 16 mixed streams [F52].
Adding the same tree to both a single Transformer and a pair cut the pair's lead by about 82% [F54].
The tree alone still won both story tests in [F65]. [Try a prompt offline](/home/user/data/research/2026-12-27/F00065.html).

[Back to the problem list](#find-a-tool)

## Memory and generalization tests

[Fact experiments](llm-fundamentals/dev/facts/) · [Visual probes](visual-motor-agent/dev/wm_measures.py)

### Sequential task matrix

Carry one checkpoint through a sequence. After each phase, freeze it and score every task so far. First verify
that each task can be learned in isolation.

The dense baseline forgot earlier modular operations [F14]. Copy, reverse and majority were usable controls.
Eight-bit parity failed even on its own at the tested settings [F15].

### Held-out domain perplexity

Test whether a language model transfers beyond its training corpus. Keep the tokenizer and checkpoint fixed,
disable learning and evaluate each domain separately.

The TinyStories checkpoint showed a clear domain gap [F16]. This tests generalization across text sources.
Measuring forgetting also requires a score from before the intervening training.

### Matching exposure and varying order

Normalize the alphabet and layout, hold training batches fixed and compare alternating batches with long
blocks in both orders. Include two related sources. In the mixed curriculum one shared network beat even
separate predictors given the correct source [F33]. With long blocks, training on the second source raised
the first source's loss by 0.6825–0.7087 bits per byte for Shakespeare and stories. Switching between two
TinyStories generators actually improved the earlier score at the end [F34].

Use alternating practice as a control when both sources are available. A pair beat sequential training
consistently over two starts, but a single learner with access to alternating practice remained competitive
[F43] [F51]. Report which examples each method could revisit.

### Self-generated retention tests

When earlier examples are unavailable but the old models are accessible, ask them to supply test material.
This measures how much their predictions changed. Calibrate it against real earlier tests before using it
to decide whether to keep a branch.

1. Freeze the old pair. From each member sample 64 passages of 128 characters, starting with a space at
   temperature one. Keep the same passages for both evaluations.
2. Score them with the deployed pair before and after adaptation. For each generator compute the increase
   in bits per character. Use the larger increase. Score an unchanged pair to check for zero drift.
3. Compare with the largest increase on four earlier open tests. Repeat with fresh samples. Shuffle the
   128 targets within each row, including spaces, to preserve letter counts while disrupting order.

| Cutoff for increased loss after 512 updates | Real cases above cutoff | Generated passages, two draws | Same characters shuffled |
|---|---:|---|---|
| 0.15 bits per character | 8 of 18 | 8/8 found both times, 1 and 3 false alarms | 0/8 found both times |
| 0.03 bits per character | 15 of 18 | All 18 flagged both times | 0/18 flagged in either draw |

Generated passages overestimated damage in every case [F94]. With **i** and **o** exchanged in one run,
the real increase was 0.232. The generated estimates were 0.282 and 0.290. Shuffling gave −0.104 and
−0.116 [F95]. [Inspect the two versions](/home/user/data/research/2026-12-27/F00095.html).

Both draws used the same 18 histories, mostly artificial spelling conflicts. Only two ordinary continuations
had the needed checkpoints. No weights learned from the samples. In a temporary branch, ask how
much generated loss rises without the parent. At 16 updates this missed every useful backup
on the first returning story excerpt [F96]. In [F98] the first 32-update exam missed
all four valuable i/o backups. Later trials recovered two, both in the same training order.
Removing the old parent early can leave the next exam testing an already changed model.
Training by [replay](#synthetic-replay-from-image-patches) would test a different mechanism.

### Fact exposure, forgetting and savings

Inject identifiable facts into a stream. Count showings to criterion, probe without updating, then measure how
many showings relearning takes. Change wording and query direction separately. Compare each answer with its score
after unrelated names. A recently seen city can be likely after any name [F20].

Median showings fell from 21 to two as size increased, yet every size forgot within a few thousand steps.
Relearning took about half as many showings [F20]. Several training wordings still gave poor recall on an unseen
wording [F21].

### Spacing and rate schedules for facts

To compare reminders fairly, hold the number of showings fixed. Measure recall from the last showing and report
both the fraction retained and total facts available at the end.

Under the tested Adam settings, facts shown together lasted longer than facts spaced ten steps apart. A decaying
rate left the larger model with 3,006 facts versus 1,874 [F21].

### Conflicting rules on matched inputs

Vary the history while keeping the final image identical. Restrict scoring to cells where two rules disagree.
Count a success only if the model gets the cell right under both histories.

Learning the reverse shift drove the original shift from 80.93% to 0.26% [V228]. With long mixed preparation, a
substitution rule survived 240k ticks of shifts [V240]. Record prior exposure and test both orders.

### Savings in relearning

Measure retention before any new practice. Then reset the optimizer and compare progress on identical examples
with two controls, an equally trained model new to this task and a fresh model.

After 240,000 ticks away, the old model found 8.59% of food discs. After 2,000 ticks back it reached 48.97%
versus 1.46% and 1.07% for the controls [V242]. The advantage took longer to appear after a million ticks away
[V248]. Restoring one layer without retraining tests where part of the skill remains accessible [V245]. *Related*
[V232] · [V233] · [V241] · [V243]

### Frozen returns and relearning curves

When a skill disappears, test it before any refresher. Switch with and without the previous frame history, then
compare return practice against the original learning curve.

Both histories lost readable first commands by 16 Discs updates [V408]. After 6,000 fresh demonstrations the
returning model clicked 175/180 first targets versus 17 the first time [V409]. A 500-example return test missed
these savings [V407].

### Readout probes and balanced scoring

If behavior fails, freeze the model. Compare its original output, a fixed linear reader and a newly fitted reader
on separate boards. Score each direction equally.

After 10k Discs updates an ordinary learner clicked only 2/180 targets, yet a fresh reader recovered 147 first
moves [V412]. On the lower-rate model, a centered reader scored 80% overall and 48% balanced, missing every
vertical move [V413].

[Back to the problem list](#find-a-tool)

## Representing observations

[Universal model](visual-motor-agent/notes/universal-model.md) · [Frame codes](visual-motor-agent/notes/codes-cnn-slow.md)

### Shared tokens and missing senses

When several senses describe one scene, predict patches, words, actions and body signals in a common sequence.
Blank each sense for longer than the context and test what the other one supplies.

A unified predictor retained cursor and target information [V19]. Across all ticks with vision absent,
poison contacts averaged 3.5 per 1,000 with meaningful words and 14.1 with shuffled words [V70].
The [imagery note](IMAGERY.md#what-the-models-already-show) separates the effect on action from how
well the model reconstructed the named object.
*Related* [V20] · [V66]

[Communication between Transformers](COMMUNICATION.md) proposes separate tests for learning to use
speech and for inventing a code when two models have different information.

### Interpolated bin embeddings

When a linear input map treats distinct symbols too similarly, place each value between two neighboring bins.
Give the nearer embedding more weight and use the same bins for prediction.

Best validation error fell from 1.796–1.804 to 1.718–1.745 nats per letter across three seeds [V30]. Changing
both the input and output in an earlier control obscured the effect [V29]. *Related* [V26] · [V27] · [V28]

### Multiscale local attention

For large spatial inputs, keep detailed nearby patches and read a small neighborhood of summaries at each coarser
scale. Preserve the order in which information becomes available.

On one GPU, expanding the view from 64 to 128 pixels per side multiplied time per tick by 5.2 versus 10.5 with
all summaries [V73]. That benchmark measured speed. On text, a spatial window cut off preceding letters and
raised validation error from 1.703 to 1.895 nats per letter in one run [V50]. *Related* [V37] · [V39] · [V40] ·
[V41] · [V42] · [V43] · [V44] · [V45] · [V46] · [V47] · [V49] · [V54] · [V146]

The [proposed activation plane](TRANSFORMER_PLANE.md#a-plane-of-intermediate-results) adds a second
choice alongside spatial range. Which earlier layers or parallel branches can a reader inspect?

### Denoising and motion-based targets

Train on damaged inputs paired with clean targets. For a permanent blind spot, use known camera motion during
training to fill missing target pixels with the last visible values at those world coordinates.

At 60,000 ticks, mean blind-spot error was 27.03 gray levels with black targets, 3.67 with motion-based targets
and 1.56 with complete targets [V106]. Models trained at high noise levels could perform worse on clean images
[V77]. *Related* [V74] · [V75] · [V76] · [V105]

### Frame differences against a moving average

To retain slow movement in two images, give the model the current frame and its difference from an exponentially
weighted average of previous frames. Recompute that difference from predicted frames as the forecast advances.

At eight steps, the model located 61–64% of slow discs within two pixels versus 25–31% using consecutive
differences and 67–73% using eight frames [V150]. These ranges cover two seeds and one repeat. Measure forecast
distance in world time when changing the frame rate. *Related* [V141] · [V142] · [V143] · [V144] · [V145] ·
[V151]

### Quantized frame codes

To keep generated shapes sharp, encode each frame as a grid, round each feature to a small set of levels and
predict probabilities for the next levels. Feed the predicted codes back directly.

In one court run per setting, at least half the balls stayed within two pixels for 22 steps with binary codes
versus 14 with continuous codes trained without a pixel loss [V135]. On moving discs, quantization reduced
next-frame accuracy and small tracking differences varied across repeats [V136]. Compare with a continuous code
trained under the same image supervision. *Related* [V134] · [V147] · [V148]

[Back to the problem list](#find-a-tool)

## Vision and compression

[Shared vision](visual-motor-agent/dev/shared_vision.py) · [Cursor vision](visual-motor-agent/notes/cursor-game.md)

### Reconstruction and prediction controls

When forecasts fail, reconstruct the true future to check what the visual system preserves. Compare prediction
with copying and a frequent answer, then try a deterministic rule that copying cannot solve.

Holding a page for seven ticks raised character reconstruction from 21.30% to 89.79% while next-page accuracy
fell from 4.99% to 3.56% [V225]. A predictable shift yielded 80.93% on unseen boards [V226]. This supplied a
skill whose later loss could be measured. Establish acquisition before diagnosing forgetting [V220]. *Related*
[V219] · [V221] · [V222] · [V223] · [V224] · [V227]

### Visual drift with a frozen predictor

If a familiar task fails after training vision elsewhere, hold the Transformer fixed. On the same old clips
compare forecasts with reconstructions of the real future. Score objects as well as pixels, and check
acquisition on the new task. A visually readable reconstruction can hide a change in the code the predictor uses.

After 500 cursor-game updates to vision, food localization eight frames ahead fell from 55.91% to 1.61% at
the usual rate [V482]. At one hundredth of that rate, vision located all 2,048 true future food centers
within two pixels, yet prediction fell to 44.58%. At 3,000 updates it reached 11.38% and only 194/1,224
cursor clips passed the layout check [V483]. [Watch the comparison](/home/user/data/research/2026-12-27/videos/vm-00483.mp4).

Match each target across both forecasts and both reconstructions. Among targets both vision pairs still
recognized, count lost forecast hits minus new hits and divide by all targets. In a [recount of V482](research_tools/critique/README.md)
after 20,000 updates, this accounted for 615 net lost food hits out of 2,048. Only 71 of 14,336 letters
remained readable under both pairs, too few to test for a ten-point loss this way.

### Selecting vision by reconstruction error

Reconstruct the last four observed frames with two frozen encoder and decoder pairs. Select the pair with
lower error. Compare with source labels, shuffled decisions and a brightness-only rule.

Selection agreed with the labeled choice on all 3,144 clips, but maximum brightness also separated the
worlds [V484]. After rescaling, CPU and GPU outputs differed by up to 32 gray levels against a limit of
three [V485]. The resulting zero exact cursor layouts is diagnostic only. A test with overlapping brightness
and two competent visual pairs remains open.

### Spatial and temporal compression

Group nearby frames into grids to save memory. Check whether the smallest object survives spatial compression and
whether a grid spans a sudden change.

At fixed code size, shrinking a 4 × 4 grid to 2 × 2 cut 16-frame ball accuracy from 56.0% to 19.0% [V176]. One
future frame per grid instead of four raised seven-frame letter accuracy from 86.28% to 95.36% [V392] but cut
eight-frame ball accuracy from 24.46% to 8.67% [V394]. Eight frames per grid saved 57% of peak tensor memory over
one in a separate comparison [V158]. *Related* [V157] · [V159] · [V166]

### Denoising and repeated reconstruction

Before predicting anything, give the encoder and decoder the correct board. Add varying noise, train against the
clean board, then feed reconstructions back for 1,000 passes. Read each object and command separately.

One good pass hid obstacles turning into cursors [V437] [V438]. Averaging command squares on every pass helped
[V441]. Two training passes with fresh noise on the second kept 782/792 boards correct throughout versus 414 with
ten passes [V443]. *Related* [V439] · [V440] · [V442]

The [missing-region proposal](MASKED_PREDICTION.md#where-to-remove-information) compares damage to
pixels before encoding with erasing a group of tokens after attention has shared information.

### Temporal alignment tests

Whenever the observation format changes, round-trip actual moving clips, repeated states and every grouping the
temporal encoder can see. Check the cursor as well as the command.

Training on motion raised the number of clips reconstructed correctly on the first pass from 0 to 792/792 [V444].
Pairing commands with results caused the cursor to disappear [V450]. Fine-tuning on both alignments restored
all 1,440 first pairs in each [V451]. Every command survived even in the failing setup, yet zero
shifted pairs did. Before testing a predictor, [run the lab checks](LAB.md#the-cursor-example)
on the actual representation. Include blocked moves and missed clicks separately. Even with the
repaired codec, the predictor answered all five interventions on only 27/288 mazes [V452].

Recheck the exact event sequence even if the codec and grouping are unchanged.
On arrival followed by an immediate reverse [V486], the full record lost all
572 overlapping pairs per alignment. Every other legal move, wall push and missed
click passed. No reduced-memory method could be evaluated on that input path.

[V487] **separate a slot limit from a byte limit.** With lossless patch
transport, four shared exceptions and two means retained both orders and
alignments for all 288 mazes. A fixed split kept 144. Full histories also
fit the reserved bytes. Direction lamps can reveal the events by themselves.

[V488] **match distractor and event duration.** Median ranking of
three frames retained 288/288 mazes with isolated flashes versus
raw 2. With two-frame flashes both scored zero. The commands here
also lasted two frames. Keep original observations for retrieval.

[V489] **Keep an exact patch history for late questions.** A shared
dictionary with a list of changes per location stored all pixels
in 3,845.5 bytes per clip on average with paired flashes. Point
reads cost 26.8 bytes versus 39.3 for Full. Most tied. The spatial
directory helped reduce rare expensive reads. Check storage and
touches against the same dictionary without the index.

### Resolution sweep for pretrained video encoders

To decide whether to reuse a video model, vary resolution and object size independently. Compare exact object
positions, complete sequences and the number of latent values needed.

Widening the cursor alone left zero complete sequences [V455]. Wan 2.1 restored 0/180 at 64 pixels per side and
180/180 at 256, with 16× the code size [V446] [V456]. Discs already had exact centers at 192 [V458]. *Related*
[V457]

### Decoding adjacent intensity bins

When a small object vanishes in an average over possible pixel intensities, combine the most probable bin with
its stronger neighbor. Compare decoders on identical model weights.

In Breakout the ball stayed within two pixels in at least half the forecasts for 9.1 ticks versus 1.0 with the
full mean [V119]. Sampling peaks can restore a missing serve but introduce stray pixels [V125].

[Back to the problem list](#find-a-tool)

## Forecasting motion

[Block prediction](visual-motor-agent/notes/blocks.md) · [Forecast comparisons](visual-motor-agent/notes/forecast-worlds.md)

### Object tracking against simple baselines

When a forecast looks plausible, compare it with a frozen frame and a straight line fitted to recent
observations. Score the share of objects within a fixed radius at each step and count missing objects separately.

In the court, forecasts beat both the last and mean frame on pixel error for 22.7 steps, yet fewer than half the
balls stayed within two pixels after about nine steps [V119]. In straight flight, models still drew 93.5–100% of
food discs at step eight but placed only 22.4–56.5% accurately [V137]. *Related* [V120]

### Joint training of vision and prediction

When reconstruction preserves a moving target but forecasts lose it, train the encoder and decoder on prediction
errors as well as reconstruction errors.

Food disc accuracy eight frames ahead rose from 44.6% to 58.1% [V156]. Freezing vision after reconstruction
training gave zero hits on the Breakout ball at that horizon, versus 72.9% for joint training [V174]. A second
decoder trained on frame differences gave inconsistent gains [V163] [V173]. *Related* [V164]

### Direct block forecasting

To reduce serial computation, predict several future frames together and feed back only at block boundaries.
Compare with a stepwise model trained on the same future horizons, matching both experience and elapsed time.

At equal training ticks, the eight-frame block tracked fewer food discs than the stepwise model at step eight
[V154]. In two-seed timing comparisons, the block led at equal time when running alone on a GPU, but the lead
depended on hardware and horizon when the GPU was full [V155].

### Feeding forecast blocks back into history

For long forecasts, predict several frames in parallel, append their codes to the history and repeat. Train on a
single block first, then introduce feedback gradually if needed.

Two eight-frame calls placed 56.0% of balls correctly at frame 16 versus 8.5% with one long call, despite similar
pixel errors [V171]. Gradual feedback beat immediate feedback at eight frames in both worlds, with no clear lead
over single-block training [V175]. *Related* [V160] · [V161] · [V165] · [V183]

### Self-forcing and multistep prediction loss

When errors compound, feed predictions back during training and score later steps against real observations.
Compare with stopping the gradient through the feedback path.

Up to three steps of self-forcing extended ball tracking from 10.8 to 16.2 steps across six seeds but did little
for unfamiliar discs [V121]. Training on steps two through eight extended food disc tracking from 5–6 to 9 steps
with continuous codes [V138]. A patch model failed to reproduce the gain [V139]. *Related* [V32] · [V33] · [V34]
· [V102] · [V122] · [V123] · [V124]

### Iterative refinement

When a forecast needs correction, keep the observations fixed and have the same model revise its draft. Train on
each draft and check how early inference can stop.

At 32 frames, four-pass training produced 73.8% ball accuracy on the first draft and 73.3% on the fourth.
Single-pass training reached 66.8% and four-pass training took about 2.7 times as long [V181]. Results on Discs
were inconclusive [V162]. *Related* [V172] · [V184]

### Random masking of observations

For missing inputs or limited training time, randomly zero some observed tokens during training. Leave targets
clean and test both clean and damaged inputs.

Masking each token with probability 1/16 raised clean 16-frame accuracy from 19.9% to 24.6% for food [V167] and
56.0% to 72.1% for balls [V177]. Both leads were uncertain with four times the training budget [V180]. *Related*
[V186]

### Multiple hypotheses

For ambiguous futures, generate alternatives and give most training weight to the closest one. Learn to choose a
branch from the history and score both coverage and the actual choice.

At eight frames, at least one of three predictions located the ball 91.13% of the time and the chosen one
succeeded 80.76% of the time. The advantage over equal training weights at 32 frames reversed across seeds
[V189].

[Back to the problem list](#find-a-tool)

## Time and hidden state

[Ordered context](visual-motor-agent/notes/ordered-context.md) · [State and motion](visual-motor-agent/notes/masks-movement-state.md)

### Matched histories and state swaps

To test whether state carries hidden information, construct opposite histories that end in the same image. Swap
the states between trials and score direction and position separately.

With a band hiding discs for eight ticks, a recurrent model distinguished opposite histories in over 99% of cases
but located only 42–43% of food discs within two pixels. A window fed its own forecasts reached 73–81% [V152].
*Related* [V56] · [V57] · [V80] · [V82] · [V92] · [V93]

### Ordered recall with recurrent state

When histories end identically, save the earlier changes in order or carry a small recurrent state at each
position. Test by swapping two early cues and requiring both answers to be correct.

With a common 16-frame ending, ordered changes solved 4,096 paired cells and a clock alone solved two [V265].
Across 24–64 distracting frames, recurrent memory solved 8,191 of 8,192 pairs and resetting it at the last 24
frames solved zero [V266]. Learning a reversed rule still erased the old skill. *Related* [V264]

### Learned initial state for a new rule

When a new opening signals a different use for familiar cues, freeze the shared memory. Let the opening select a
separate output branch and learn its initial memory state from forecast errors.

Training a spare branch alone reached 1.36% across both orders and rules [V267]. Learning 512 initial values
reached 100% after 6,000 windows and held through 24,000, when fixed zeros scored 66% [V269]. Distinct openings
enabled immediate selection on all 18 returns [V270]. Identical openings require evidence from earlier outcomes.
*Related* [V268]

The [branching proposal](BRANCHING.md#what-a-branch-needs) takes this one step further. Each winner
would prepare a short list of candidates for the next decision.

### Prediction at event boundaries

For images held between changes, estimate the interval and show the model distinct images at its training speed.
Place each prediction on the observed clock and feed it back when a second change is due.

On five-frame displays, feeding the first prediction back solved all 3,810 two-change conflicts versus zero when
holding the first prediction [V286]. Using the latest interval gave perfect letter accuracy on four regular
schedules. With alternating durations it scored 53.125% versus 64.96% unmodified [V288]. Use the same timing
convention when comparing visual histories. *Related* [V283] · [V284]

### State correction by prediction error

To track a changing scene, update a temporary state by taking a gradient step on the error between the predicted
and observed frame. Freeze the weights to test what the state carries, then stop corrections to test forecasting.

With corrections, a convolutional network located food discs within two pixels in over 99% of late observations
across two seeds [V140]. With no corrections throughout training it painted the background. Starting from a
corrected state and forecasting freely, it tracked only 50–58% by step eight. *Related* [V126] · [V127] · [V128]
· [V129] · [V131] · [V132] · [V133] · [V149]

### Decaying fast weights as short memory

Add a temporary weight change based on the newest window to the ordinary weights and decay it each tick. To test
what the updates alone carry, replace the visual inputs with black frames or the model’s own predictions while
still supplying training targets.

Fast weights helped inside the visible context but failed to recover the location of food that left it [V94]. In
the blind test they could restore a paddle without reliably restoring the ball [V130].

### Bridging gaps in observations

When observations stop, feed predictions back to bridge the gap. Hold the target fixed, then test resetting
memory and replacing predictions with missing values separately.

After 32 missing frames and eight more forecast frames, the recurrent model found 30.4% of balls with memory
intact, 0.7% after a reset and 1.1% with missing values [V185]. An earlier model without recurrence reached 39.8%
[V178]. A reset tests reliance on memory. To measure drift, end observations earlier for the same target [V182].
*Related* [V168] · [V188]

[Back to the problem list](#find-a-tool)

## Reward and replay targets

[Learning and acting](visual-motor-agent/notes/agent.md)

### Costs before clipping

When penalties disappear at a limit, log the uncapped change and include it in the learning target. Count how
often the event still changes the signal.

Slowing hunger made 82% of hazard contacts visible at initialization, up from 28% [V15]. Charging the full poison
cost prevented starvation in all 12 runs with inertia versus four failures before, but food stayed low [V99].
Refresh stale targets separately. *Related* [V13] · [V17] · [V18] · [V53]

### Temporal-difference learning with fresh replay targets

For delayed outcomes, store transitions and recompute their targets on replay. Give a meal value 1 and otherwise
use 0.95 times the current estimate for the next action taken, minus the immediate poison cost.

With inertia, refreshing this target raised food from 9.8 to 55.5 per 1,000 ticks across 12 seeds [V100]. An
earlier four-step bootstrap helped when the world exceeded the view [V91], with no clear food advantage in the
small world [V88]. Check predictions against realized returns grouped by distance to the next event. *Related*
[V71] · [V72] · [V85] · [V86] · [V87] · [V90] · [V97] · [V98]

### Intermediate rewards and delayed credit

When the final outcome is far away, give feedback for a useful intermediate action and score both goals
separately. Measure how far back the predicted value reflects the real outcome.

Rewarding paddle hits raised the advantage in returns over random play from 8.2 to 21.9 percentage points in the
size-weighted brick game [V107]. A single run reached 95% returns after one million ticks without preferring
better bricks [V109]. Increasing the discount factor to 0.997 also failed to establish a preference [V111].
*Related* [V103] · [V104]

### Choosing experiences for replay by surprise

When replay storage is limited, divide each token’s prediction error by its recent average for that position.
Score each short sequence by its largest ratio and keep the most surprising quarter.

With space for 100,000 of 500,000 ticks, all three agents kept foraging while all three retaining only recent
history stopped eating [V25]. When the full history fit, keeping it still yielded more cautious behavior [V24].
Use an equal-size random buffer to isolate which experiences matter. *Related* [V5] · [V7] · [V22] · [V31]

### Reward timing and eligibility traces

Give earlier actions credit by tracking a decaying sum of gradients from moves that displaced the cursor. On
success add half their weighted mean to the click gradient. Clear the trace at success or timeout.

Raising or lowering the rate around a click both hurt [V424] [V428]. A trace raised live success from 65.6% to
72.4%. The unassisted obstacle improvement fell short of the target [V425].

### Curriculum learning and transfer

When a difficult setting prevents useful early experience, first teach the skill under easier conditions and then
introduce the difficulty. Test the old task again after switching.

Showing food for the first 20,000 ticks before restricting visibility raised later intake from 20.5 to 34.2 per
1,000 ticks, without evidence of remembering its hidden location [V83]. Prior foraging helped Breakout, but
training in reverse hurt foraging and old skills faded within 10,000 ticks [V117]. *Related* [V16] · [V81] ·
[V95] · [V153]

[Back to the problem list](#find-a-tool)

## Choosing actions

[Agent configuration](visual-motor-agent/dev/configs/U_agent.json)

### Inverse dynamics from random actions

Before rewards are available, predict the outcome of an action and infer the action from successive visual
features. Test by comparing the predicted frame against outcomes of alternative moves.

At one million steps, adding inverse dynamics raised nine-way action retrieval from 26.9% to 91.4% [V1]. Check
performance where objects overlap as well as on open background. *Related* [V3]

### Agent-centered coordinates

When steering depends on relative position, keep the agent at the center and move the scene around it. Check that
the camera shows what the agent can touch.

In frozen tests after 100k ticks with four-step lookahead, centering the view raised food contacts from 19.7 to
43.7 per 1,000 ticks and lowered poison contacts from 3.0 to 2.6 [V36]. A forward-only car could find boxes but
showed little preference for food [V62]. *Related* [V11] · [V12] · [V59] · [V60] · [V61]

### Model predictive control with the cross-entropy method

When successful moves are rare, learn to predict their effects from random actions. Sample short sequences, refit
the sampler to the best predicted outcomes, take one step and plan again.

Ranking by predicted hunger gave an 89% hit rate versus 23% with random costs [V2]. Retraining on the planner’s
near misses improved aim [V4]. With inertia, simulating each push for four ticks raised food from 18.2 to 26.7
per 1,000 ticks [V96]. Compare imagined lookahead with actually repeating the move. *Related* [V23] · [V35] ·
[V114]

### Ensemble scoring of whole moves

When several local models control one body, let each propose a whole move. Have every model score every proposal
and choose the lowest mean cost.

Over eight seeds, poison contacts fell from 3.90 to 1.30 per 1,000 ticks compared with taking the most optimistic
proposal, with similar food intake [V63]. Expanding from 16 to 64 models cost about four times as much per tick
with no clear food gain [V65]. Compare with choosing a model at random to measure the value of the vote.
*Related* [V51] · [V52] · [V55] · [V64] · [V67] · [V69] · [V78] · [V79]

### Candidate sampling and action ranking

If proposals repeat, keep one ordinary policy sample and draw the rest at higher temperature. Check distinct
moves, how well their scores rank them, and how often a better move clears the threshold for changing course.

With inertia, sampling 15 of 16 moves at temperature 2 raised food from 55.5 to 71.6 per 1,000 ticks [V101]. In
Breakout with higher replay, more variety gave no clear improvement in returns [V113]. Repeating each move for
four ticks improved ranking but cut returns by 6.5 percentage points [V118]. Use a fixed grid of moves to test
the scorer independently of the sampler. *Related* [V21] · [V58] · [V84] · [V89] · [V110] · [V116]

### Policy distillation with a separate gradient

To replace repeated search, train a small policy to imitate the moves the planner actually took. Stop the
imitation gradient at the shared features and clip the policy gradients separately.

The isolated linear policy hit 80% and 91% of targets alone after 30,000 steps and left the world model unchanged
[V9]. Imitating the agent’s own unguided actions failed to teach aiming in eight runs [V6]. Check that the policy
can read target direction from its inputs. *Related* [V8] · [V10] · [V14] · [V68]

### Actor training in imagination

Train an actor on trajectories generated by a learned world model. Compare with ranking candidate moves and with
an actor trained directly in the environment. Report real interactions and compute separately.

In the final 10k of 60k ticks, DreamerV3 returned 99.2% of balls versus 65.2% for candidate ranking and 20.2% for
PPO. In foraging it hit poison 23.1 times per 1,000 ticks versus 7.9 for ranking [V108].

### Policy gradients and actor checks

When replacing search with an actor, track action diversity, replay effects and task success. Check whether the
critic sees a hazard before blaming its planning horizon.

The Dreamer comparison still ate poison with a shorter horizon despite a detectable cost [V112]. A separate
policy-gradient actor narrowed to a nearly fixed move within 20k ticks in the six-seed test [V115].

[Back to the problem list](#find-a-tool)

## Preserving skills in shared weights

One open question is whether connections can [learn resistance to change](TRANSFORMER_PLANE.md#how-a-connection-might-lock)
from their own history. A second is whether a skill remains intact but [the reader stops using it](TRANSFORMER_PLANE.md#did-the-model-forget-or-did-it-stop-reading-the-right-place).

### Interleaved practice and weight averaging

When tasks recur, shorten visits at equal total exposure. Maintain an exponential moving average of the weights
for prediction and evaluate each skill just after practicing the other.

With a 4,000-update half-life, shortening visits from 2,000 to 250 ticks raised retained 16-frame ball accuracy
from 54.21% to 90.59% [V196]. With 20,000-tick visits every tested average scored zero on balls after Discs
[V193]. Frequent alternation also sped early learning of opposite letter shifts [V231]. *Related* [V170] · [V229]
· [V230] · [V234] · [V235] · [V236] · [V238]

### Fast and slow weights versus a smaller learning rate

To limit drift during familiar practice, compare a reduced learning rate with a slow copy that absorbs part of
each change while fast changes decay. Test acquisition of new skills separately.

After 240,000 letter ticks, food accuracy was 54.35% at a quarter of the usual AdamW rate, 54.25% with fast and
slow weights and 8.64% at the original AdamW rate [V249]. All three methods lost the old shift when learning
letter substitutions [V250]. *Related* [V190] · [V237] · [V239] · [V247] · [V252] · [V255]

To set a [branch's averaging rate](BRANCHING.md#how-slow-is-a-year), count the updates that actually
reach its slow weights. Check [visual compatibility](BRANCHING.md#when-the-shared-visual-code-moves)
by testing old and new encoders, predictors and decoders in every combination.

### Weight salience versus random updates

Rank weights by the absolute value of weight times loss gradient. Update the top fraction and compare with a
fresh random fraction. Test full inference and masked inference separately.

The random 10% retained 87.26% on rule A, the top 10% retained 77.64% and ordinary training retained 49.55% at
the last three Breakout exits. Using only the latest 10% for inference put both masks below 0.5% [V403].

### Random partial updates

When a shared model changes too quickly, predict with all weights and draw a fresh random subset to update each
step. Pause the remaining weights and their optimizer states.

After 200,000 ticks away from letters, updating 10% kept 87.53% letter accuracy but reached just 2.69% on the new
ball task. Updating 30% gave 62.56% on letters and 17.31% on balls [V406]. Compare with a lower learning rate on
all weights [V404] [V405].

### Spaced replay of stored episodes

Periodically train on old episodes. Measure the minimum accuracy before each reminder, then check immediately
afterward for damage to either skill. Count extra updates.

At a quarter of the usual learning rate, replaying 1,000 old Discs ticks every 40,000 letter ticks raised food
accuracy after a million ticks from 28.37% to 59.52% [V258]. Halving the replay gave 57.42% [V259]. With fast and
slow weights, a reminder sometimes hurt [V257]. *Related* [V187] · [V244] · [V246] · [V251] · [V254] · [V256]

### Rehearsal frequency for conflicting rules

If old and new answers conflict, interleave an old-rule update every few new ones. Compare at equal new-task
exposure and follow joint accuracy throughout acquisition.

After 24,000 ticks of substitutions, one shift update per 16, 8 or 4 new updates gave 8.37%, 37.00% and
61.56% joint accuracy [V260] [V261]. Even the last schedule gave only 7.81% halfway through [V261]. *Related*
[V253]

### Synthetic replay from image patches

When old recordings are unavailable but objects, layout and timing recur, use a frozen predictor to infer where
familiar patches move. Rearrange current patches to generate practice sequences.

After 24,000 ticks on one letter stream, the model solved both rules on 86.16% of conflicts with patch replay and
61.56% with real replay [V263]. Rehearsing raw predicted codes reached 0.67% [V262].

[Back to the problem list](#find-a-tool)

## Specialist selection

For a forecast, [compare the last observed frames](#separate-thresholds-for-forecasting-and-training) or
[look up a visual key](#visual-lookup-by-temporal-correlations). Separately decide
[whether the winner should learn](#allocating-training).

### Checkpoint selection by recent error

When a familiar task returns without a label, let a frozen checkpoint and the continuing model predict the last
observed block. Use the lower pixel error to choose which model forecasts next.

The selector chose the expected model in all 40,960 decisions on repeated histories wholly inside one of two
visually distinct worlds [V192]. Storing the earlier weights in eight bits used 26.56% of the extra space and
lost at most 0.79 percentage points at 16 frames [V195]. Restoring selected modules alone recovered little after
20,000 ticks [V194]. *Related* [V191]

### Weighting forecasts by past errors

When both experts can predict each symbol, start with equal weights. Mix their probabilities before seeing
the answer. Multiply each weight by the probability its expert gave the observed answer, normalize and
allow a small chance of switching before the next prediction. Both experts still run [F25]. Test a selector
that sees only layout. Even with letter identity hidden, layout alone identified over 92% of targets on long
visits to the original texts [F29].

With a switch chance of 1/256 per character, earlier errors helped on identical eight-character histories
with conflicting answers during 256-character visits. They hurt on 32-character visits [F70]. Include equal
weights and several fixed switch rates. Learning which rate to trust missed the improvement target on all
four mixed schedules [F73].

**Isolate access with identical predictions** [F100]. Hold all three predictors fixed
on return. Compare carrying their vote probabilities with a diagnostic reset and a
rule that mixes in 1/32 of the starting probabilities after every target. The reset
knew the switch and passed all eight spelling comparisons. Gradual adjustment passed
four and raised continuation loss by 0.01676–0.02940 bits per character. Compare
unchanged text and measure access before doing any more training.
[F105] changed participation on F100’s archived backup streams. Extra votes
cut interruptions but exceeded the budget on ordinary and repeated text.
[F106] fixed access at half of every visit as well as the new stream.
Voting on every scheduled block beat requiring a win in the last two
checks by 0.01992 bits per character on spelling returns. Advancing
checks after recent errors shortened the wait but missed all four swaps.
[F108] let every paid forecast vote. Compared with requiring
recent wins, old stories improved while the new stream and visits
to Shakespeare and new stories worsened in all 36 comparisons.
The charge for a forecast and its influence can be controlled separately.

**Keep a protected predictor in the forecast** [F112]. Pick the
best eligible original on 32 characters. Begin the next 96 at
equal odds with a challenger. Multiply each weight by the
probability assigned to each actual character before predicting
the next. The whole continuation costs at most one bit over
the better of those two, even on old skills. This gave up at
most 0.01042 bits per character on old tests and improved fresh
H by 0.53000 and 0.53735 with F111 Most. Requiring two extra
bits to switch still lost 0.03865 and 0.04312 on respelled G.
A constant average also failed. The two mixtures used about 53%
more forecasts under the full-pass convention. Fixed models,
true preceding characters and a reset for each excerpt.
[Inspect the tradeoff](/home/user/data/research/llm-fundamentals/exp_00112/comparison.html).

**Check whose early lead reverses** [F114]. Dropping a predictor
when the other led by eight bits beat scheduled and random stopping
at similar costs. It cut estimated cached work by 26.65% and 26.72%
and stayed close on new stories. Old respelled stories lost
0.10396 and 0.09762 relative to Original. When the new copy won
early on those passages, the original would have won the rest in
107/107 and 102/104 cases. The first 32 characters often favored
that original. Committing early forfeits the mixture bound.
[See when the wrong reader left](/home/user/data/research/llm-fundamentals/exp_00114/comparison.html).

**Check for agreement before releasing a reader** [F116].
Remember who won the first 32 targets. Mix equally at the start
of the next 96 and commit only after that same winner leads by
eight bits there. Keep mixing on the crossing target. This saved
24.30% and 24.63% of cached predictions on new text. Excess over
full mixing stayed below 0.005 bits per character on every probe.
Matched clocks lost at least 0.05654 on their worst probe. A warm
single-thread CPU sample of 80 presentations per order saved
42.60–43.86% in mean elapsed time across runs. Prefix and suffix
can both point the wrong way. This forfeits the mixture bound.
[Inspect all early decisions](/home/user/data/research/llm-fundamentals/exp_00116/comparison.html).

**Keep both prefixes available after a long absence**
[F136]. On the two final [F132] pairs, choose the
winner on 32 prefix targets immediately for 37.5% fewer
predictions at up to 0.01798 extra bits per character.
Wait for the same reader to lead by eight bits on the
continuation for about 30% fewer at up to 0.00204 extra.
A fixed 22-target wait failed both seeds on Shakespeare.
Omitting the idle reader throughout cost 0.699–0.723 on
Shakespeare, hidden by an average cost below 0.013 if
one passage in 32 is Shakespeare. Frozen score replay,
assuming cached states. Both readers start each passage.
[Compare stopping choices](/home/user/data/research/llm-fundamentals/exp_00136/001_wake/comparison.html).

**Invite the second reader on a difficult opening** [F137].
Start with the reader that won more of the previous 1,024
passages. If loss over 32 targets exceeds its recent mean
by one sample standard deviation, pay for the other prefix
and mix their continuations. On all twelve frozen [F135]
pairs this met the quality and cost targets. It called on
97.23% of Shakespeare and 14.13% of stories, saving 22.16%
of balanced forecasts on average. Worst Shakespeare price
0.02337. Blind calls at the same cost lost 0.298–0.3225.
Three missed passages accounted for 31.8% of the net
Shakespeare cost. Calibration followed a long story run. The same
open tests and two starts recur. No measured speedup.
[See the invitation threshold](/home/user/data/research/llm-fundamentals/exp_00137/001_rouse/comparison.html).

**Combine selective invitation with early release** [F138].
Use [F137] to start the second reader, then [F136] to
release one on agreement. Across the same twelve frozen
pairs this saved 38.60% on average and met every 0.03
style margin. Starting both and choosing after 32 targets
also passed, saving 37.50%. Combining invitation with
immediate choice saved 43.04% but missed Shakespeare
twice. Forecast counts assume cached state. A delayed
start may cost time when the other prefix has to catch up.
Both readers remain stored. No online training here.
[Inspect the cost and quality of each decision](/home/user/data/research/llm-fundamentals/exp_00138/001_release/comparison.html).

**Check the first unannounced return** [F139]. Resume both
readers with their own optimizer clocks. Give them identical
stories up to the first replacement, compare prediction rules
before updating and keep learning common to all rules.
Across 96 paired continuations the quiet reader won 95 first
suffixes. Invite called it 94 times. Both omissions were on
seed 2702, costing 0.03349 extra bits per character on average
over that seed's 48 first returns. Trying both prefixes and
choosing immediately lost 0.05641. Both exceeded the 0.03
margin, despite saving about 52% and 54% of mixed CPU
forecast time. Later returns passed. Training still used
both readers. Two original seeds and twelve related pairs.
[See the two missed calls](/home/user/data/research/llm-fundamentals/exp_00139/001_return/comparison.html).

**Reconsider a skipped invitation** [F140]. If the first 32
characters look ordinary, check the next 32 against their
own historical loss cutoff. On surprise, pay for the quiet
reader to catch up on all 64. Keep every earlier error.
On 96 fresh episodes this helped four of five missed first
returns and 16 of 16 later ones. Pooled first excess was
+0.01505 bits per character against always mixing, versus
+0.03852 for one check and +0.03469 for the same count of
blind late calls. Only the second check passed all criteria.
It saved 49.82% of mixed CPU forecast time. It also triggered
on 2,976 more ordinary stories, leaving one check faster
and slightly better on average. Use the second check when
first use matters. Both readers still train by competition.
[Inspect the late calls](/home/user/data/research/llm-fundamentals/exp_00140/001_chance/comparison.html#episodes).

**Reopen competition after a commitment** [F141]. Check the
solo reader’s last 32 errors before every eligible prediction.
Catch a paused reader up on all missed targets. Wait 16 solo
predictions after a release. Separate inviting a reader from
handing it control. On 96 artificial joins in each direction,
Error used the new specialist on all 96 changes to Shakespeare
and 73 back to stories. Second [F140] reached 21 and 12.
On unmodified first returns, 103 reopenings followed a correct
specialist and none changed the solo winner. Only Second
passed both seeds. Adding predictive entropy advanced four
first calls and delayed 19 with the calibration alert rate
fixed. The loss threshold also changed. Training still used
both readers.
[See a reversal](/home/user/data/research/llm-fundamentals/exp_00141/001_reopen/comparison.html?e=08&k=3&m=2&t=81#cases).

**Keep some trust in the last winner** [F142]. Give the incumbent
90% when a released challenger rejoins. Keep first invitations
equal and start the release evidence from zero. On [F141] traces
this helped 62 of 96 first returns, tied 34 and passed both
seeds. Against Error, first loss fell 0.00857 bits per character
but loss on switches back to stories rose 0.02134. Second [F140]
still had lower pooled first loss and used fewer forecasts.
The change cannot restore a missed invitation. Confirm on new
streams with measured time.
[Compare individual returns](/home/user/data/research/llm-fundamentals/exp_00142/001_reentry/comparison.html).

**Check again with three forecasts** [F117]. Requiring the
prefix winner to lead both rivals by eight bits saved 29–30%
of cached forecasts but missed the 0.01 loss limit in two of
four cases. Keep mixing when this limit matters.

### Resetting context separately from switching experts

A strange next letter may mean the recent word no longer applies. With frozen count trees, track the joint
probability of each expert and each usable history length from zero to eight characters. Allow context to
reset independently of a change of expert.

Resetting at switches saved 0.219–0.223 bits per character on short visits that could break words [F77].
Moving the cuts to word boundaries reversed the advantage [F79]. Jumps within one text reproduced about
half the original gain [F83]. The independent rule saved about 0.041 over coupled resets on short whole-word
visits, but lost on rapid cross-source cuts through words [F88]. Compare against uninterrupted passages too.

### Selecting one of two distinct outcomes

When a cue asks for one moving object, rank the candidates by similarity to its motion. Compare selecting
one position with averaging both positions. Swap only the cue on the same scene and score both requests.

The right disc ranked first on all 3,072 narrow-angle requests, yet the blended forecast missed every one
[S34]. Selecting the higher score solved every clean request [S35]. A corrupted cue could confidently send
the forecast to the wrong disc. The windows already isolated the objects, so discovery remains a separate task.

### Detecting a change in the input

Compare the frequencies of next letters given each preceding symbol over the last 64 excerpts and the
disjoint earlier history. Calibrate a threshold on familiar input. Wait for 32 consecutive high scores
before acting. Record time from the real switch, including the wait.

Short comparisons were sensitive to where a switch fell [F60] [F61]. A longer comparison caught all 46
shuffled changes and fired early on both texts in document order [F63]. Delaying confirmation or ignoring
the largest changes still left false alarms [F66] [F69].

With 1,024 excerpts of warmup, persistence caught 14/14 changes after 53–92 new excerpts and kept all 14
same-source controls quiet [F71]. These include development cases. The same rule triggered on compatible
stories at excerpt 154 [F75]. Use a change to start checking whether sharing is harmful.

### Switching after consecutive wins

When the same input can require opposite answers, compare forecasts with the observed outcome. Wait for a streak
of lower errors before switching, balancing false alarms against delay.

With bursts of two or three misleading outcomes, requiring four wins instead of two cut errors from 5,554 to 706
letters out of 520,128. Real switches then took 128–208 frames [V273]. When brief reversals changed the board,
one win minimized errors among policies without advance information in all six settings [V282]. A tentative
switch can undo a short false alarm quickly [V278]. *Related*
[V271] · [V272] · [V274] · [V275] · [V276] · [V277]

### Separate thresholds for forecasting and training

Ask each predictor to forecast the last eight visible frames from the preceding 16. Use the lowest error to
choose a forecast, but require a clear improvement before handing a whole training episode to another predictor.

The comparison picked the right specialist on all 1,792 letter histories [V279]. Requiring over 25% less error
raised mean paired letter accuracy at visit ends from 47.04% to 81.45% [V285]. With another task order, switches
fell from 66 to seven without an accuracy gain [V302]. Check each skill during absences as well as on return.
*Related* [V280] · [V281] · [V291]

### Visual lookup by temporal correlations

To avoid running every predictor, summarize correlations between adjacent clips and compare them with each
specialist’s average. Adjust for how widely its examples vary and wait for consistent requests before saving a
new center.

After 24 examples, lookup matched 2,809 of 2,816 decisions from running three predictors [V289]. Accounting for
spread removed 265 errors on new films with established centers [V298]. Starting empty, a 32-request wait gave
seven errors per 42,693 single-world windows [V309]. Accurate selection still left the new rule below its 80%
target [V310]. *Related* [V290] · [V292] · [V306] · [V307] · [V308]

The [attention hypothesis](THALAMUS.md#attention-by-similarity) asks whether a similar comparison can
select a signal within a scene when the same predictor handles every cue.

### Calibrated novelty detection

When a familiar pattern might obey a new rule, check a frozen predictor’s error against familiar examples with
the same history length. Vote over overlapping windows and align both recognition and stored visual features to
the training speed.

On the original schedule, seven votes raised the lowest paired accuracy from 0.43% to 86.20% [V303]. At two
changed speeds the majority flagged every familiar shift as novel [V305]. On one variable-speed recording with
frozen models, alignment cut errors from 13,305 to seven in 42,693 single-world windows [V313]. Use observed
outcomes to decide what to train after forecasting. *Related* [V293] · [V299] · [V300] · [V301] · [V311] · [V312]

### Feedback timing

When a selector works on isolated histories but fails live, include transitions in the score. Reuse identical
predictions and vary how recently the selector received feedback.

World changes touched about 11% of forecasts and accounted for 35% of squared pixel error [V389]. On one recording,
using the latest available feedback instead of feedback eight ticks older cut pixel error by 12.49% with greedy
choice and 12.07% with a switching margin [V390]. *Related* [V388]

### Shuffled assignments

To test whether expert selection matters, shuffle the assigned locations or draw random pairs at regular
intervals. Also remove expert corrections to measure their net benefit.

Experts raised square accuracy at 16 frames from 15.80% to 17.63%, yet shuffling them dropped it to 5.35% [V211].
For whole scenes a random pair every 16 ticks nearly matched the learned router at 15.28% versus 15.09% late in
training [V217]. *Related* [V210] · [V212] · [V213] · [V214] · [V215] · [V216] · [V218]

### Competition with a random challenger

Train two active Transformers every tick. Every 16 ticks, let one idle model forecast without training. Once the
next eight frames arrive, [keep the two with lowest errors](visual-motor-agent/dev/tencontest.py) among the three.

In a million ticks from scratch, four of ten models took 95.93% of updates over the last 180k ticks. Averaging
the final pair's predictions scored 5.48% on letters. In a separate frozen test, all ten predicted observed
frames 17–24 from frames 1–16. Choosing the lowest-error model to predict the future scored 75.08% [V391].

Could [reconstructing a patch in the observed history](MASKED_PREDICTION.md#choosing-a-transformer-by-reconstruction-error)
also identify the best predictor? Compare the two selection rules using the same frozen candidates.

[Back to the problem list](#find-a-tool)

## Allocating training

### Training the best predictor

Let both models [contribute to each forecast](#weighting-forecasts-by-past-errors). Once an excerpt is
complete, update the model with lower total prediction loss. Keep optimizer histories and step counters
separate. Compare with freezing both, always updating the original and assigning updates at random.

Even perfect switching between two returning skills could worsen the saved model [F38]. Reducing its
rate tenfold helped [F39]. On shorter visits the winner matched the source on 98.73% and 99.71% of
updates yet lost to freezing [F40]. Reducing the original model's peak rate too, so both used 0.0001,
saved 0.128 and 0.133 bits per byte over freezing [F41]. Check each skill's loss alongside the assignments.

### Competing children under frozen parents

Start with two specialists [F64]. Give each two independent children with copied
optimizer states. Choose the parent and then the child by prediction error on
the same prefix. Score the child on the untouched continuation. Only the winner
learns after the passage. Test exact copies against opposite small shifts [F101].

Check both children against each other on their own wins, against shuffled choices
with the same counts and against always using the better single child. In both orders
the children learned different spellings even from exact copies. **Check access
separately.** Four directly competing children beat the tree by 0.01771 and 0.01208
bits per character at four candidates each. Removing the parent decision at test
time brought the same Tree children within 0.0025 of Flat. The split time was given.

**Test whether winners follow a skill across switches** [F122].
Measure assignments by source with either orientation of the
two copies. The same natural mix put Shakespeare on opposite
copies across runs. Both pairs kept it after its absence. A
lagged schedule that preserved the number of updates under
a difficulty rule lost 0.120–0.152 bits per character.
See [private paths](#pricing-a-private-path) for costs and controls.

**Give practice to either copy after a detected change** [F115].
Compare both forecasts on the entire observed passage to assign
learning. The [saved copy](#copying-a-learner-under-conflict)
took all but one return update and retained the newer spelling
in its partner. Continuing on one learner still won on ordinary
return loss. Measure that cost against retention separately.
In [F119], even near-perfect separation missed the ordinary
return margin on all four r/s exchanges. Shared practice
can benefit both spellings.

**Invite the other pair on close calls** [F102]. Learn two small character
transition tables from earlier parent choices. Use the lowest quarter of score
gaps on separate calibration prefixes to set a cutoff. Below it let all four
children compete. Otherwise score just the proposed pair. This saved 37% of
prefix forecasts and 17–20% of batch time, keeping loss within 0.0013 bits
per character of always using four. It beat random openings at the same cost.
Full parent detectors took more forecasts than direct competition. The children
were frozen.

**Cross learning and test access** [F107]. Let the winner update
on all 128 targets after scoring the last 96. Over 4,096 mixed
excerpts, Table 25 saved 37% of prefix forecasts and about 21%
of measured sequential training time. It beat opening one passage
late at identical cost by 0.00970 and 0.01129 bits per character
online. On new tests the gap to Free was +0.00258 and +0.00438.
Restoring access to all four yielded −0.00219 and +0.00065.
Both original probes passed while ordinary text stayed in practice.
[Inspect both orders](/home/user/data/research/llm-fundamentals/exp_00107/comparison.html).

**Freeze the choice as well as the tests** [F109]. In 65,536
passages with only new stories H, all four runs passed acquisition
and retention at 256. Every run breached at least one limit by
1,024. At the end, ordinary stories improved while Shakespeare
and the changed spellings suffered. Holding initial winners fixed
still cost 0.70842 and 0.81778 bits per character on exchanged G
under Table training. Reopening the selector can only repair part
of the lost skill. [Explore all four predictors](/home/user/data/research/llm-fundamentals/exp_00109/001_absence/comparison.html).

**Replay the admission decision** [F110]. Keep the four original
children. Invite one more, the later version of the most practiced
child after 64 updates. It beat four updated children on H by
0.00728 and 0.01444 bits per character. In one order it displaced
16/512 original winners on respelled stories. All 16 lost and the
cost rose to 0.03453 against a limit of 0.03. The least-practiced
child trailed on H. All four trained in these archives.
[See who answered](/home/user/data/research/llm-fundamentals/exp_00110/comparison.html).

**Separate who learns from who answers** [F111]. Keep four
originals. After 64 passages let only the busiest copy predict
and learn for 65,472 more stories from H. At test, add this copy
to the eligible originals. H improved by 0.05082 and 0.06862
bits per character over four-way competition. Worst old losses
rose by 0.03896 and 0.03975 even though the originals were fixed.
Every displacement on the worst test hurt in both orders. Choosing
the busiest helped early. By the end the least busy caught up
in one order. The start of H was supplied. [F112] found
adaptive weighting protected both orders at extra inference cost.
[Compare the learners](/home/user/data/research/llm-fundamentals/exp_00111/001_single/comparison.html).

**Reconsider the writer without forcing a switch** [F103]. Score the last
32 observed characters for each eligible writer, then use the winner's longer
context for the next character. Compare a fixed choice, checks every 16 or
every character, shuffled schedules and an average of two forecasts. In free
writing all 100 prompts switched at least nine times. On real continuations
averaging the leading two beat choosing one by 0.03608 bits per character.
The simpler two-child average did at least as well on this sample. Only
three of 100 samples from the primary tree contained an understandable
thought. Give each masked reader one version per prompt. Matched draws across
versions can expose the correct prompt even with its contents hidden.

**Check what a parent contributes** [F104]. Replay the same row assignments.
Compare no link, a projection of each child's own state and a projection of
the frozen parent's state. Tune the single writer's temperature on separate
development text. Calibrating it recovered most of the two-writer advantage.
Removing the trained connection cost 0.11448 bits per character, yet training
with the message saved just 0.00986 over Plain. Replacing all but the last
eight characters of the parent's history left only a 0.00152 penalty.
Most help was inside words. There was no writing gain.

### Skipping wins by an established learner

When a copied learner's parent starts winning again, compare updating it, skipping that step and sending the
update to the runner-up. Keep the prediction rule fixed. In two runs, redirecting updates raised the absent
Shakespeare skill's loss by 0.255 and 0.275. Updating the parent beat freezing it in all three story returns,
though the planned advantage over both controls failed once [F89].

Taking every fourth parent win, counted across visits, saved 377–383 of 1,024 optimizer steps in the first
three cases [F91]. On fresh passages it saved 370–383, but two of three exceeded the allowed 0.01 extra bits
per character. The cost on returning stories alone was 0.0189–0.0229 [F92]. All three learners still made
predictions. Measure runtime separately. An absent parent rarely won and offered almost no savings.

### Disjoint subnetworks

Split the weights into fixed halves. Vary which half learns and which contributes to inference independently.
First use known labels, then let completed prediction errors choose a half.

With labels, using the same half for both operations retained 79.35% ball accuracy after Discs versus zero when
only updates were split [V199]. With trained halves, automatic routing chose correctly on 97.26% of eligible
observations [V200]. *Related* [V197] · [V198]

### Joint warmup and guaranteed practice

When the first winner takes every update, train both halves briefly before competition. Alternatively,
disadvantage frequent winners and guarantee practice for an idle half.

Immediate competition starved one half [V201]. Fatigue alone failed and a joint start separated the roles before
forecasts were reliable [V202]. With 500 shared batches and longer practice, error routing passed all eight
comparisons with labeled routing in a two-seed pilot [V203].

### Local loss weighting

When models excel in different regions, give each model more training weight on patches where it predicts best.
Keep the forecast selector fixed and shuffle the weights across patches as a control.

Giving winning tiles three times the weight raised eight-frame ball accuracy to 25.64% versus 23.45% shuffled and
22.85% uniform [V397]. Training only on winning tiles raised it to 29.80% but cut food accuracy from 20.65% to
5.44% [V398]. Combining forecasts patch by patch gave no reliable gain on its own [V393] [V395]. *Related* [V396]
· [V399]

### Sparse updates after competition

When video windows overlap, let predictors compete on completed forecasts. Update the winner once per decision
and require a clear error reduction before switching who learns.

A group of five pretrained models passed retention and acquisition tests on three recordings by updating every 16
ticks and switching only for an error reduction over 25%. Updating every tick with that margin failed on all
three [V387]. Random assignment of the sparse examples failed on the one recording tested [V384]. Another option
is skipping the next seven overlapping updates after a large training error [V376] [V380]. *Related* [V372] ·
[V373] · [V375] · [V377] · [V378] · [V379] · [V381] · [V382] · [V383] · [V385]

### Pausing updates after a switch

When training windows overlap a change, keep predicting. Resume training after one specialist has won for a full
window, resetting the count whenever the choice changes.

After 48,000 ticks, substitution accuracy reached 88.05% with a 31-tick pause, 80.56% with the same number of
random skips and 77.69% with all updates [V315]. During a 240,000-tick absence, the pause held accuracy at 88.05%
while continuous updates left 0.98% [V317]. The pause slowed early learning [V316]. A delayed switch can still
expose the departing specialist. *Related* [V296] · [V297] · [V304] · [V314]

### Delayed confirmation and rollback

When a switch can go unnoticed, train a working copy and save a snapshot every 32 updates. Confirm it only after
another uninterrupted block, reverting weights, optimizer state and visual keys on a break.

After 19 updates across a switch, delaying confirmation raised substitution accuracy at tick 6,000 from 32.32% to
89.01% [V328]. Delaying key updates also excluded mixed observations on two recordings [V343]. Saving four
updates on each of five 96-tick visits changed mean return accuracy by −0.028 percentage points [V366]. Score
both the working copy and the saved copy. *Related* [V327] · [V333] · [V335] · [V338] · [V344] · [V354] · [V357]

[Back to the problem list](#find-a-tool)

## Capacity and growth

### Pricing a private path

Freeze the original network. Add low-rank updates to its projections and compare with a full copy, a private
embedding and a smaller independent model. Match exposure and compare both initial acquisition and final cost.

Only one tested path met both quality limits. It added 28.5% more weights against a 10% budget [F27].
Changing the embedding missed the story target [F28]. Longer practice widened the small path's gap to the
full copy [F30]. The small standalone model stopped early even after a faster rate cleared its first check
[F31] [F32]. These are acquisition limits at the tested budgets.

When spelling changes, try a tied map of the input and output symbols [F97]. A 729-weight map
learned the i/o exchange by the 128-update check in both orders. At 512, its gap to a full
562,176-weight copy was 0.02539 and 0.07298 bits per character. Only the first cleared 0.03.
Reversing each word left even the best smaller branch at least 0.6785 behind. Both originals stayed
frozen and the training assignment was supplied. The long retention tests were too easy to
distinguish the branches. Measure the first real return separately.

**Lock a stable translation, then adapt the predictor** [F99]. When the largest entry in
each row gave the same permutation at 128, 144 and 160 updates, storing 27 indices cut
held-out loss by 0.0540–0.0569 bits per character versus continued map training on four
swaps. Adding 3,072 private biases and normalization values met the full copy’s quality
limits on all four. Only Full passed on plain stories. The router still paid 0.0354–0.0424
extra on the first 128 characters back in ordinary spelling with the small adapted branch.
Use a short return to measure access even with frozen originals.

**Try sharing practice across two readings** [F117].
Learn the map on a temporary copy, lock at 160 passages and
read moving with and without the map. Continue ordinary updates.
All four related streams recovered i/o. Final loss improved
against F115's two learners by 0.02331–0.03406 on ordinary H and
0.04148–0.05815 on Hio. Duplicating moving without the map cost
0.55345–0.61023 more on final Hio. Raw weights still forgot.
The two readings exchange places on swapped inputs by construction.
Keep two forecasts and budget for the temporary copy and map.
Frozen won during exchange. One run missed the middle gain over
Frozen. No evidence yet for changes beyond a reversible swap.
[See the readings trade places](/home/user/data/research/llm-fundamentals/exp_00117/001_spelling/comparison.html).

**Check what a repair leaves unexplained** [F120]. Fit a map
on 160 passages, then compare the next 256 mapped passages with
256 ordinary ones before discovery. The 0.03 allowance alone
matched adding two standard errors. Both accepted all 48 clean
swaps and caught all 16 partial repairs. Gain alone accepted
all partial cases. With r/s everywhere and one in four passages
also reversed, mapping helped by 1.05974 bits per character but
left 1.32454 extra. Declining it entirely gave up the improvement.
No j/q map was learned. This test supplied the onset and froze
the underlying learner.
[Compare the four checks](/home/user/data/research/llm-fundamentals/exp_00120/001_residual/comparison.html).

**Once two copies exist, give real practice to the better
predictor** [F121]. After mapping r/s, mix 2,048 reversals
among 8,192 passages. Score with the same two-copy mixture.
Update whoever predicted all 128 targets better. Despite
over 3,000 switches, assignments matched the source after
passage 88 or 167. Neither reversal specialist received an
update on 4,096 regular returns. Reversal loss held to five
decimals. Training the second copy when the first did poorly
also caught every reversal. It beat lagging those decisions
but sent 27–28 difficult regular passages to the second copy
on return, losing 0.119–0.155 bits per character. One copy
lost 1.18–1.26. The split was supplied and the changes large.
[See the assignments](/home/user/data/research/llm-fundamentals/exp_00121/001_teach/comparison.html).

**Look for a role even when its identity changes** [F122].
On ordinary interleaved Shakespeare and stories, the winning
reader for 2,046/2,048 Shakespeare updates was the second copy
in SG and the first in GS. Over 3,100 switches per run. On
4,096 more stories the Shakespeare cost rose by 0.00019 and
0.00002 against 0.27610 and 0.29917 with one learner. Both
competition and a threshold for difficulty came within 0.03
of using source labels on live and final scores. One learner
was 0.010–0.011 better on final stories than Winner and made
half as many predictions. Both styles had appeared in earlier
practice. We supplied the opportunity to branch.
[Watch the copies exchange roles](/home/user/data/research/llm-fundamentals/exp_00122/001_natural/comparison.html).

**Separate slow learning from forgetting** [F124]. Reuse
Full's own allocation after each forecast and train only
private weights, sharing frozen storage. All seven groups
held their gains. The largest rise on Shakespeare during
return was 0.00135. Feedforward came closest with 22% fewer
inference weights, passing SG and missing GS by 0.007 on
live Shakespeare. The first block beat the last at the same
size. Every pair still forecast twice. Assignments required
the earlier Full experiment and could change if chosen locally.
[Compare all seven private groups](/home/user/data/research/llm-fundamentals/exp_00124/001_private/comparison.html).

**Count roles after allowing a swap** [F126]. Let each smaller
pair award its own updates. Private feedforward layers plus
positions, character embedding and final normalization passed
both orders at 17.6% fewer inference weights and 29.4% less
weight and moment storage than Full. In SG this pair differed
on 12,195 of 12,288 assignments, only 93 after swapping names.
Adding first or last attention to Feedforward also passed.
Feedforward alone, adding just norms and using the first two
blocks all missed live Shakespeare in GS. The pair was available
from the start. Two forecasts per target and a narrow margin.
[Inspect each private layer](/home/user/data/research/llm-fundamentals/exp_00126/001_choose/comparison.html).

**Back up just the private weights** [F129]. While the
whole learner changes, copy feedforward layers, embeddings,
final normalization and their optimizer state every 64
passages. When F125 signals, share and freeze the current
remaining weights. The smaller pair passed on six abrupt
mixtures, saving 17.6% while waiting and 29.4% in training
after the split. Count the live cost. On Shakespeare this
cost up to 0.02899 extra bits per character against the full
pair, almost the 0.03 limit. Feedforward plus last attention
also passed. Both still need two forecasts after splitting.
[Inspect the stored subsets](/home/user/data/research/llm-fundamentals/exp_00129/001_split/comparison.html).

**Test partial copies on unfamiliar material** [F134].
Use the same gradual first exposure and two-hit alarm
as [F132]. With attention frozen and shared after the
split, the backup received 2,036 Shakespeare updates on
one seed and 14 on the other. Both passed and both
finished ahead of the full pair on both test sets. Keeping
the feedforward layers and final attention private also
passed. Prefer the smaller Interface on this schedule.
It saves 29.4% of post-split storage for weights and
moments, with the same number of live predictions.
One order, two starts, no test of later styles.
[Compare roles by seed](/home/user/data/research/llm-fundamentals/exp_00134/001_partial/comparison.html).

### Starting a second learner from a moving average

While one model learns, keep an exponential average of its weights. At the first confirmed input change,
give that average its own optimizer. Keep the original optimizer, slow both learners and let them
[compete for updates](#training-the-best-predictor). Compare the average with its own earlier score as well
as with the live model. It can already be better before the switch.

- **Pretrained start.** Early detection still left a damaged snapshot [F35]. A 32-update half-life protected
  it [F36]. Replacing the spare at every change discarded a needed skill [F37]. The pair could specialize
  [F45] and kept the first skill through 6,656 updates away [F53].
- **Random start.** The original slow schedule failed even with the switch supplied [F55]. Learning faster
  initially helped one order [F58]. With a letter-transition detector, a 0.001 opening rate and 0.0001
  after splitting, competition saved 0.077–0.102 bits per character over one learner on returns across two
  shuffled starts and both orders [F64] [F67].
- **Document order.** The detector took 75 or 83 new excerpts. Increasing the half-life from 32 to 128
  updates reduced the worst drift of the average itself from 0.12231 to 0.01517 bits per character by then.
  Waiting until 128 excerpts left three of four slower-average tests above 0.03 [F86]. Retention before
  the first return improved [F72] [F78] and held with new initial weights on the same documents [F84].

### Checking whether sharing is harmful

Compare a related new source with a conflicting version of the same material. After learning Shakespeare
and GPT-4 TinyStories, two learners absorbed 6,144 GPT-3.5 story excerpts with at most 0.0075 extra bits
per character on earlier tests in the first two runs [F68]. Exchanging **a** and **e** sent nearly all
updates to the same story specialist, yet older story loss rose by 0.496 and 0.400 within 512 excerpts [F74].

A single spike in the best predictor's error also occurred on familiar Shakespeare [F80]. Four consecutive
high readings caught the a/e change, but only 2/10 other damaging changes at the 0.03 cutoff [F87].
Per-learner thresholds still missed both i/o cases [F90]. Accumulating smaller surprises caught one at
eight excerpts. The other order had already triggered on a familiar return [F93]. Keep the full detector
history when testing false alarms. Check older skills directly or try a [generated test](#self-generated-retention-tests).

### Copying a learner under conflict

At a warning, copy the learner with the lowest total error on the last four excerpts, including its optimizer
state. Split its forecast weight between parent and copy. Let all three predict and give exact ties to the
copy during training. In one development case, choosing by four excerpts instead of the last changed the
copy's share from 8 to 498 of 512 updates [F81] [F82].

| After 512 excerpts with a/e exchanged, four starts | Worst increase on four old tests, bits per character | Updates to the new copy |
|---|---:|---:|
| Keep two learners | 0.336–0.496 | — |
| Copy after five or six excerpts | 0.0013–0.0043 | 498–505 |

The copy took the parent's place along the learning trajectory. Counting them together reproduced the
two-model assignments and evolving weights at 512. The original remained available to forecast [F85].
This cost 50% more parameters and forecasts. The second start did not distinguish the two parent selection
rules. The alarm carried its history, while forecast weights started evenly on entry to the third stream.
[Watch the same decisions side by side](/home/user/data/research/branch-playback-v1.html).

**Save early, decide later** [F96]. Starting a temporary backup after 16 excerpts held old costs
below 0.007 across four spelling conflicts. Starting after 80 left costs of 0.04661–0.15536.
At the later fork the parent itself had already drifted. The surprise gate caught both a/e changes
and missed both i/o changes. The decision at 128 kept excess capacity on plain stories.

**Separate deciding from discarding** [F98]. At 32 updates the copy’s recent advantage
recognized both i/o conflicts with 28 changed excerpts and missed both with eight. Another
trial recovered both misses. Adding a generated exam lost both conflicts in the reverse order.
A dormant backup that started voting at 112 protected all four without losing updates. It
used extra storage even on plain stories. Measure short returns separately from long tests
and compare removing the backup with filling its slot with the moving copy.

**Use frozen predictors to notice a change** [F113]. Keep one
moving learner and count the original that wins each 32-character
prefix. Keep a recent backup when an original wins at least 24
of the last 32 passages after fewer than 64 of the preceding 256.
This fired 24–27 passages after all four exchanges and stayed
silent on both unchanged streams. Against no backup it saved
0.41709–0.46273 bits per character on ordinary H. A periodic
comparison saved the same snapshots. Saving just at detection
came within 0.03. Two older tests exceeded the limit and writing
to the same learner on return lost 0.53198–0.59906 on Hio.
The originals had seen this spelling change on other text.
[Watch both transitions](/home/user/data/research/llm-fundamentals/exp_00113/001_return/comparison.html).

**Let the saved copy resume practice on its own wins** [F115].
Predict each passage with both learners. Only after observing it,
update the one with lower full-passage loss, with its own moments
and clock. Keep the deployed mixture the same. Moving trained
on every changed passage after activation. Saved took 64,367
of 64,368 returning passages. The changed spelling lost at most
0.00027 bits per character. Training saved beat skipping by
0.03003–0.03872 on ordinary returns. Always training moving was
another 0.03006–0.03741 better there but lost 0.51029–0.55537
on the changed spelling. Test whether a smaller private change
preserves shared learning.
[Inspect the training choices](/home/user/data/research/llm-fundamentals/exp_00115/001_wake/comparison.html).

**Check both identity and loss of the winner** [F118]. With
the same frozen forecasts, compare mean winning prefix loss on
the latest 32 passages with the preceding 256. A rise exceeding
0.9375 times the earlier sample standard deviation caught all
32 unfamiliar r/s exchanges. The change in who won missed all.
On familiar i/o exchanges those results reversed. Accepting
either signal detected 96/96 changes including word reversals
within 32 passages. Both unchanged streams stayed quiet. These
are overlapping positions on one stream. The r/s return gave
neither signal. No learner or retention test was involved.
[Inspect all crossing windows](/home/user/data/research/llm-fundamentals/exp_00118/001_frozen/comparison.html).

**Compare progress with a recent copy** [F119]. After
every 64 passages check whether the moving reader beat the
last snapshot by 0.03 bits per character on the final 32.
All eight spelling changes triggered after 12–76 passages.
Giving each update to the better predictor kept the new
spelling within 0.00036 through return. Word reversal passed.
After r/s the final ordinary loss exceeded the always-trained
control by 0.03260–0.04148. Even nearly perfect division of
work can give up useful transfer. Much older skills suffered.
A separate readout inviting a frozen original bounds its cost
but adds storage and forecasts. F123 missed every mixed arrival.
[Compare both spellings](/home/user/data/research/llm-fundamentals/exp_00119/001_progress/comparison.html).

**Separate the clock for checking from the clock for copying** [F123].
A story learner saved a temporary copy every 64 passages.
Comparing recent loss to earlier loss at those boundaries
caught both Early mixtures with Shakespeare after 44 passages.
Both saved 12.5% of live target forecasts versus a permanent
pair and passed the 0.03 margin. Starting the same mixture
32 passages later yielded two misses. Comparing against the
copy's own predictions missed all four and cost 50% more
forecasts than Single. No false alarm in two plain controls.
The learner had different practice at the two onsets.
[Inspect the alarms](/home/user/data/research/llm-fundamentals/exp_00123/001_notice/comparison.html).

**Reuse each loss as it arrives** [F125]. Keep snapshots
every 64 passages, but check every passage from 288 onward.
If the mean of the last 32 exceeds the preceding 256 by
more than 15/16 of their sample standard deviation, activate
the backup for the next passage. Both F123 misses recovered.
Across two prior orders and three abrupt mixtures, all six
passed after 17–23 passages. Shakespeare loss rose at most
0.00137 during return versus 0.286–0.325 with Single.
Saved 12.43–12.52% of target forecasts versus Permanent.
Still reserves two sets of weights and moments. No alerts
on the four story controls. Overlapping windows, one seed,
previously familiar styles and one reordered mix.
[Replay each check](/home/user/data/research/llm-fundamentals/exp_00125/001_rolling/comparison.html).

**Vary spacing at fixed exposure** [F127]. Reorder F125 Fresh
from 32 to 480 Shakespeare passages per successive 1,024,
keeping within-source order. Only three arrive by passage
128. Neither rolling mean ever triggered. At passage 275
the recent losses already exceeded those that triggered
Fresh, but the older mean and spread rose too. On return
Shakespeare loss rose by 0.398–0.400, exactly as with Single.
The permanent pair lost at most 0.00332. One shared schedule.
[Inspect the moving reference](/home/user/data/research/llm-fundamentals/exp_00127/001_gradual/comparison.html).

**Check first acquisition separately** [F128]. Train only on
32,768 ordinary stories from two fresh starts. The same Fresh
mixture triggered the rolling split at passage 18 for both.
Shakespeare loss fell by over 0.71 by mix end. During return
it rose 0.01252 and fell 0.00280 versus increases of 0.31448
and 0.31505 alone. Stories cost 0.0090–0.0131 more. Checking
every 64 also passed at this phase. Both runs used the same
material in the same order. No Shakespeare training before
the mix. This does not isolate familiarity from prior history.
[Watch the first encounter](/home/user/data/research/llm-fundamentals/exp_00128/001_first/comparison.html).

**Count repeated difficult passages** [F130]. Ask whether
the losses on both the first 32 and last 96 targets exceed
their respective prior 256-passage means by three sample
standard deviations. Require two such passages within 128.
Using the existing pre-update losses caught all eight abrupt
and gradual changes after 5–32 passages. Six matched story
streams stayed quiet. One hit triggered early on every stream.
Four suffix hits triggered on four controls. This selected
a timing rule on shared trajectories. No learning after
promotion tested here.
[Locate the rare passages](/home/user/data/research/llm-fundamentals/exp_00130/001_rare/comparison.html).

**Let the new copy specialize either way** [F131]. Activate
the last 64-passage backup after the second difficult example.
On both gradual streams the saved copy was just four updates
behind. It took 2,037 and 2,022 Shakespeare updates out of
2,048. Loss rose at most 0.00072 through return versus about
0.40 alone. Both gradual, six abrupt and two story-only starts
passed, saving 12.42–12.52% of live forecasts versus a permanent
pair. The detector was selected on the first eight. The new
starts used the same abrupt texts. Two sets of weights and
moments still needed. The split was permanent.
[Follow the winner](/home/user/data/research/llm-fundamentals/exp_00131/001_twice/comparison.html).

**Check whether the backup can acquire a new skill** [F132].
Start with only story experience. Both learners activated a
backup on the 32nd passage of the gradual mixture. Each backup
had encountered Shakespeare just once. It received 1,998 or
2,021 of the 2,048 Shakespeare updates and only 8 or 11 of
4,124 updates on return to stories. Shakespeare loss rose
at most 0.01846 bits per character versus over 0.40 alone.
Stories cost up to 0.01537 extra. The order was used to
select the detector on other models. Two starts, one order.
[Follow the first encounter](/home/user/data/research/llm-fundamentals/exp_00132/001_first_gradual/comparison.html).

**Vary spacing and ordinary material together** [F133].
Use disjoint sets of 16,384 stories. Replace 2,048 with
Shakespeare at increasingly frequent random positions
in a paired stream. Twice caught eight of twelve by 128
and all by the seventh Shakespeare example. None of the
twelve ordinary streams fired. Rolling missed every deadline
and alerted on one control. One trial had just one arrival by
128. In another, an ordinary passage and a Shakespeare one
combined to trigger. Failed the timing criterion. Two starts,
a shared literary corpus and no actual promotion here.
[Inspect the twelve trials](/home/user/data/research/llm-fundamentals/exp_00133/001_quiet/comparison.html).

**Measure retention separately from the alarm deadline**
[F135]. Activate the backup on all twelve [F133] schedules.
Only eight met the full test. All twelve met all quality
and cost criteria, including the four late splits. Through
4,124 stories Shakespeare loss rose by 0.00854 on average
versus 0.39958 alone and 0.00796 with two from the start.
The backup took Shakespeare five times, the current reader
seven. The Shakespeare specialist received just 5–15 story
updates on return. Leaving it out of the final Shakespeare
forecast would cost an extra 0.669–0.724 bits per character.
Count both forecasts after promotion. Final story loss
rose by 0.01342–0.02701 versus Single. Only two starts,
one literary corpus and no third style or deletion.
[Compare all twelve splits](/home/user/data/research/llm-fundamentals/exp_00135/001_arrivals/comparison.html).

**Track later interruptions** [F100]. Check the dormant backup on eight characters
out of 32. Let it vote for the next 32 if it beat the moving pair by more than 0.03
bits per character. This used 41.53% of backup forecasts on the incoming stream.
It beat fixed 50% voting on i/o returns but both missed all four return margins.
On those matched passages, 0.02878 of the 0.06014 gap to continuous voting accumulated
before activation and 0.02809 while inactive again. [Inspect the votes](/home/user/data/research/llm-fundamentals/exp_00100/comparison.html).

**Charge for staying active** [F105]. Waiting for two failed checks cut interruptions
from 226 to 32 among the same 499 returning visits with a vote. The mean spelling
gap fell from 0.06014 to 0.03353 bits per character. Stream usage rose to 53.99%.
Only 2/12 cases passed both limits. Check the initial delay separately. It still
cost 0.02878 on these same passages.

**Match the return budget too** [F106]. With two paid blocks of eight
characters in every 32, the router advanced a check when pair loss on
the last eight exceeded the preceding 128 by more than 0.03. This cut
the mean wait from 24.80 to 20.81 characters on spelling returns. Loss
was 2.18359 versus 2.18228 with fixed checks, 2.18615 with a lagged signal
and 2.16236 with unconditional periodic votes. Every schedule passed 8/12.
After the first vote, being ready without a paid slot accounted for 0.10160
of the 0.13732 gap to continuous voting with recent errors.
[Inspect the paid slots](/home/user/data/research/llm-fundamentals/exp_00106/comparison.html).

**Measure the room for better timing** [F108]. When every paid
block voted, Clock still led Recent by 0.00315 bits per character
on spelling returns. All six schedules passed 8/12 cases. Search
the 1,296 legal schedules using the actual answers as a diagnostic.
With Recent's end states, the best common schedule still trailed
continuous access by 0.10169. Picking separately on each visit
cut the mean gap to 0.02277. This requires future information.
The comparison is specific to the same filter, seed and 32 passages.
[Explore votes and bounds](/home/user/data/research/llm-fundamentals/exp_00108/comparison.html).

### Refusing poor matches and reserving a spare

When no stored pattern fits, predict but skip training. Send persistent unfamiliar examples to a spare and leave
room for variation beyond the first overlapping windows.

Refusal preserved 88.05% letter accuracy but left paddle localization at 1.86% [V320]. Adding a spare preserved
the letter score and reached 73.34% on the paddle, with zero hits on 1,005 ball forecasts [V321]. A threshold set
by overlapping examples stopped another spare after 32 updates [V324], and a small tolerance restored learning
[V325]. *Related* [V318] · [V319] · [V322] · [V323]

### Consistency checks before allocating capacity

Reserve the last slot until 32 rejected inputs cluster at least as tightly as a familiar group, measured by
averaging unit vectors and taking the length of the result. For motion, compare the largest one-frame jump with
the average eight-frame change over two consecutive blocks.

After 4,096 shuffled ticks and 6,000 on a new rule, checking agreement raised paired letter accuracy from 5.92%
to 85.94% [V350]. The letter test blocked all 187 chances to allocate a motion specialist [V352]. The two-block
check rejected shuffled frames and clips [V359], though even a relaxed version waited 683 ticks after a shuffled
movie [V362]. *Related* [V347] · [V348] · [V351] · [V353] · [V355] · [V356] · [V358] · [V360] · [V361]

### Recruiting spare predictors

When a new task appears, track who actually gets updates and test each model alone. For pretrained spares, try
redirecting unusually high errors and lowering the switching threshold for a model with no assignments.

With known episode starts, pretrained spares handled all 480 motion episodes while letter specialists kept 87.06%
and 88.32% accuracy on one stream [V386]. A randomly initialized newcomer in a separate competition stayed at
0.60% on balls after a million ticks [V402]. *Related* [V204] · [V205] · [V367] · [V368] · [V369] · [V370] ·
[V371] · [V374] · [V400] · [V401]

### Separate visual keys for shared weights

When two familiar tasks can use the same weights, keep a separate visual center for each and map both to one
predictor. If a specialist matches poorly at prediction time, fall back to the familiar predictor.

Separate centers restored motion training on all 12 visits [V329]. With weights unchanged, fallback gained 3.44
to 7.36 percentage points in mean paired letter accuracy across three schedules [V334]. Moving both skills to a
frozen reference freed a trainable slot but stopped further learning for those skills [V337]. Synthetic rehearsal
partly protected motion when its updates were blocked [V331]. *Related* [V326] · [V330] · [V332] · [V336]

### Private parameter vectors and a limited optimizer cache

When full model copies are too costly, share the Transformer matrices and train a private set of one-dimensional
parameters per specialist. Keep the learned vectors when evicting optimizer histories, and spend the saved space
on new specialists.

With guarded assignments, 15,808 private values per specialist and ten times the learning rate, mean paired
accuracy was 86.42% versus 86.43% for three full models. Without the guard, one misrouted episode cut D accuracy
from 89.66% to 8.64% [V295]. Trading one AdamW history for a new specialist raised paired accuracy on two
related rules from 5.32% to 88.24% at 6,000 ticks [V363]. With one saved history the seven-world model passed all
130 checks [V364]. Retune the learning rate when changing the writable subset [V294]. *Related* [V287] · [V339] ·
[V340] · [V341]

### Learning rate and optimizer state on restart

When copying a related specialist or resuming one without its optimizer history, test its step counter, moving
averages and learning rate separately. Compare storage policies with the same rate schedule.

Copying weights and the AdamW step counter with zeroed averages scored 80.80% on paired letters at tick 250
versus 26.41% for weights alone, but all four variants tied by tick 6,000 [V346]. Across 12 visits, using a
quarter of the usual rate more often raised mean paddle accuracy at exit by 3.46 points. At matched rates, saving
five histories versus one changed it by −0.29 points [V365]. *Related* [V342] · [V345] · [V349]

### Identity blocks and separate learning rates

To add capacity without changing the starting function, insert residual blocks with zero output projections.
Verify identical forecasts, then vary the rate on inherited weights and include a small model at the same reduced
rate.

With or without doubled depth, both models passed 80% at update 12 and first tested below it at update 16 [V414].
Slowing the inherited weights helped [V415].
The smaller slow control also kept cursor play and learned Discs, yet missed every Breakout ball [V416].

### Width and practice sweeps

To find a minimum useful size, hold board, vision and teaching stream fixed. Test several widths beyond the first
point where a small model seems unable to learn.

Width 24 went from zero first clicks at 100k demonstrations to 179/180 at one million [V417] [V418]. More
capacity and practice on routes without detours still left a larger student unable to take tested straight-line
detours [V435].

[Back to the problem list](#find-a-tool)

## Learning during play

[Cursor game](visual-motor-agent/notes/cursor-game.md)

### Action rendering and confirmation

Make commands easy to read. Replace letters with five command squares, execute the brightest and compare learning
from the raw prediction with learning from a redrawn confirmation on a real board.

Squares delayed failure after a world switch [V410] [V411]. During self-play, redrawing delayed collapse [V419].
A tenfold rate reduction from a still-working checkpoint preserved empty-board play for another 100k decisions
[V420] [V421].

### Frozen player versus live learner

To detect collapse during self-play, compare the same starting checkpoint with updates on and off. Track distinct
actions, performance on fixed boards and prediction error on the boards actually encountered.

In 12,000 decisions the frozen maze player clicked 718 targets. The learner clicked 172 and chose Up for the last
9,067 decisions [V463]. A moving teacher brought live clicks to 746 [V464].

### Visit penalties and controlled obstacles

When an agent repeats a failed move, penalize known destinations by a decaying count of visits. Remove the help
for evaluation. Include harmless obstacles in demonstrations to test distraction separately from detour learning.

With help, success rose from 0.23% to 34.2% of resolved attempts, yet the explorer solved only 1/360 obstacle
tests alone [V422]. With visible obstacles in demonstrations, the later explorer solved 114/360 alone [V423].

### Temperature and repeat-triggered exploration

When greedy actions trap the agent, sample among command scores. Compare sampling continuously, on repeated
boards and during evaluation alone. Track both finishes and shortest routes.

Early gains faded in continued learning [V426] [V427]. On 12,000 matched frozen maze trials, temperature 0.05
finished 10,038 versus 9,805 greedy, but lost shortest finishes on the reserved half [V449]. *Related* [V434]

### Moving teacher for continual learning

Keep a second copy that slowly follows the student’s weights. Penalize disagreement on current observations while
letting the student choose every move. Compare with a fixed teacher and with no teacher [V429].

After 500k demonstrations and 500k decisions, the student with a gradually introduced penalty retained 176/180
two-target games versus 3 without a teacher [V432]. It solved all 72 horizontal detours and zero vertical ones.
Moving a wall one cell changed the result sharply [V433]. *Related* [V430] · [V431]

The proposed [third, slower copy](MASKED_PREDICTION.md#a-student-and-two-teachers) tests whether
information lost by the first teacher can still reach the student.

### Live exploration versus simulator queries

When successful play rarely encounters failures, try random directions in the live game or request their true
outcomes on a copy. Keep a fixed test of actions the current policy avoids.

Both student and teacher kept navigating while losing collision accuracy [V465]. At 60k, the student predicted
200/387 wall outcomes with greedy play, 311 with 5% random moves and 306 with 10% queries on copies [V466]
[V468]. *Related* [V467]

[Back to the problem list](#find-a-tool)

## Actions and consequences

### Command conditioning

When future camera movements are known, add the ordered motion commands to each corresponding block of video
tokens. Test opposite plans on identical histories and score each object.

With scripted movements, commands raised food accuracy eight frames ahead from 8.4% to 38.9% [V169]. On Breakout
the model with commands reached 92.2% on paddles and just 2.63% on balls [V179].

### Moving histories and feedback horizons

Forecast actions from a moving history and compare with the same board held still. Score the first move, whole
board, command sequence and game played with fresh observations separately.

With history the 100k player clicked 145/180 clear routes versus 74 from still starts [V445]. After maze
practice, 43/288 eight-move forecasts stayed optimal, while 228/288 games ended in a click with feedback [V448].
*Related* [V436] · [V447]

### Command and result pairs

To ask what a different action would do, show the command over the old board, then the same command over the
result. Insert each possible command at the same point. For random wall attempts, supervise the result and
exclude the command from imitation.

With its own choices the player imagined four correct outcomes on 219/288 mazes, but only 27/288 starts passed
all five interventions [V452]. More practice raised correct internal wall predictions from 49 to 363 of 387. The
player could still push repeatedly into a known wall [V453].

### Scripted versus self-chosen paths

To measure how far a dream stays reliable, give models the same scripted actions and count entire paths that stay
exact. Repeat with their own actions. Include blocked as well as legal moves.

One teacher could reach the goal in imagination on all 288 open mazes. On identical random directions, exact
32-step runs fell from 214 at 12k decisions to 132 at 60k [V469]. *Related* [V454]

[Back to the problem list](#find-a-tool)

## Planning with imagined outcomes

[Dynamics](visual-motor-agent/dev/navlatent.py) · [Cost model](visual-motor-agent/dev/navvalue.py) · [Search](visual-motor-agent/dev/navplan.py)

### Vetoes and branch scoring

To filter unsafe proposals, simulate the preferred move, all alternatives or several steps from each. Rank by
predicted movement or a learned score. Count stalls, unsuccessful clicks and shortest finishes alongside solves.

Checking all five removed blocked actions yet left three timeouts [V460]. Longer hand-scored branches lost solves
[V461]. A learned four-step score restored four solves but made 92 unsuccessful clicks [V462]. *Related* [V459]

### Dream reliability and lessons

Before using imagined paths as labels, test the teacher on its preferred routes and on supplied alternatives from
mid-game histories. Screen paths for readable states. Teach the first move and audit whether it improves on the
student.

Five accepted arrivals were false in [V470]. In [V471], all 714 selected lessons reached the target, yet the
student already chose an optimal first move on 712. It gained six shortest finishes and lost 18 correct wall
forecasts.

### Action-conditioned latent dynamics

For longer imagination, encode the board once. A residual convolutional model takes the current code and a
direction and predicts a change in the code. Feed the next code back directly.

The model kept 860/864 scripted 32-move paths exact [V473]. Walls stayed fixed and the test omitted clicks,
resets and choosing actions.

### Moving targets for latent prediction

To adapt the representation to movement, train the encoder's last projection with the dynamics model. Use a
second projection to encode future states without gradients. After each update, move it 0.5% toward the live
weights. This is the JEPA-inspired variant tested in [V476].

The same number of scripted paths stayed exact. After fitting a new cost head, search gained ten solves overall.
The comparison changed both the trainable projection and how the targets were generated, so it cannot isolate
the effect of averaging the weights [V476].

For spatial masking, compare [pixel and feature targets](MASKED_PREDICTION.md#pixels-representations-and-sorting).
Check separately whether similar patches end up near each other in the learned representation.

### Learned cost to go

To rank partial paths, train a head on shortest remaining distances supplied by a solver. Test it first on real
legal successors so transition errors cannot explain bad rankings.

Optimal choices rose from 55.7% with visual code distance and 67.3% with Manhattan distance [V472] to 89.0% with
the learned score [V474]. This comparison supplied correct next states and legal moves.

### Receding-horizon search

Score all 256 four-move sequences. Prefer an early predicted arrival, otherwise minimize estimated remaining
cost. Execute one move and replan from the real board. Audit predicted arrivals afterward in the simulator.

With Click supplied, four moves solved 83/288 versus 66 for one. Every timeout repeated a state [V475]. Updating
the last visual projection and refitting the cost head raised solves to 93 in one run, gaining 46 and losing 36
on matched starts [V476].

[Back to the problem list](#find-a-tool)

## Changing the controls

### Context-dependent command adapter

When the controls change but movement physics stays fixed, keep the movement predictor frozen. Let five lamps
adjust a four-by-four identity mapping from attempted directions to effects. Train only the 80 adjustment
weights.

Training the whole movement predictor erased the old horizontal mapping even with frozen vision [V477]. The
adapter kept both mappings on 14,015/14,032 conflicts with the original lamp design [V478]. Equal brightness
exposed a shortcut [V479].

### Matched cues and centering

To check whether the model uses the lamp pattern, match total brightness across modes. Subtract each board’s mean
lamp level in the adapter only. Test both conflicting rules on the same board and track winning margins.

Joint accuracy rose from zero [V479] to 99.81% [V480], yet navigation solved just 45/288 original and 34/288
reversed mazes. After a second reversal the adapter got both outcomes right on 28,082/28,118 conflicts without
replay [V481]. The older rule’s margins shrank after this one switch.

[Back to the problem list](#find-a-tool)

## Research priorities

The [reusable predictors plan](REUSABLE_PREDICTORS.md) sets the order and describes how to judge each test.

1. [Temporary branching](REUSABLE_PREDICTORS.md#1-temporary-branching) combines [copying](#copying-a-learner-under-conflict)
   with [self-generated examinations](#self-generated-retention-tests).
   A rarely updated specialist still knew Shakespeare after 4,124 stories [F135].
   Both rules that passed on frozen probes [F136] [F137] [F138] lost too much
   on the first live return on one seed [F139]. A second check passed on fresh
   episodes but raised average loss versus one check [F140]. Reopening helped
   mid-passage changes but interrupted correct winners [F141]. Giving the
   current winner 90% only on reentry passed a replay [F142]. Check fresh
   first returns, actual latency and genuine changes in both directions.
   Clock led at half access even with all paid votes. Test a longer budget window
   [F82] [F85] [F87] [F94] [F95] [F96] [F98] [F100] [F105] [F106] [F108].
   For [competing descendants](#competing-children-under-frozen-parents), measure what
   restricting access costs before growing deeper [F101]. Conditional
   competition passed on mixed practice [F102] [F107] and failed on long absences [F109]. The Shakespeare
   [parent message test is paused](DECISIONS.md#pause-shakespeare-parent-messages) [F103] [F104].
2. [Smallest necessary branch](REUSABLE_PREDICTORS.md#2-smallest-necessary-branch) compares an interface,
   private vectors, a layer and a whole predictor on the same conflicts [V481] [V295] [F27] [F97] [F99].
   Sharing frozen attention saved 29.4% of weight and optimizer storage after splitting
   on one schedule [F134]. Check the same tradeoff across the twelve schedules in [F135].
3. [Learned connections](REUSABLE_PREDICTORS.md#3-learned-connections) combine the [rotating challenger](#slow-votes-and-fast-warnings)
   and [background comparison](#rejecting-links-explained-by-shared-activity). At 25% discovery noise
   this rescued useful inputs and improved prediction [C31] [S33] [C32] [C34] [C61].
   The gain persisted without clean practice [C63]. Rechecking displaced leaders
   helped on average but caused more exits [C64]. Different groupings can tie on function
   and cost [C86]. When several inputs change together, agreement between readers
   can identify useful lessons for a shared cell [C87].
4. [Recursive composition](REUSABLE_PREDICTORS.md#4-recursive-composition) tests whether learned operations
   can solve unfamiliar combinations while their weights stay frozen [C6] [C7] [C33]. Selection passed with either
   candidate first [C35]. Discovery passed under balanced and random sampling [C36] [C37].
   Separate late admission [C38] from losing the vote while still stored [C60].
   Waiting to become eligible delayed useful discoveries [C62]. The grouping controls [C39] [C40] [C41]
   led to faster discovery with learned cuts [C42]. Hiding the fixed count [C43] and
   varying it at matched lengths [C44] preserved standard transfer. Matching move totals
   [C45] confirmed sensitivity to order. Groupings can differ and still produce the same
   effect [C46]. When two readings are legal, order can help [C47]. Estimates
   of cue reliability transferred inconsistently [C48]. Selecting disagreements
   helped at fixed feedback [C49] and beat balanced practice with full
   access [C50]. Swapping questions raised mean error for both pairs
   on the full pool [C51]. The average advantage held across fresh
   pairs [C52]. Sharing 56 choices saved requests but raised mean
   full-pool error [C53]. With learning cells, timing effects were
   mixed and random practice beat disagreement [C54]. Periodic
   exploration beat warmup [C55]. Changed votes explained most
   losses on one pattern [C56]. A frequency correction helped
   Brier but sometimes cost correct choices [C57]. Using it to
   guide selection hurt early Brier on fresh streams [C58].
   Random caught up even after turning guidance off [C59].
   Keep Random as the long stationary reference. Frozen detectors helped with 32 examples
   and lost their lead by 64 [C109]. Test whether choosing questions from a short history
   still helps on unfamiliar layouts [C110] [C111] [C112].

### Other open questions

**Which parent updates can we skip?** Spend the [one-in-four budget](#skipping-wins-by-an-established-learner)
on wins where the parent's error is unusually high for that learner [F89] [F91] [F92]. Compare with periodic
and random timing. Measure elapsed time, loss before each update by source and the absent skill before it
returns. Reject savings that come at the expense of the returning skill.

Use this space for ideas before choosing an experiment. A useful proposal names a failure, links the tools to combine
and identifies the smallest comparison that would change our minds.

| Problem or observation | Tools to combine or missing capability | Simplest control | What result would change the decision? |
|---|---|---|---|
| [Can a learned fingerprint survive a change of winners?](CORTICAL_COLUMNS.md#the-missing-test) | Local competition, recovery after use and a readout of the group | Hold input and learned weights fixed. Compare with fatigue disabled. | Rested alternatives take over without losing accuracy, and the original winners return more often after rest. |
| [Does timing teach the sorter which inputs belong together?](THALAMUS.md#swap-the-partners) | Activity histories, learned neighborhoods and delayed feedback | Change which channels fire together while preserving firing rates. Compare with an unchanged pairing. | New partners become neighbors, untouched pairs stay stable and the change persists when inputs are probed separately. |
| [Can an expectation help with weak evidence and yield to strong evidence?](IMAGERY.md#one-scene-with-different-expectations) | Separate word and vision inputs, a learned state and a visual readout | Hold the image fixed. Change the cue and interrupt feedback to vision. | A matching cue helps with obscured objects, a clear contradiction overrides it, and the effect can be traced to a specific pathway. |
| [What does reward add to local competition?](LOCAL_LEARNING.md#same-inputs-opposite-rewards) | Local competition, recent activity at each connection and delayed food signals | Give two copies the same cues and actions with opposite rewarded choices. Shuffle the reward timing in a control. | The two copies learn opposite choices on new examples and lose that advantage when rewards are shuffled. |
| [Can three models teach one another to hear, speak and answer?](COMMUNICATION.md#three-transformers-and-a-spoken-answer) | Parallel training, a small spoken vocabulary and peer distillation | Give the same examples and updates without peer teaching. Test with unfamiliar voices and an independent listener. | Each model improves when tested alone, and the spoken answer survives a change of listener. |
| [Can two models invent useful questions and answers?](COMMUNICATION.md#two-transformers-and-two-symbols) | Extend the one-way symbol test [C20] [C21] with a return message and private inputs. | Replace each message independently while keeping the rest of the trial fixed. | Performance exceeds the one-way limit and changing either message changes the choice as predicted. |
| [Can connections earn protection?](TRANSFORMER_PLANE.md#first-test-of-protection) | Past sensitivity and smaller updates to selected weights | Shuffle protection within each matrix and match overall update size with a uniform slowdown. | Preserve more A at equal D accuracy without losing Discs. |
| [Can a reader recover an old skill from earlier layers?](TRANSFORMER_PLANE.md#did-the-model-forget-or-did-it-stop-reading-the-right-place) | Frozen predictor, parallel branches and attention across depth | Compare with reading only the last layer. Swap earlier activations between histories. | Joint accuracy improves and the answer follows the swapped history on conflicts. |
| [Can one Transformer restore another's missing information?](MASKED_PREDICTION.md#restoring-a-missing-region-from-another-models-tokens) | Private views, a discrete message and masked prediction | Swap messages between otherwise identical boards. | The predicted move changes only when the hidden square in the requested direction changes. |
| [Does a second teacher preserve rare skills?](MASKED_PREDICTION.md#does-the-extra-teacher-help-the-student) | Two rates of weight averaging and prediction targets | Give the student one slower teacher at equal total penalty. | The student alone retains more wall stops while learning a new rule equally quickly. |
| [Can restoring a patch select a specialist?](MASKED_PREDICTION.md#choosing-a-transformer-by-reconstruction-error) | First verify both visual models with overlapping brightness and consistent CPU and GPU outputs [V484] [V485]. | Compare masked reconstruction with selection by recent forecast error and by brightness alone. | Better forecasts immediately after switches when brightness gives no clue. |
| [Can the same cells still use two conflicting rules under noisy timing?](BRANCHING.md#start-with-two-neighbors) | Extend the cue-order test [C17] [C18] [C19] to unfamiliar timings and misleading cues. | Swap the cue trace between histories with identical endings. | Predictions reverse correctly and the first rule survives learning the second. |
| [Can an older branch remain useful?](BRANCHING.md#how-slow-is-a-year) | Slow transfer as a branch gains experience [F86]. | Match cumulative averaging with a fixed half-life across several delays. | Older skills survive longer while new branches acquire unfamiliar skills just as quickly. |
| [Can a longer context protect endings shared by two sources?](BRANCHING.md#from-200-experts-to-20000) | Route by earlier context when the last four characters collide [F42] [F62]. | Keep the same experts and compare with fixed routing in both training orders. | Lower Shakespeare loss on shared endings at matched TinyStories performance and routing cost. |

## Coverage

As of 2027-01-02 the toolbox links all **1324 numbered reports**. The 779 recent records include replications,
diagnostics and viewers. Many reuse data, weights or probes. Treat them as related evidence. The recent work
used open tests and left the closed exam sealed.

| Series | Reports | Additions since December 27 | Numbering |
|---|---:|---|---|
| Sorting | 34 | [S29]–[S35] | Skips 00024 |
| Columns | 121 | [C17]–[C121] | Includes the earlier [C1]–[C16] baselines |
| LLM fundamentals | 681 | [F22]–[F680] | Both [F5-CUDA] and [F5-GPU] are numbered 00005 |
| Visual motor | 488 | [V482]–[V489] | Skips 00048 |

A link under *Related* points to a variant, baseline, diagnostic or implementation in the same family. Some earlier
reports describe setup or partial results. Follow the report for status, exact comparisons and reproduction instructions.
To extend the catalog, update the relevant technique, cite the report in that entry and add its reference
at the end of this file. For frequently reused methods, [record verified code and constraints](research_tools/README.md#maintaining-the-index).
Run `./research check` after editing.

[S1]: thalamus-sorter/00001-greedy-drift-gpu-grid-search/README.md
[S2]: thalamus-sorter/00002-continuous-position-drift/README.md
[S3]: thalamus-sorter/00003-layernorm-embeddings/README.md
[S4]: thalamus-sorter/00004-temporal-correlation/README.md
[S5]: thalamus-sorter/00005-word2vec-drift/README.md
[S6]: thalamus-sorter/00006-3d-reconstruction/README.md
[S7]: thalamus-sorter/00007-skipgram-reference/README.md
[S8]: thalamus-sorter/00008-async-display/README.md
[S9]: thalamus-sorter/00009-correlation-sampling/README.md
[S10]: thalamus-sorter/00010-image-saccades/README.md
[S11]: thalamus-sorter/00011-variance-weighting/README.md
[S12]: thalamus-sorter/00012-scale-160/README.md
[S13]: thalamus-sorter/00013-rgb-grayscale/README.md
[S14]: thalamus-sorter/00014-knn-convergence/README.md
[S15]: thalamus-sorter/00015-knn-stability/README.md
[S16]: thalamus-sorter/00016-knn-hierarchy/README.md
[S17]: thalamus-sorter/00017-live-clustering/README.md
[S18]: thalamus-sorter/00018-cluster-neuron-stability/README.md
[S19]: thalamus-sorter/00019-cluster-signal-rendering/README.md
[S20]: thalamus-sorter/00020-column-wiring/README.md
[S21]: thalamus-sorter/00021-closing-the-loop/README.md
[S22]: thalamus-sorter/00022-lateral-connections/README.md
[S23]: thalamus-sorter/00023-hierarchy/README.md
[S25]: thalamus-sorter/00025-patch-column-diagnostic/README.md
[S26]: thalamus-sorter/00026-transformer-columns/README.md
[S27]: thalamus-sorter/00027-homeostatic-fatigue-column/README.md
[S28]: thalamus-sorter/00028-codes-on-the-plane/README.md
[S29]: thalamus-sorter/00029-hidden-neighbors/README.md
[S30]: thalamus-sorter/00030-unknown-timing/README.md
[S31]: thalamus-sorter/00031-slow-decoys/README.md
[S32]: thalamus-sorter/00032-refuse-links/README.md
[S33]: thalamus-sorter/00033-discount-activity/README.md
[S34]: thalamus-sorter/00034-cue-motion/README.md
[S35]: thalamus-sorter/00035-hard-motion/README.md

[C1]: column/00001-soft-wta-cell/README.md
[C2]: column/00002-temporal-context/README.md
[C3]: column/00003-sqm-benchmark/README.md
[C4]: column/00004-3d-movement/README.md
[C5]: column/00005-hierarchy/README.md
[C6]: column/00006-composition/README.md
[C7]: column/00007-composition-wiring/README.md
[C8]: column/00008-catastrophic-forgetting/README.md
[C9]: column/00009-noise-robustness/README.md
[C10]: column/00010-dynamic-inputs/README.md
[C11]: column/00011-performance/README.md
[C12]: column/00012-streaming-mode/README.md
[C13]: column/00013-residual-stacking/README.md
[C14]: column/00014-multiscale-temporal/README.md
[C15]: column/00015-recurrent-ring/README.md
[C16]: column/00016-receptive-fields/README.md
[C17]: column/00017-order-branches/README.md
[C18]: column/00018-trace-saturation/README.md
[C19]: column/00019-stable-directions/README.md
[C20]: column/00020-wall-symbols/README.md
[C21]: column/00021-wall-credit/README.md
[C22]: column/00022-cue-branches/README.md
[C23]: column/00023-find-the-cue/README.md
[C24]: column/00024-sparse-discovery/README.md
[C25]: column/00025-noisy-feedback/README.md
[C26]: column/00026-short-duels/README.md
[C27]: column/00027-local-agreement/README.md
[C28]: column/00028-prioritize-challengers/README.md
[C29]: column/00029-error-reserve/README.md
[C30]: column/00030-first-conflict/README.md
[C31]: column/00031-repeated-patches/README.md
[C32]: column/00032-learned-neighbors/README.md
[C33]: column/00033-frozen-tiles/README.md
[C34]: column/00034-four-links/README.md
[C35]: column/00035-balanced-groups/README.md
[C36]: column/00036-discover-groups/README.md
[C37]: column/00037-uneven-exploration/README.md
[C38]: column/00038-limited-memory/README.md
[C39]: column/00039-recursive-actions/README.md
[C40]: column/00040-group-boundaries/README.md
[C41]: column/00041-shifted-cuts/README.md
[C42]: column/00042-learned-cuts/README.md
[C43]: column/00043-unknown-count/README.md
[C44]: column/00044-variable-count/README.md
[C45]: column/00045-matched-moves/README.md
[C46]: column/00046-split-effects/README.md
[C47]: column/00047-ambiguous-context/README.md
[C48]: column/00048-cue-reliability/README.md
[C49]: column/00049-practice-selection/README.md
[C50]: column/00050-family-balance/README.md
[C51]: column/00051-borrowed-curiosity/README.md
[C52]: column/00052-fresh-pairs/README.md
[C53]: column/00053-shared-questions/README.md
[C54]: column/00054-cell-curiosity/README.md
[C55]: column/00055-random-exploration/README.md
[C56]: column/00056-prototype-swaps/README.md
[C57]: column/00057-practice-frequency/README.md
[C58]: column/00058-live-practice/README.md
[C59]: column/00059-practice-timing/README.md
[C60]: column/00060-early-admission/README.md
[C61]: column/00061-noisy-links/README.md
[C62]: column/00062-vote-age/README.md
[C63]: column/00063-noisy-practice/README.md
[C64]: column/00064-waiting-pairs/README.md
[C65]: column/00065-parity-links/README.md
[C66]: column/00066-single-partner/README.md
[C67]: column/00067-demoted-pairs/README.md
[C68]: column/00068-reopen-links/README.md
[C69]: column/00069-supported-pairs/README.md
[C70]: column/00070-rule-reset/README.md
[C71]: column/00071-pair-recall/README.md
[C72]: column/00072-six-from-start/README.md
[C73]: column/00073-borrowed-votes/README.md
[C74]: column/00074-frozen-messages/README.md
[C75]: column/00075-one-vote/README.md
[C76]: column/00076-held-messages/README.md
[C77]: column/00077-remembered-guesses/README.md
[C78]: column/00078-first-disagreement/README.md
[C79]: column/00079-concurrent-messages/README.md
[C80]: column/00080-local-readiness/README.md
[C81]: column/00081-reader-feedback/README.md
[C82]: column/00082-ambiguous-feedback/README.md
[C83]: column/00083-learning-from-anchors/README.md
[C84]: column/00084-relative-messages/README.md
[C85]: column/00085-transition-votes/README.md
[C86]: column/00086-shared-pairs/README.md
[C87]: column/00087-agreeing-readers/README.md
[C88]: column/00088-transfer-pairs/README.md
[C89]: column/00089-margin-stop/README.md
[C90]: column/00090-hidden-logic/README.md
[C91]: column/00091-crossed-pairs/README.md
[C92]: column/00092-ranked-stop/README.md
[C93]: column/00093-ready-pairs/README.md
[C94]: column/00094-asking-once/README.md
[C95]: column/00095-second-check/README.md
[C96]: column/00096-unfamiliar-messages/README.md
[C97]: column/00097-distracting-wires/README.md
[C98]: column/00098-reopen-practice/README.md
[C99]: column/00099-borrowed-pair/README.md
[C100]: column/00100-rule-return/README.md
[C101]: column/00101-unique-rule/README.md
[C102]: column/00102-rival-messages/README.md
[C103]: column/00103-wait-for-evidence/README.md
[C104]: column/00104-fixed-start/README.md
[C105]: column/00105-visible-changes/README.md
[C106]: column/00106-distinct-witnesses/README.md
[C107]: column/00107-context-bits/README.md
[C108]: column/00108-provisional-wires/README.md
[C109]: column/00109-recombine-detectors/README.md
[C110]: column/00110-request-examples/README.md
[C111]: column/00111-request-input/README.md
[C112]: column/00112-recent-history/README.md
[C113]: column/00113-patch-logic/README.md
[C114]: column/00114-cue-endpoints/README.md
[C115]: column/00115-all-endpoints/README.md
[C116]: column/00116-recursive-reuse/README.md
[C117]: column/00117-release-selector/README.md
[C118]: column/00118-selector-rate/README.md
[C119]: column/00119-selector-swap/README.md
[C120]: column/00120-selector-online/README.md
[C121]: column/00121-selector-noise/README.md

[F1]: llm-fundamentals/00001-karpathy-gpt-local/README.md
[F2]: llm-fundamentals/00002-llama2c-shakespeare/README.md
[F3]: llm-fundamentals/00003-llmc-full-c/README.md
[F4]: llm-fundamentals/00004-cuda-probe/README.md
[F5-CUDA]: llm-fundamentals/00005-from-scratch-cuda/README.md
[F5-GPU]: llm-fundamentals/00005-small-model-gpu/README.md
[F6]: llm-fundamentals/00006-tinystories-e2e/README.md
[F7]: llm-fundamentals/00007-banded-sparsity/README.md
[F8]: llm-fundamentals/00008-banded-tinystories/README.md
[F9]: llm-fundamentals/00009-banded-fc-comparison/README.md
[F10]: llm-fundamentals/00010-delayed-generalization/README.md
[F11]: llm-fundamentals/00011-sort-layer/README.md
[F12]: llm-fundamentals/00012-grokking-conditions/README.md
[F13]: llm-fundamentals/00013-wandb-integration/README.md
[F14]: llm-fundamentals/00014-sequential-modular-eval/README.md
[F15]: llm-fundamentals/00015-formal-language-tasks/README.md
[F16]: llm-fundamentals/00016-held-out-domain-perplexity/README.md
[F17]: llm-fundamentals/00017-embedding-blend-layer/README.md
[F18]: llm-fundamentals/00018-hebbian-embedding-pull/README.md
[F19]: llm-fundamentals/00019-three-way-comparison/README.md
[F20]: llm-fundamentals/00020-fact-memorization/README.md
[F21]: llm-fundamentals/00021-fact-retention/README.md
[F22]: llm-fundamentals/00022-tiny-experts/README.md
[F23]: llm-fundamentals/00023-wide-bank/README.md
[F24]: llm-fundamentals/00024-module-cross/README.md
[F25]: llm-fundamentals/00025-two-paths/README.md
[F26]: llm-fundamentals/00026-second-seed/README.md
[F27]: llm-fundamentals/00027-private-path/README.md
[F28]: llm-fundamentals/00028-private-embedding/README.md
[F29]: llm-fundamentals/00029-byte-selector/README.md
[F30]: llm-fundamentals/00030-time-or-size/README.md
[F31]: llm-fundamentals/00031-small-specialist/README.md
[F32]: llm-fundamentals/00032-small-rate/README.md
[F33]: llm-fundamentals/00033-matched-writing/README.md
[F34]: llm-fundamentals/00034-blocks/README.md
[F35]: llm-fundamentals/00035-memory-alarm/README.md
[F36]: llm-fundamentals/00036-average-on-alarm/README.md
[F37]: llm-fundamentals/00037-second-visit/README.md
[F38]: llm-fundamentals/00038-learn-where-right/README.md
[F39]: llm-fundamentals/00039-slow-return/README.md
[F40]: llm-fundamentals/00040-short-returns/README.md
[F41]: llm-fundamentals/00041-small-steps/README.md
[F42]: llm-fundamentals/00042-small-networks/README.md
[F43]: llm-fundamentals/00043-one-or-two/README.md
[F44]: llm-fundamentals/00044-route-and-order/README.md
[F45]: llm-fundamentals/00045-recruit-on-surprise/README.md
[F46]: llm-fundamentals/00046-endings-in-context/README.md
[F47]: llm-fundamentals/00047-unbroken-passages/README.md
[F48]: llm-fundamentals/00048-suffix-tree/README.md
[F49]: llm-fundamentals/00049-cautious-branches/README.md
[F50]: llm-fundamentals/00050-new-passages/README.md
[F51]: llm-fundamentals/00051-retrain-experts/README.md
[F52]: llm-fundamentals/00052-share-predictions/README.md
[F53]: llm-fundamentals/00053-long-absence/README.md
[F54]: llm-fundamentals/00054-tree-after-learning/README.md
[F55]: llm-fundamentals/00055-cold-start/README.md
[F56]: llm-fundamentals/00056-prune-counts/README.md
[F57]: llm-fundamentals/00057-branch-value/README.md
[F58]: llm-fundamentals/00058-fast-opening/README.md
[F59]: llm-fundamentals/00059-packed-branches/README.md
[F60]: llm-fundamentals/00060-transition-alarm/README.md
[F61]: llm-fundamentals/00061-all-phases/README.md
[F62]: llm-fundamentals/00062-private-transformers/README.md
[F63]: llm-fundamentals/00063-longer-comparison/README.md
[F64]: llm-fundamentals/00064-local-split/README.md
[F65]: llm-fundamentals/00065-try-the-model/README.md
[F66]: llm-fundamentals/00066-delayed-check/README.md
[F67]: llm-fundamentals/00067-second-opening/README.md
[F68]: llm-fundamentals/00068-third-text/README.md
[F69]: llm-fundamentals/00069-broad-change/README.md
[F70]: llm-fundamentals/00070-identical-endings/README.md
[F71]: llm-fundamentals/00071-persistent-change/README.md
[F72]: llm-fundamentals/00072-ordered-split/README.md
[F73]: llm-fundamentals/00073-switching-clocks/README.md
[F74]: llm-fundamentals/00074-swapped-vowels/README.md
[F75]: llm-fundamentals/00075-transfer-alarm/README.md
[F76]: llm-fundamentals/00076-split-trees/README.md
[F77]: llm-fundamentals/00077-hidden-context/README.md
[F78]: llm-fundamentals/00078-slower-average/README.md
[F79]: llm-fundamentals/00079-word-boundaries/README.md
[F80]: llm-fundamentals/00080-pair-alarm/README.md
[F81]: llm-fundamentals/00081-third-branch/README.md
[F82]: llm-fundamentals/00082-copy-window/README.md
[F83]: llm-fundamentals/00083-within-text/README.md
[F84]: llm-fundamentals/00084-second-average/README.md
[F85]: llm-fundamentals/00085-second-window/README.md
[F86]: llm-fundamentals/00086-average-drift/README.md
[F87]: llm-fundamentals/00087-smaller-shifts/README.md
[F88]: llm-fundamentals/00088-context-reset/README.md
[F89]: llm-fundamentals/00089-parent-returns/README.md
[F90]: llm-fundamentals/00090-personal-alarm/README.md
[F91]: llm-fundamentals/00091-quarter-parent/README.md
[F92]: llm-fundamentals/00092-fresh-returns/README.md
[F93]: llm-fundamentals/00093-accumulated-error/README.md
[F94]: llm-fundamentals/00094-dream-check/README.md
[F95]: llm-fundamentals/00095-dream-order/README.md
[F96]: llm-fundamentals/00096-early-branch/README.md
[F97]: llm-fundamentals/00097-branch-size/README.md
[F98]: llm-fundamentals/00098-rolling-backup/README.md
[F99]: llm-fundamentals/00099-lock-map/README.md
[F100]: llm-fundamentals/00100-backup-access/README.md
[F101]: llm-fundamentals/00101-frozen-tree/README.md
[F102]: llm-fundamentals/00102-flexible-routing/README.md
[F103]: llm-fundamentals/00103-writing-tree/README.md
[F104]: llm-fundamentals/00104-writing-together/README.md
[F105]: llm-fundamentals/00105-backup-patience/README.md
[F106]: llm-fundamentals/00106-earlier-checks/README.md
[F107]: llm-fundamentals/00107-learning-routes/README.md
[F108]: llm-fundamentals/00108-every-vote/README.md
[F109]: llm-fundamentals/00109-long-absence/README.md
[F110]: llm-fundamentals/00110-one-challenger/README.md
[F111]: llm-fundamentals/00111-one-learner/README.md
[F112]: llm-fundamentals/00112-guarded-access/README.md
[F113]: llm-fundamentals/00113-protect-return/README.md
[F114]: llm-fundamentals/00114-early-commitment/README.md
[F115]: llm-fundamentals/00115-wake-parent/README.md
[F116]: llm-fundamentals/00116-prefix-agreement/README.md
[F117]: llm-fundamentals/00117-shared-spelling/README.md
[F118]: llm-fundamentals/00118-frozen-alarms/README.md
[F119]: llm-fundamentals/00119-own-progress/README.md
[F120]: llm-fundamentals/00120-map-residual/README.md
[F121]: llm-fundamentals/00121-teach-residual/README.md
[F122]: llm-fundamentals/00122-natural-practice/README.md
[F123]: llm-fundamentals/00123-notice-style/README.md
[F124]: llm-fundamentals/00124-private-style/README.md
[F125]: llm-fundamentals/00125-rolling-loss/README.md
[F126]: llm-fundamentals/00126-choose-style/README.md
[F127]: llm-fundamentals/00127-gradual-style/README.md
[F128]: llm-fundamentals/00128-first-shakespeare/README.md
[F129]: llm-fundamentals/00129-compact-split/README.md
[F130]: llm-fundamentals/00130-rare-passages/README.md
[F131]: llm-fundamentals/00131-twice/README.md
[F132]: llm-fundamentals/00132-first-gradual/README.md
[F133]: llm-fundamentals/00133-quiet-stories/README.md
[F134]: llm-fundamentals/00134-partial-twice/README.md
[F135]: llm-fundamentals/00135-live-arrivals/README.md
[F136]: llm-fundamentals/00136-wake-style/README.md
[F137]: llm-fundamentals/00137-rouse/README.md
[F138]: llm-fundamentals/00138-invite-release/README.md
[F139]: llm-fundamentals/00139-sparse-return/README.md
[F140]: llm-fundamentals/00140-second-chance/README.md
[F141]: llm-fundamentals/00141-reopen/README.md
[F142]: llm-fundamentals/00142-reentry/README.md
[F143]: llm-fundamentals/00143-crossed/README.md
[F144]: llm-fundamentals/00144-graph/README.md
[F145]: llm-fundamentals/00145-rare-cue/README.md
[F146]: llm-fundamentals/00146-story-depth/README.md
[F147]: llm-fundamentals/00147-typed-cue/README.md
[F148]: llm-fundamentals/00148-rate-check/README.md
[F149]: llm-fundamentals/00149-story-rate/README.md
[F150]: llm-fundamentals/00150-thin-cue/README.md
[F151]: llm-fundamentals/00151-qk-scale/README.md
[F152]: llm-fundamentals/00152-story-name/README.md
[F153]: llm-fundamentals/00153-story-long/README.md
[F154]: llm-fundamentals/00154-story-small-rate/README.md
[F155]: llm-fundamentals/00155-cue-order/README.md
[F156]: llm-fundamentals/00156-story-normalized/README.md
[F157]: llm-fundamentals/00157-story-normalized-long/README.md
[F158]: llm-fundamentals/00158-normalized-name/README.md
[F159]: llm-fundamentals/00159-normalized-cost/README.md
[F160]: llm-fundamentals/00160-summary-content/README.md
[F161]: llm-fundamentals/00161-tree-long/README.md
[F162]: llm-fundamentals/00162-name-landmarks/README.md
[F163]: llm-fundamentals/00163-prefix-keys/README.md
[F164]: llm-fundamentals/00164-sparse-layers/README.md
[F165]: llm-fundamentals/00165-channel-cost/README.md
[F166]: llm-fundamentals/00166-channel-stories/README.md
[F167]: llm-fundamentals/00167-channel-budget/README.md
[F168]: llm-fundamentals/00168-channel-names/README.md
[F169]: llm-fundamentals/00169-channel-groups/README.md
[F170]: llm-fundamentals/00170-channel-transfer/README.md
[F171]: llm-fundamentals/00171-channel-latency/README.md
[F172]: llm-fundamentals/00172-channel-neighbors/README.md
[F173]: llm-fundamentals/00173-channel-clock/README.md
[F174]: llm-fundamentals/00174-search-routes/README.md
[F175]: llm-fundamentals/00175-search-reader/README.md
[F176]: llm-fundamentals/00176-search-layers/README.md
[F177]: llm-fundamentals/00177-search-groups/README.md
[F178]: llm-fundamentals/00178-attention-replay/README.md
[F179]: llm-fundamentals/00179-attention-sharing/README.md
[F180]: llm-fundamentals/00180-search-tiled/README.md
[F181]: llm-fundamentals/00181-search-speed/README.md
[F182]: llm-fundamentals/00182-attention-budget/README.md
[F183]: llm-fundamentals/00183-attention-allocate/README.md
[F184]: llm-fundamentals/00184-search-bind/README.md
[F185]: llm-fundamentals/00185-search-shift/README.md
[F186]: llm-fundamentals/00186-search-lookup/README.md
[F187]: llm-fundamentals/00187-search-suffix/README.md
[F188]: llm-fundamentals/00188-search-exception/README.md
[F189]: llm-fundamentals/00189-search-transfer/README.md
[F190]: llm-fundamentals/00190-latent-message/README.md
[F191]: llm-fundamentals/00191-latent-recipient/README.md
[F192]: llm-fundamentals/00192-latent-bits/README.md
[F193]: llm-fundamentals/00193-latent-edits/README.md
[F194]: llm-fundamentals/00194-latent-pair/README.md
[F195]: llm-fundamentals/00195-tree-recall/README.md
[F196]: llm-fundamentals/00196-branch-cost/README.md
[F197]: llm-fundamentals/00197-summary-readout/README.md
[F198]: llm-fundamentals/00198-summary-recursive/README.md
[F199]: llm-fundamentals/00199-branch-replay/README.md
[F200]: llm-fundamentals/00200-summary-history/README.md
[F201]: llm-fundamentals/00201-branch-pilot/README.md
[F202]: llm-fundamentals/00202-branch-long/README.md
[F203]: llm-fundamentals/00203-attention-idle/README.md
[F204]: llm-fundamentals/00204-summary-query/README.md
[F205]: llm-fundamentals/00205-exception-budget/README.md
[F206]: llm-fundamentals/00206-attention-credit/README.md
[F207]: llm-fundamentals/00207-attention-content/README.md
[F208]: llm-fundamentals/00208-attention-menu/README.md
[F209]: llm-fundamentals/00209-attention-moments/README.md
[F210]: llm-fundamentals/00210-span-probe/README.md
[F211]: llm-fundamentals/00211-menu-transfer/README.md
[F212]: llm-fundamentals/00212-prompt-retry/README.md
[F213]: llm-fundamentals/00213-branch-bridge/README.md
[F214]: llm-fundamentals/00214-bridge-long/README.md
[F215]: llm-fundamentals/00215-remote-votes/README.md
[F216]: llm-fundamentals/00216-prompt-auto/README.md
[F217]: llm-fundamentals/00217-prompt-shift/README.md
[F218]: llm-fundamentals/00218-summary-detail/README.md
[F219]: llm-fundamentals/00219-native-retry/README.md
[F220]: llm-fundamentals/00220-fold-votes/README.md
[F221]: llm-fundamentals/00221-name-place/README.md
[F222]: llm-fundamentals/00222-summary-budget/README.md
[F223]: llm-fundamentals/00223-fold-front/README.md
[F224]: llm-fundamentals/00224-last-retry/README.md
[F225]: llm-fundamentals/00225-bridge-retry/README.md
[F226]: llm-fundamentals/00226-bridge-blend/README.md
[F227]: llm-fundamentals/00227-fold-placement/README.md
[F228]: llm-fundamentals/00228-fold-scatter/README.md
[F229]: llm-fundamentals/00229-forest-replay/README.md
[F230]: llm-fundamentals/00230-forest-frontier/README.md
[F231]: llm-fundamentals/00231-fold-tune/README.md
[F232]: llm-fundamentals/00232-forest-stream/README.md
[F233]: llm-fundamentals/00233-fold-depth/README.md
[F234]: llm-fundamentals/00234-forest-window/README.md
[F235]: llm-fundamentals/00235-deep-names/README.md
[F236]: llm-fundamentals/00236-forest-paths/README.md
[F237]: llm-fundamentals/00237-forest-archive/README.md
[F238]: llm-fundamentals/00238-recent-tune/README.md
[F239]: llm-fundamentals/00239-path-fidelity/README.md
[F240]: llm-fundamentals/00240-path-prefill/README.md
[F241]: llm-fundamentals/00241-path-adapt/README.md
[F242]: llm-fundamentals/00242-path-transfer/README.md
[F243]: llm-fundamentals/00243-path-gate/README.md
[F244]: llm-fundamentals/00244-path-precision/README.md
[F245]: llm-fundamentals/00245-path-combined/README.md
[F246]: llm-fundamentals/00246-path-coarse/README.md
[F247]: llm-fundamentals/00247-path-stream/README.md
[F248]: llm-fundamentals/00248-path-deploy/README.md
[F249]: llm-fundamentals/00249-path-length/README.md
[F250]: llm-fundamentals/00250-path-order/README.md
[F251]: llm-fundamentals/00251-path-hit/README.md
[F252]: llm-fundamentals/00252-path-position/README.md
[F253]: llm-fundamentals/00253-path-descend/README.md
[F254]: llm-fundamentals/00254-path-learn/README.md
[F255]: llm-fundamentals/00255-path-values/README.md
[F256]: llm-fundamentals/00256-path-detail/README.md
[F257]: llm-fundamentals/00257-subword-corpus/README.md
[F258]: llm-fundamentals/00258-subword-dense/README.md
[F259]: llm-fundamentals/00259-subword-slots/README.md
[F260]: llm-fundamentals/00260-subword-events/README.md
[F261]: llm-fundamentals/00261-subword-prior/README.md
[F262]: llm-fundamentals/00262-subword-bits/README.md
[F263]: llm-fundamentals/00263-subword-recursion/README.md
[F264]: llm-fundamentals/00264-subword-rate/README.md
[F265]: llm-fundamentals/00265-subword-consequence/README.md
[F266]: llm-fundamentals/00266-subword-precision/README.md
[F267]: llm-fundamentals/00267-subword-animals/README.md
[F268]: llm-fundamentals/00268-subword-holdout/README.md
[F269]: llm-fundamentals/00269-subword-natural/README.md
[F270]: llm-fundamentals/00270-subword-binary/README.md
[F271]: llm-fundamentals/00271-subword-roles/README.md
[F272]: llm-fundamentals/00272-subword-categorical/README.md
[F273]: llm-fundamentals/00273-subword-future/README.md
[F274]: llm-fundamentals/00274-subword-protected/README.md
[F275]: llm-fundamentals/00275-subword-synopsis/README.md
[F276]: llm-fundamentals/00276-subword-open/README.md
[F277]: llm-fundamentals/00277-subword-contrast/README.md
[F278]: llm-fundamentals/00278-subword-expanded/README.md
[F279]: llm-fundamentals/00279-subword-depth/README.md
[F280]: llm-fundamentals/00280-subword-trits/README.md
[F281]: llm-fundamentals/00281-subword-matched/README.md
[F282]: llm-fundamentals/00282-subword-repair/README.md
[F283]: llm-fundamentals/00283-subword-bridge/README.md
[F284]: llm-fundamentals/00284-subword-adapt/README.md
[F285]: llm-fundamentals/00285-subword-handoff/README.md
[F286]: llm-fundamentals/00286-subword-keyrate/README.md
[F287]: llm-fundamentals/00287-subword-context/README.md
[F288]: llm-fundamentals/00288-subword-edits/README.md
[F289]: llm-fundamentals/00289-subword-preserve/README.md
[F290]: llm-fundamentals/00290-subword-neighbors/README.md
[F291]: llm-fundamentals/00291-subword-dictionary/README.md
[F292]: llm-fundamentals/00292-subword-integrity/README.md
[F293]: llm-fundamentals/00293-subword-prefix/README.md
[F294]: llm-fundamentals/00294-subword-reopen/README.md
[F295]: llm-fundamentals/00295-subword-rowrepair/README.md
[F296]: llm-fundamentals/00296-subword-prevention/README.md
[F297]: llm-fundamentals/00297-subword-roleprobe/README.md
[F298]: llm-fundamentals/00298-subword-edges/README.md
[F299]: llm-fundamentals/00299-subword-adjacent/README.md
[F300]: llm-fundamentals/00300-subword-unfold/README.md
[F301]: llm-fundamentals/00301-subword-retrieve/README.md
[F302]: llm-fundamentals/00302-subword-roletransfer/README.md
[F303]: llm-fundamentals/00303-subword-samepacket/README.md
[F304]: llm-fundamentals/00304-subword-compact/README.md
[F305]: llm-fundamentals/00305-subword-roundtrip/README.md
[F306]: llm-fundamentals/00306-subword-symbols/README.md
[F307]: llm-fundamentals/00307-subword-descent/README.md
[F308]: llm-fundamentals/00308-subword-second/README.md
[F309]: llm-fundamentals/00309-subword-categories/README.md
[F310]: llm-fundamentals/00310-subword-breadth/README.md
[F311]: llm-fundamentals/00311-subword-recheck/README.md
[F312]: llm-fundamentals/00312-subword-widerate/README.md
[F313]: llm-fundamentals/00313-subword-filtered/README.md
[F314]: llm-fundamentals/00314-subword-dose/README.md
[F315]: llm-fundamentals/00315-subword-countwords/README.md
[F316]: llm-fundamentals/00316-subword-doseroles/README.md
[F317]: llm-fundamentals/00317-subword-borrow/README.md
[F318]: llm-fundamentals/00318-subword-align/README.md
[F319]: llm-fundamentals/00319-subword-tight/README.md
[F320]: llm-fundamentals/00320-subword-tworeaders/README.md
[F321]: llm-fundamentals/00321-subword-repeat/README.md
[F322]: llm-fundamentals/00322-subword-backread/README.md
[F323]: llm-fundamentals/00323-subword-deploy/README.md
[F324]: llm-fundamentals/00324-subword-deepcopy/README.md
[F325]: llm-fundamentals/00325-subword-suffix/README.md
[F326]: llm-fundamentals/00326-subword-lexicon/README.md
[F327]: llm-fundamentals/00327-subword-sibling/README.md
[F328]: llm-fundamentals/00328-subword-fresh/README.md
[F329]: llm-fundamentals/00329-subword-recall/README.md
[F330]: llm-fundamentals/00330-subword-referent/README.md
[F331]: llm-fundamentals/00331-subword-neighborhood/README.md
[F332]: llm-fundamentals/00332-subword-align/README.md
[F333]: llm-fundamentals/00333-subword-wordindex/README.md
[F334]: llm-fundamentals/00334-subword-signatures/README.md
[F335]: llm-fundamentals/00335-subword-multistep/README.md
[F336]: llm-fundamentals/00336-subword-beam/README.md
[F337]: llm-fundamentals/00337-subword-mentor/README.md
[F338]: llm-fundamentals/00338-subword-tinyindex/README.md
[F339]: llm-fundamentals/00339-subword-indexscale/README.md
[F340]: llm-fundamentals/00340-subword-fork/README.md
[F341]: llm-fundamentals/00341-subword-forest/README.md
[F342]: llm-fundamentals/00342-subword-resume/README.md
[F343]: llm-fundamentals/00343-subword-breadth/README.md
[F344]: llm-fundamentals/00344-subword-direction/README.md
[F345]: llm-fundamentals/00345-subword-twoside/README.md
[F346]: llm-fundamentals/00346-subword-fourbits/README.md
[F347]: llm-fundamentals/00347-subword-entry/README.md
[F348]: llm-fundamentals/00348-subword-gap/README.md
[F349]: llm-fundamentals/00349-subword-votes/README.md
[F350]: llm-fundamentals/00350-subword-grouping/README.md
[F351]: llm-fundamentals/00351-subword-origin/README.md
[F352]: llm-fundamentals/00352-subword-storybank/README.md
[F353]: llm-fundamentals/00353-subword-placement/README.md
[F354]: llm-fundamentals/00354-subword-relative/README.md
[F355]: llm-fundamentals/00355-subword-hidden/README.md
[F356]: llm-fundamentals/00356-subword-carriage/README.md
[F357]: llm-fundamentals/00357-subword-bitdepth/README.md
[F358]: llm-fundamentals/00358-subword-actions/README.md
[F359]: llm-fundamentals/00359-subword-ordering/README.md
[F360]: llm-fundamentals/00360-subword-longrecall/README.md
[F361]: llm-fundamentals/00361-subword-shortcut/README.md
[F362]: llm-fundamentals/00362-subword-separate/README.md
[F363]: llm-fundamentals/00363-subword-homographs/README.md
[F364]: llm-fundamentals/00364-subword-reencode/README.md
[F365]: llm-fundamentals/00365-subword-prekeys/README.md
[F366]: llm-fundamentals/00366-subword-distance/README.md
[F367]: llm-fundamentals/00367-subword-shortbits/README.md
[F368]: llm-fundamentals/00368-subword-attachments/README.md
[F369]: llm-fundamentals/00369-subword-chronology/README.md
[F370]: llm-fundamentals/00370-subword-offset/README.md
[F371]: llm-fundamentals/00371-subword-longpieces/README.md
[F372]: llm-fundamentals/00372-subword-binding/README.md
[F373]: llm-fundamentals/00373-subword-scales/README.md
[F374]: llm-fundamentals/00374-subword-usefulbits/README.md
[F375]: llm-fundamentals/00375-subword-actors/README.md
[F376]: llm-fundamentals/00376-subword-width/README.md
[F377]: llm-fundamentals/00377-subword-handoff/README.md
[F378]: llm-fundamentals/00378-subword-seller/README.md
[F379]: llm-fundamentals/00379-subword-arrange/README.md
[F380]: llm-fundamentals/00380-subword-accept/README.md
[F381]: llm-fundamentals/00381-subword-traverse/README.md
[F382]: llm-fundamentals/00382-subword-alias/README.md
[F383]: llm-fundamentals/00383-subword-finalists/README.md
[F384]: llm-fundamentals/00384-subword-switchboard/README.md
[F385]: llm-fundamentals/00385-subword-fusion/README.md
[F386]: llm-fundamentals/00386-subword-confirm/README.md
[F387]: llm-fundamentals/00387-subword-sidecue/README.md
[F388]: llm-fundamentals/00388-subword-transferread/README.md
[F389]: llm-fundamentals/00389-subword-streambank/README.md
[F390]: llm-fundamentals/00390-subword-reassemble/README.md
[F391]: llm-fundamentals/00391-subword-hedge/README.md
[F392]: llm-fundamentals/00392-subword-donor/README.md
[F393]: llm-fundamentals/00393-subword-repairloss/README.md
[F394]: llm-fundamentals/00394-subword-gaptransfer/README.md
[F395]: llm-fundamentals/00395-subword-streammix/README.md
[F396]: llm-fundamentals/00396-subword-stableforecast/README.md
[F397]: llm-fundamentals/00397-subword-unitread/README.md
[F398]: llm-fundamentals/00398-subword-twinroots/README.md
[F399]: llm-fundamentals/00399-subword-ordercost/README.md
[F400]: llm-fundamentals/00400-subword-backtrack/README.md
[F401]: llm-fundamentals/00401-subword-weightupdate/README.md
[F402]: llm-fundamentals/00402-subword-pinned/README.md
[F403]: llm-fundamentals/00403-subword-generations/README.md
[F404]: llm-fundamentals/00404-subword-protected/README.md
[F405]: llm-fundamentals/00405-subword-bankread/README.md
[F406]: llm-fundamentals/00406-subword-keydrift/README.md
[F407]: llm-fundamentals/00407-subword-fallback/README.md
[F408]: llm-fundamentals/00408-subword-payload/README.md
[F409]: llm-fundamentals/00409-subword-keymap/README.md
[F410]: llm-fundamentals/00410-subword-rerank/README.md
[F411]: llm-fundamentals/00411-subword-pairpractice/README.md
[F412]: llm-fundamentals/00412-subword-packetbeam/README.md
[F413]: llm-fundamentals/00413-subword-freshnames/README.md
[F414]: llm-fundamentals/00414-subword-indexbits/README.md
[F415]: llm-fundamentals/00415-recsa-pool/README.md
[F416]: llm-fundamentals/00416-subword-twotrees/README.md
[F417]: llm-fundamentals/00417-subword-vintages/README.md
[F418]: llm-fundamentals/00418-subword-bridge/README.md
[F419]: llm-fundamentals/00419-subword-datecal/README.md
[F420]: llm-fundamentals/00420-recsa-adapt/README.md
[F421]: llm-fundamentals/00421-subword-timeread/README.md
[F422]: llm-fundamentals/00422-subword-openquota/README.md
[F423]: llm-fundamentals/00423-recsa-kernel/README.md
[F424]: llm-fundamentals/00424-subword-anchor/README.md
[F425]: llm-fundamentals/00425-subword-indirect/README.md
[F426]: llm-fundamentals/00426-subword-indexbatch/README.md
[F427]: llm-fundamentals/00427-recsa-local/README.md
[F428]: llm-fundamentals/00428-subword-peer/README.md
[F429]: llm-fundamentals/00429-recsa-scale/README.md
[F430]: llm-fundamentals/00430-subword-trust/README.md
[F431]: llm-fundamentals/00431-recsa-distance/README.md
[F432]: llm-fundamentals/00432-subword-neighbor/README.md
[F433]: llm-fundamentals/00433-recsa-backward/README.md
[F434]: llm-fundamentals/00434-subword-lexmap/README.md
[F435]: llm-fundamentals/00435-recsa-length/README.md
[F436]: llm-fundamentals/00436-subword-backoff/README.md
[F437]: llm-fundamentals/00437-subword-backtest/README.md
[F438]: llm-fundamentals/00438-recsa-force/README.md
[F439]: llm-fundamentals/00439-subword-timefold/README.md
[F440]: llm-fundamentals/00440-subword-courier/README.md
[F441]: llm-fundamentals/00441-recsa-locate/README.md
[F442]: llm-fundamentals/00442-subword-lifespan/README.md
[F443]: llm-fundamentals/00443-subword-repfold/README.md
[F444]: llm-fundamentals/00444-recsa-index/README.md
[F445]: llm-fundamentals/00445-recsa-reread/README.md
[F446]: llm-fundamentals/00446-recsa-resume/README.md
[F447]: llm-fundamentals/00447-subword-padfold/README.md
[F448]: llm-fundamentals/00448-recsa-accept/README.md
[F449]: llm-fundamentals/00449-subword-chain/README.md
[F450]: llm-fundamentals/00450-recsa-near/README.md
[F451]: llm-fundamentals/00451-subword-runs/README.md
[F452]: llm-fundamentals/00452-recsa-unseen/README.md
[F453]: llm-fundamentals/00453-subword-rehearse/README.md
[F454]: llm-fundamentals/00454-recsa-varied/README.md
[F455]: llm-fundamentals/00455-subword-runfair/README.md
[F456]: llm-fundamentals/00456-recsa-append/README.md
[F457]: llm-fundamentals/00457-subword-reindex/README.md
[F458]: llm-fundamentals/00458-recsa-latency/README.md
[F459]: llm-fundamentals/00459-recsa-ordinary/README.md
[F460]: llm-fundamentals/00460-subword-pageclose/README.md
[F461]: llm-fundamentals/00461-recsa-address/README.md
[F462]: llm-fundamentals/00462-recsa-limit/README.md
[F463]: llm-fundamentals/00463-subword-envelope/README.md
[F464]: llm-fundamentals/00464-recsa-compact/README.md
[F465]: llm-fundamentals/00465-recsa-permit/README.md
[F466]: llm-fundamentals/00466-subword-keypairs/README.md
[F467]: llm-fundamentals/00467-subword-depthbudget/README.md
[F468]: llm-fundamentals/00468-recsa-rolling/README.md
[F469]: llm-fundamentals/00469-subword-bitmerge/README.md
[F470]: llm-fundamentals/00470-recsa-strength/README.md
[F471]: llm-fundamentals/00471-subword-tags/README.md
[F472]: llm-fundamentals/00472-subword-lexvote/README.md
[F473]: llm-fundamentals/00473-recsa-sampled/README.md
[F474]: llm-fundamentals/00474-subword-keychain/README.md
[F475]: llm-fundamentals/00475-recsa-nominate/README.md
[F476]: llm-fundamentals/00476-subword-tagtest/README.md
[F477]: llm-fundamentals/00477-subword-edgewidth/README.md
[F478]: llm-fundamentals/00478-subword-lexbank/README.md
[F479]: llm-fundamentals/00479-subword-budgetpost/README.md
[F480]: llm-fundamentals/00480-recsa-layerwise/README.md
[F481]: llm-fundamentals/00481-subword-pairpost/README.md
[F482]: llm-fundamentals/00482-subword-keymetric/README.md
[F483]: llm-fundamentals/00483-subword-silence/README.md
[F484]: llm-fundamentals/00484-subword-edgepack/README.md
[F485]: llm-fundamentals/00485-recsa-onehead/README.md
[F486]: llm-fundamentals/00486-subword-delayread/README.md
[F487]: llm-fundamentals/00487-subword-edgelevel/README.md
[F488]: llm-fundamentals/00488-subword-pairread/README.md
[F489]: llm-fundamentals/00489-recsa-relay/README.md
[F490]: llm-fundamentals/00490-subword-lateaccess/README.md
[F491]: llm-fundamentals/00491-subword-edgemix/README.md
[F492]: llm-fundamentals/00492-recsa-tail/README.md
[F493]: llm-fundamentals/00493-subword-visible/README.md
[F494]: llm-fundamentals/00494-recsa-delegate/README.md
[F495]: llm-fundamentals/00495-recsa-storytime/README.md
[F496]: llm-fundamentals/00496-subword-replay/README.md
[F497]: llm-fundamentals/00497-subword-edgefill/README.md
[F498]: llm-fundamentals/00498-subword-fidelity/README.md
[F499]: llm-fundamentals/00499-recsa-swap/README.md
[F500]: llm-fundamentals/00500-recsa-linebreak/README.md
[F501]: llm-fundamentals/00501-subword-edgepractice/README.md
[F502]: llm-fundamentals/00502-subword-namecheck/README.md
[F503]: llm-fundamentals/00503-recsa-position/README.md
[F504]: llm-fundamentals/00504-recsa-nearest/README.md
[F505]: llm-fundamentals/00505-recsa-frontier/README.md
[F506]: llm-fundamentals/00506-recsa-aging/README.md
[F507]: llm-fundamentals/00507-subword-edgecount/README.md
[F508]: llm-fundamentals/00508-recsa-width/README.md
[F509]: llm-fundamentals/00509-recsa-donor/README.md
[F510]: llm-fundamentals/00510-recsa-reopen/README.md
[F511]: llm-fundamentals/00511-recsa-fixedage/README.md
[F512]: llm-fundamentals/00512-recsa-relocate/README.md
[F513]: llm-fundamentals/00513-recsa-exchange/README.md
[F514]: llm-fundamentals/00514-recsa-confirmage/README.md
[F515]: llm-fundamentals/00515-recsa-closer/README.md
[F516]: llm-fundamentals/00516-recsa-transferage/README.md
[F517]: llm-fundamentals/00517-recsa-permission/README.md
[F518]: llm-fundamentals/00518-recsa-stratify/README.md
[F519]: llm-fundamentals/00519-recsa-diversity/README.md
[F520]: llm-fundamentals/00520-recsa-mining/README.md
[F521]: llm-fundamentals/00521-recsa-trigger/README.md
[F522]: llm-fundamentals/00522-recsa-rerank/README.md
[F523]: llm-fundamentals/00523-recsa-minedread/README.md
[F524]: llm-fundamentals/00524-recsa-utility/README.md
[F525]: llm-fundamentals/00525-recsa-call/README.md
[F526]: llm-fundamentals/00526-recsa-keyprior/README.md
[F527]: llm-fundamentals/00527-recsa-assignment/README.md
[F528]: llm-fundamentals/00528-recsa-openings/README.md
[F529]: llm-fundamentals/00529-recsa-branch/README.md
[F530]: llm-fundamentals/00530-recsa-decoy/README.md
[F531]: llm-fundamentals/00531-recsa-stream/README.md
[F532]: llm-fundamentals/00532-recsa-follow/README.md
[F533]: llm-fundamentals/00533-recsa-branchread/README.md
[F534]: llm-fundamentals/00534-recsa-words/README.md
[F535]: llm-fundamentals/00535-recsa-naturalguard/README.md
[F536]: llm-fundamentals/00536-recsa-reciprocal/README.md
[F537]: llm-fundamentals/00537-recsa-selective/README.md
[F538]: llm-fundamentals/00538-recsa-chain/README.md
[F539]: llm-fundamentals/00539-recsa-visible/README.md
[F540]: llm-fundamentals/00540-recsa-canopy/README.md
[F541]: llm-fundamentals/00541-recsa-floor/README.md
[F542]: llm-fundamentals/00542-recsa-calibration/README.md
[F543]: llm-fundamentals/00543-recsa-continuous/README.md
[F544]: llm-fundamentals/00544-recsa-pointer/README.md
[F545]: llm-fundamentals/00545-recsa-interaction/README.md
[F546]: llm-fundamentals/00546-recsa-sharedprice/README.md
[F547]: llm-fundamentals/00547-recsa-unitkey/README.md
[F548]: llm-fundamentals/00548-recsa-admitted/README.md
[F549]: llm-fundamentals/00549-recsa-repeatread/README.md
[F550]: llm-fundamentals/00550-recsa-fastpost/README.md
[F551]: llm-fundamentals/00551-recsa-finalists/README.md
[F552]: llm-fundamentals/00552-recsa-grid/README.md
[F553]: llm-fundamentals/00553-recsa-streamrank/README.md
[F554]: llm-fundamentals/00554-recsa-reconnect/README.md
[F555]: llm-fundamentals/00555-recsa-blendlist/README.md
[F556]: llm-fundamentals/00556-recsa-nested/README.md
[F557]: llm-fundamentals/00557-recsa-liverank/README.md
[F558]: llm-fundamentals/00558-recsa-protected/README.md
[F559]: llm-fundamentals/00559-recsa-span/README.md
[F560]: llm-fundamentals/00560-recsa-vote/README.md
[F561]: llm-fundamentals/00561-recsa-doublebank/README.md
[F562]: llm-fundamentals/00562-recsa-livepost/README.md
[F563]: llm-fundamentals/00563-recsa-lookback/README.md
[F564]: llm-fundamentals/00564-recsa-phase/README.md
[F565]: llm-fundamentals/00565-recsa-mixcost/README.md
[F566]: llm-fundamentals/00566-recsa-spread/README.md
[F567]: llm-fundamentals/00567-recsa-tape/README.md
[F568]: llm-fundamentals/00568-recsa-headcache/README.md
[F569]: llm-fundamentals/00569-recsa-echo/README.md
[F570]: llm-fundamentals/00570-recsa-backoff/README.md
[F571]: llm-fundamentals/00571-recsa-pairclue/README.md
[F572]: llm-fundamentals/00572-recsa-vspans/README.md
[F573]: llm-fundamentals/00573-recsa-selectread/README.md
[F574]: llm-fundamentals/00574-recsa-warrant/README.md
[F575]: llm-fundamentals/00575-recsa-defer/README.md
[F576]: llm-fundamentals/00576-recsa-secondvalue/README.md
[F577]: llm-fundamentals/00577-recsa-damped/README.md
[F578]: llm-fundamentals/00578-recsa-pairstop/README.md
[F579]: llm-fundamentals/00579-recsa-permute/README.md
[F580]: llm-fundamentals/00580-recsa-firstprior/README.md
[F581]: llm-fundamentals/00581-recsa-alarm/README.md
[F582]: llm-fundamentals/00582-recsa-changeprice/README.md
[F583]: llm-fundamentals/00583-recsa-paircost/README.md
[F584]: llm-fundamentals/00584-recsa-transfergate/README.md
[F585]: llm-fundamentals/00585-recsa-changeclock/README.md
[F586]: llm-fundamentals/00586-recsa-period/README.md
[F587]: llm-fundamentals/00587-recsa-bucket/README.md
[F588]: llm-fundamentals/00588-recsa-wholejoin/README.md
[F589]: llm-fundamentals/00589-recsa-topicjoin/README.md

[V1]: visual-motor-agent/00001-pixel-agent-and-babbling/README.md
[V2]: visual-motor-agent/00002-acting-without-reward/README.md
[V3]: visual-motor-agent/00003-small-targets-drives-coordconv/README.md
[V4]: visual-motor-agent/00004-learning-from-own-plans/README.md
[V5]: visual-motor-agent/00005-one-lifetime-online-learning/README.md
[V6]: visual-motor-agent/00006-basic-next-state-predictor/README.md
[V7]: visual-motor-agent/00007-salience-gated-memory/README.md
[V8]: visual-motor-agent/00008-detached-policy-head/README.md
[V9]: visual-motor-agent/00009-planner-as-teacher/README.md
[V10]: visual-motor-agent/00010-patch-tokens-and-distractors/README.md
[V11]: visual-motor-agent/00011-continual-world/README.md
[V12]: visual-motor-agent/00012-planner-continual-world/README.md
[V13]: visual-motor-agent/00013-drive-changed-weight/README.md
[V14]: visual-motor-agent/00014-unified-patch-transformer/README.md
[V15]: visual-motor-agent/00015-slow-hunger/README.md
[V16]: visual-motor-agent/00016-target-architecture/README.md
[V17]: visual-motor-agent/00017-poison-click/README.md
[V18]: visual-motor-agent/00018-additive-poison-bodies/README.md
[V19]: visual-motor-agent/00019-universal-model/README.md
[V20]: visual-motor-agent/00020-gray-texture-dots/README.md
[V21]: visual-motor-agent/00021-longer-lifetime/README.md
[V22]: visual-motor-agent/00022-surprise-gated-memory/README.md
[V23]: visual-motor-agent/00023-instinct-lookahead/README.md
[V24]: visual-motor-agent/00024-gated-memory-equal-size/README.md
[V25]: visual-motor-agent/00025-long-life-memory/README.md
[V26]: visual-motor-agent/00026-text-world/README.md
[V27]: visual-motor-agent/00027-one-hot-control/README.md
[V28]: visual-motor-agent/00028-text-data-test/README.md
[V29]: visual-motor-agent/00029-ablation-ladder/README.md
[V30]: visual-motor-agent/00030-bin-embedding-input/README.md
[V31]: visual-motor-agent/00031-long-life-bin-input/README.md
[V32]: visual-motor-agent/00032-self-forcing/README.md
[V33]: visual-motor-agent/00033-text-dream/README.md
[V34]: visual-motor-agent/00034-text-self-forcing/README.md
[V35]: visual-motor-agent/00035-touch-world/README.md
[V36]: visual-motor-agent/00036-touch-world-egocentric/README.md
[V37]: visual-motor-agent/00037-attention-regions/README.md
[V38]: visual-motor-agent/00038-local-learning-stack/README.md
[V39]: visual-motor-agent/00039-checker-attention/README.md
[V40]: visual-motor-agent/00040-hierarchical-attention/README.md
[V41]: visual-motor-agent/00041-pyramid-attention/README.md
[V42]: visual-motor-agent/00042-summary-thumbnails/README.md
[V43]: visual-motor-agent/00043-square-poison/README.md
[V44]: visual-motor-agent/00044-checker-cells/README.md
[V45]: visual-motor-agent/00045-slot-positions/README.md
[V46]: visual-motor-agent/00046-summary-only-text/README.md
[V47]: visual-motor-agent/00047-pyramid-halves/README.md
[V49]: visual-motor-agent/00049-separate-halves/README.md
[V50]: visual-motor-agent/00050-summary-windows/README.md
[V51]: visual-motor-agent/00051-pieces-one-body/README.md
[V52]: visual-motor-agent/00052-no-overlap-council/README.md
[V53]: visual-motor-agent/00053-turn-cost/README.md
[V54]: visual-motor-agent/00054-age-key-ring/README.md
[V55]: visual-motor-agent/00055-more-seeds/README.md
[V56]: visual-motor-agent/00056-thought-world/README.md
[V57]: visual-motor-agent/00057-delayed-cue/README.md
[V58]: visual-motor-agent/00058-model-size/README.md
[V59]: visual-motor-agent/00059-mujoco-car/README.md
[V60]: visual-motor-agent/00060-dense-car/README.md
[V61]: visual-motor-agent/00061-slow-tick-car/README.md
[V62]: visual-motor-agent/00062-forward-car/README.md
[V63]: visual-motor-agent/00063-selection-rules/README.md
[V64]: visual-motor-agent/00064-sixteen-pieces/README.md
[V65]: visual-motor-agent/00065-sixty-four-pieces/README.md
[V66]: visual-motor-agent/00066-value-channels/README.md
[V67]: visual-motor-agent/00067-shared-tables/README.md
[V68]: visual-motor-agent/00068-mimic-text/README.md
[V69]: visual-motor-agent/00069-long-life-pieces/README.md
[V70]: visual-motor-agent/00070-two-senses/README.md
[V71]: visual-motor-agent/00071-hunger-ahead/README.md
[V72]: visual-motor-agent/00072-big-world/README.md
[V73]: visual-motor-agent/00073-log-summaries/README.md
[V74]: visual-motor-agent/00074-clogged-channels/README.md
[V75]: visual-motor-agent/00075-clogged-acting/README.md
[V76]: visual-motor-agent/00076-white-noise/README.md
[V77]: visual-motor-agent/00077-input-noise/README.md
[V78]: visual-motor-agent/00078-outage/README.md
[V79]: visual-motor-agent/00079-outage-four/README.md
[V80]: visual-motor-agent/00080-delayed-copies/README.md
[V81]: visual-motor-agent/00081-hidden-food/README.md
[V82]: visual-motor-agent/00082-context-length/README.md
[V83]: visual-motor-agent/00083-food-hides-gradually/README.md
[V84]: visual-motor-agent/00084-model-size/README.md
[V85]: visual-motor-agent/00085-value-bootstrap/README.md
[V86]: visual-motor-agent/00086-value-depth/README.md
[V87]: visual-motor-agent/00087-value-refresh/README.md
[V88]: visual-motor-agent/00088-value-refresh-depth/README.md
[V89]: visual-motor-agent/00089-value-scale/README.md
[V90]: visual-motor-agent/00090-big-world-depth/README.md
[V91]: visual-motor-agent/00091-world-larger-than-view/README.md
[V92]: visual-motor-agent/00092-context-in-the-window/README.md
[V93]: visual-motor-agent/00093-state-across-windows/README.md
[V94]: visual-motor-agent/00094-flexible-layer/README.md
[V95]: visual-motor-agent/00095-inertia-world/README.md
[V96]: visual-motor-agent/00096-instinct-horizon/README.md
[V97]: visual-motor-agent/00097-meal-label/README.md
[V98]: visual-motor-agent/00098-stored-label/README.md
[V99]: visual-motor-agent/00099-full-dose/README.md
[V100]: visual-motor-agent/00100-relabeled-label/README.md
[V101]: visual-motor-agent/00101-candidate-temperature/README.md
[V102]: visual-motor-agent/00102-forecast-panels/README.md
[V103]: visual-motor-agent/00103-breakout/README.md
[V104]: visual-motor-agent/00104-breakout-bricks/README.md
[V105]: visual-motor-agent/00105-blind-spot/README.md
[V106]: visual-motor-agent/00106-blind-spot-teacher/README.md
[V107]: visual-motor-agent/00107-breakout-paddle-food/README.md
[V108]: visual-motor-agent/00108-learned-baselines/README.md
[V109]: visual-motor-agent/00109-breakout-long-life/README.md
[V110]: visual-motor-agent/00110-replay-ratio/README.md
[V111]: visual-motor-agent/00111-long-horizon-bricks/README.md
[V112]: visual-motor-agent/00112-dreamer-short-horizon/README.md
[V113]: visual-motor-agent/00113-replay-ratio-temp/README.md
[V114]: visual-motor-agent/00114-dream-lookahead/README.md
[V115]: visual-motor-agent/00115-policy-gradient-actor/README.md
[V116]: visual-motor-agent/00116-why-it-misses/README.md
[V117]: visual-motor-agent/00117-two-worlds/README.md
[V118]: visual-motor-agent/00118-action-repeat/README.md
[V119]: visual-motor-agent/00119-watching-worlds/README.md
[V120]: visual-motor-agent/00120-one-transformer/README.md
[V121]: visual-motor-agent/00121-self-forcing-watching/README.md
[V122]: visual-motor-agent/00122-long-lives/README.md
[V123]: visual-motor-agent/00123-mixed-frames/README.md
[V124]: visual-motor-agent/00124-mix-shares/README.md
[V125]: visual-motor-agent/00125-dream-dice/README.md
[V126]: visual-motor-agent/00126-never-sees/README.md
[V127]: visual-motor-agent/00127-clock-input/README.md
[V128]: visual-motor-agent/00128-only-dreams/README.md
[V129]: visual-motor-agent/00129-few-real-pixels/README.md
[V130]: visual-motor-agent/00130-fast-weights-blind/README.md
[V131]: visual-motor-agent/00131-learnable-tokens/README.md
[V132]: visual-motor-agent/00132-tokens-corrected-once/README.md
[V133]: visual-motor-agent/00133-predicted-corrections/README.md
[V134]: visual-motor-agent/00134-frame-codes/README.md
[V135]: visual-motor-agent/00135-discrete-frame-codes/README.md
[V136]: visual-motor-agent/00136-rounded-codes-picture-error/README.md
[V137]: visual-motor-agent/00137-disc-course-precision/README.md
[V138]: visual-motor-agent/00138-loss-on-dreamed-ticks/README.md
[V139]: visual-motor-agent/00139-dreamed-ticks-universal/README.md
[V140]: visual-motor-agent/00140-dream-cnn/README.md
[V141]: visual-motor-agent/00141-slow-world/README.md
[V142]: visual-motor-agent/00142-slow-longer-life/README.md
[V143]: visual-motor-agent/00143-slow-which-window/README.md
[V144]: visual-motor-agent/00144-slow-transformer-plateau/README.md
[V145]: visual-motor-agent/00145-slow-transformer-longer/README.md
[V146]: visual-motor-agent/00146-attention-tube/README.md
[V147]: visual-motor-agent/00147-movement-tokens/README.md
[V148]: visual-motor-agent/00148-movement-code-full-speed/README.md
[V149]: visual-motor-agent/00149-one-net-both-ways/README.md
[V150]: visual-motor-agent/00150-movement-image/README.md
[V151]: visual-motor-agent/00151-x-net/README.md
[V152]: visual-motor-agent/00152-carried-state/README.md
[V153]: visual-motor-agent/00153-variety-of-discs/README.md
[V154]: visual-motor-agent/00154-frames-at-once/README.md
[V155]: visual-motor-agent/00155-block-at-equal-time/README.md
[V156]: visual-motor-agent/00156-video-prediction/README.md
[V157]: visual-motor-agent/00157-one-frame-joint/README.md
[V158]: visual-motor-agent/00158-eight-frame-joint/README.md
[V159]: visual-motor-agent/00159-long-clips/README.md
[V160]: visual-motor-agent/00160-two-blocks/README.md
[V161]: visual-motor-agent/00161-forecast-length/README.md
[V162]: visual-motor-agent/00162-iterative-refinement/README.md
[V163]: visual-motor-agent/00163-second-decoder/README.md
[V164]: visual-motor-agent/00164-pretrain/README.md
[V165]: visual-motor-agent/00165-progressive/README.md
[V166]: visual-motor-agent/00166-spatial-compression/README.md
[V167]: visual-motor-agent/00167-input-regularization/README.md
[V168]: visual-motor-agent/00168-persistent-tokens/README.md
[V169]: visual-motor-agent/00169-camera-input/README.md
[V170]: visual-motor-agent/00170-two-worlds/README.md
[V171]: visual-motor-agent/00171-court-length/README.md
[V172]: visual-motor-agent/00172-court-refinement/README.md
[V173]: visual-motor-agent/00173-court-decoder/README.md
[V174]: visual-motor-agent/00174-court-pretrain/README.md
[V175]: visual-motor-agent/00175-court-feedback/README.md
[V176]: visual-motor-agent/00176-court-grid/README.md
[V177]: visual-motor-agent/00177-court-regularization/README.md
[V178]: visual-motor-agent/00178-court-memory/README.md
[V179]: visual-motor-agent/00179-court-camera/README.md
[V180]: visual-motor-agent/00180-long-mask/README.md
[V181]: visual-motor-agent/00181-mask-refine/README.md
[V182]: visual-motor-agent/00182-drift/README.md
[V183]: visual-motor-agent/00183-consistency/README.md
[V184]: visual-motor-agent/00184-dual-rate/README.md
[V185]: visual-motor-agent/00185-memory-roll/README.md
[V186]: visual-motor-agent/00186-shared-mask/README.md
[V187]: visual-motor-agent/00187-rehearsal/README.md
[V188]: visual-motor-agent/00188-history/README.md
[V189]: visual-motor-agent/00189-futures/README.md
[V190]: visual-motor-agent/00190-fast-consolidation/README.md
[V191]: visual-motor-agent/00191-gate/README.md
[V192]: visual-motor-agent/00192-switch-gate/README.md
[V193]: visual-motor-agent/00193-cadence/README.md
[V194]: visual-motor-agent/00194-parts/README.md
[V195]: visual-motor-agent/00195-compressed/README.md
[V196]: visual-motor-agent/00196-returns/README.md
[V197]: visual-motor-agent/00197-fixed-mask/README.md
[V198]: visual-motor-agent/00198-alternating-mask/README.md
[V199]: visual-motor-agent/00199-routed-mask/README.md
[V200]: visual-motor-agent/00200-automatic-mask/README.md
[V201]: visual-motor-agent/00201-learning-mask/README.md
[V202]: visual-motor-agent/00202-energy/README.md
[V203]: visual-motor-agent/00203-joint-long/README.md
[V204]: visual-motor-agent/00204-recruit/README.md
[V205]: visual-motor-agent/00205-spare/README.md
[V206]: visual-motor-agent/00206-sparse-routing/README.md
[V207]: visual-motor-agent/00207-composite/README.md
[V208]: visual-motor-agent/00208-motion/README.md
[V209]: visual-motor-agent/00209-cooperation/README.md
[V210]: visual-motor-agent/00210-shuffle/README.md
[V211]: visual-motor-agent/00211-correction/README.md
[V212]: visual-motor-agent/00212-latest/README.md
[V213]: visual-motor-agent/00213-slow/README.md
[V214]: visual-motor-agent/00214-twenty/README.md
[V215]: visual-motor-agent/00215-random/README.md
[V216]: visual-motor-agent/00216-long-bank/README.md
[V217]: visual-motor-agent/00217-clock/README.md
[V218]: visual-motor-agent/00218-challenge/README.md
[V219]: visual-motor-agent/00219-print/README.md
[V220]: visual-motor-agent/00220-pages/README.md
[V221]: visual-motor-agent/00221-width/README.md
[V222]: visual-motor-agent/00222-duration/README.md
[V223]: visual-motor-agent/00223-four/README.md
[V224]: visual-motor-agent/00224-folio/README.md
[V225]: visual-motor-agent/00225-hold/README.md
[V226]: visual-motor-agent/00226-shift/README.md
[V227]: visual-motor-agent/00227-symbols/README.md
[V228]: visual-motor-agent/00228-reverse/README.md
[V229]: visual-motor-agent/00229-alternate/README.md
[V230]: visual-motor-agent/00230-long-alternation/README.md
[V231]: visual-motor-agent/00231-interleave/README.md
[V232]: visual-motor-agent/00232-gap-480k/README.md
[V233]: visual-motor-agent/00233-gap-192k/README.md
[V234]: visual-motor-agent/00234-visits-4000/README.md
[V235]: visual-motor-agent/00235-visits-24000/README.md
[V236]: visual-motor-agent/00236-irregular/README.md
[V237]: visual-motor-agent/00237-memory/README.md
[V238]: visual-motor-agent/00238-extended-ordinary/README.md
[V239]: visual-motor-agent/00239-extended-consolidating/README.md
[V240]: visual-motor-agent/00240-substitution/README.md
[V241]: visual-motor-agent/00241-discs/README.md
[V242]: visual-motor-agent/00242-recall/README.md
[V243]: visual-motor-agent/00243-reverse-gap/README.md
[V244]: visual-motor-agent/00244-reminders/README.md
[V245]: visual-motor-agent/00245-restore/README.md
[V246]: visual-motor-agent/00246-replay/README.md
[V247]: visual-motor-agent/00247-consolidate/README.md
[V248]: visual-motor-agent/00248-long-gap/README.md
[V249]: visual-motor-agent/00249-quarter/README.md
[V250]: visual-motor-agent/00250-third-rule/README.md
[V251]: visual-motor-agent/00251-dual-replay/README.md
[V252]: visual-motor-agent/00252-long-dual/README.md
[V253]: visual-motor-agent/00253-rehearse/README.md
[V254]: visual-motor-agent/00254-quarter-replay/README.md
[V255]: visual-motor-agent/00255-adaptive/README.md
[V256]: visual-motor-agent/00256-long-replay/README.md
[V257]: visual-motor-agent/00257-recovery/README.md
[V258]: visual-motor-agent/00258-no-replay/README.md
[V259]: visual-motor-agent/00259-half-replay/README.md
[V260]: visual-motor-agent/00260-eighth/README.md
[V261]: visual-motor-agent/00261-fourth/README.md
[V262]: visual-motor-agent/00262-dream/README.md
[V263]: visual-motor-agent/00263-fragments/README.md
[V264]: visual-motor-agent/00264-routing/README.md
[V265]: visual-motor-agent/00265-priming/README.md
[V266]: visual-motor-agent/00266-loop/README.md
[V267]: visual-motor-agent/00267-reserve/README.md
[V268]: visual-motor-agent/00268-reset/README.md
[V269]: visual-motor-agent/00269-start/README.md
[V270]: visual-motor-agent/00270-stream/README.md
[V271]: visual-motor-agent/00271-hidden/README.md
[V272]: visual-motor-agent/00272-confirm/README.md
[V273]: visual-motor-agent/00273-bursts/README.md
[V274]: visual-motor-agent/00274-band/README.md
[V275]: visual-motor-agent/00275-three/README.md
[V276]: visual-motor-agent/00276-draws/README.md
[V277]: visual-motor-agent/00277-persistence/README.md
[V278]: visual-motor-agent/00278-provisional/README.md
[V279]: visual-motor-agent/00279-suffix/README.md
[V280]: visual-motor-agent/00280-assignment/README.md
[V281]: visual-motor-agent/00281-third-copy/README.md
[V282]: visual-motor-agent/00282-crossing/README.md
[V283]: visual-motor-agent/00283-alignment/README.md
[V284]: visual-motor-agent/00284-midpoint/README.md
[V285]: visual-motor-agent/00285-margin/README.md
[V286]: visual-motor-agent/00286-events/README.md
[V287]: visual-motor-agent/00287-vectors/README.md
[V288]: visual-motor-agent/00288-interval/README.md
[V289]: visual-motor-agent/00289-keys/README.md
[V290]: visual-motor-agent/00290-spread/README.md
[V291]: visual-motor-agent/00291-writers/README.md
[V292]: visual-motor-agent/00292-centering/README.md
[V293]: visual-motor-agent/00293-surprise/README.md
[V294]: visual-motor-agent/00294-rates/README.md
[V295]: visual-motor-agent/00295-packed/README.md
[V296]: visual-motor-agent/00296-handoffs/README.md
[V297]: visual-motor-agent/00297-transitions/README.md
[V298]: visual-motor-agent/00298-radius/README.md
[V299]: visual-motor-agent/00299-familiarity/README.md
[V300]: visual-motor-agent/00300-envelope/README.md
[V301]: visual-motor-agent/00301-window/README.md
[V302]: visual-motor-agent/00302-reorder/README.md
[V303]: visual-motor-agent/00303-consensus/README.md
[V304]: visual-motor-agent/00304-reassign/README.md
[V305]: visual-motor-agent/00305-tempo/README.md
[V306]: visual-motor-agent/00306-unbroken/README.md
[V307]: visual-motor-agent/00307-patience/README.md
[V308]: visual-motor-agent/00308-probation/README.md
[V309]: visual-motor-agent/00309-entry/README.md
[V310]: visual-motor-agent/00310-ongoing/README.md
[V311]: visual-motor-agent/00311-retime/README.md
[V312]: visual-motor-agent/00312-aligned/README.md
[V313]: visual-motor-agent/00313-drift/README.md
[V314]: visual-motor-agent/00314-selective/README.md
[V315]: visual-motor-agent/00315-steady/README.md
[V316]: visual-motor-agent/00316-second-stream/README.md
[V317]: visual-motor-agent/00317-absence/README.md
[V318]: visual-motor-agent/00318-competition/README.md
[V319]: visual-motor-agent/00319-breakout/README.md
[V320]: visual-motor-agent/00320-veto/README.md
[V321]: visual-motor-agent/00321-vacant/README.md
[V322]: visual-motor-agent/00322-synapse/README.md
[V323]: visual-motor-agent/00323-bound/README.md
[V324]: visual-motor-agent/00324-reserve/README.md
[V325]: visual-motor-agent/00325-tolerance/README.md
[V326]: visual-motor-agent/00326-retire/README.md
[V327]: visual-motor-agent/00327-return/README.md
[V328]: visual-motor-agent/00328-buffer/README.md
[V329]: visual-motor-agent/00329-twokeys/README.md
[V330]: visual-motor-agent/00330-contest/README.md
[V331]: visual-motor-agent/00331-distill/README.md
[V332]: visual-motor-agent/00332-fresh/README.md
[V333]: visual-motor-agent/00333-interleave/README.md
[V334]: visual-motor-agent/00334-radiusread/README.md
[V335]: visual-motor-agent/00335-offset/README.md
[V336]: visual-motor-agent/00336-cede/README.md
[V337]: visual-motor-agent/00337-relative/README.md
[V338]: visual-motor-agent/00338-circuit/README.md
[V339]: visual-motor-agent/00339-nearby/README.md
[V340]: visual-motor-agent/00340-repack/README.md
[V341]: visual-motor-agent/00341-resident/README.md
[V342]: visual-motor-agent/00342-inherit/README.md
[V343]: visual-motor-agent/00343-guard/README.md
[V344]: visual-motor-agent/00344-intact/README.md
[V345]: visual-motor-agent/00345-temper/README.md
[V346]: visual-motor-agent/00346-moments/README.md
[V347]: visual-motor-agent/00347-decoy/README.md
[V348]: visual-motor-agent/00348-cohere/README.md
[V349]: visual-motor-agent/00349-uneven/README.md
[V350]: visual-motor-agent/00350-shuffles/README.md
[V351]: visual-motor-agent/00351-journey/README.md
[V352]: visual-motor-agent/00352-motiongate/README.md
[V353]: visual-motor-agent/00353-isolate/README.md
[V354]: visual-motor-agent/00354-shortstay/README.md
[V355]: visual-motor-agent/00355-scramble/README.md
[V356]: visual-motor-agent/00356-smooth/README.md
[V357]: visual-motor-agent/00357-presplit/README.md
[V358]: visual-motor-agent/00358-peak/README.md
[V359]: visual-motor-agent/00359-twice/README.md
[V360]: visual-motor-agent/00360-recover/README.md
[V361]: visual-motor-agent/00361-arrivals/README.md
[V362]: visual-motor-agent/00362-sooner/README.md
[V363]: visual-motor-agent/00363-seventh/README.md
[V364]: visual-motor-agent/00364-sevenback/README.md
[V365]: visual-motor-agent/00365-ratepair/README.md
[V366]: visual-motor-agent/00366-firstfour/README.md
[V367]: visual-motor-agent/00367-five/README.md
[V368]: visual-motor-agent/00368-dstart/README.md
[V369]: visual-motor-agent/00369-threeskills/README.md
[V370]: visual-motor-agent/00370-fivegap/README.md
[V371]: visual-motor-agent/00371-distinctfive/README.md
[V372]: visual-motor-agent/00372-livefive/README.md
[V373]: visual-motor-agent/00373-liveagain/README.md
[V374]: visual-motor-agent/00374-alarmgap/README.md
[V375]: visual-motor-agent/00375-livepause/README.md
[V376]: visual-motor-agent/00376-livecool/README.md
[V377]: visual-motor-agent/00377-liveonce/README.md
[V378]: visual-motor-agent/00378-blindfive/README.md
[V379]: visual-motor-agent/00379-coolagain/README.md
[V380]: visual-motor-agent/00380-freshfive/README.md
[V381]: visual-motor-agent/00381-onceagain/README.md
[V382]: visual-motor-agent/00382-lateonce/README.md
[V383]: visual-motor-agent/00383-oncefresh/README.md
[V384]: visual-motor-agent/00384-blindonce/README.md
[V385]: visual-motor-agent/00385-strideeight/README.md
[V386]: visual-motor-agent/00386-sparegap/README.md
[V387]: visual-motor-agent/00387-fiveatlas/README.md
[V388]: visual-motor-agent/00388-readfive/README.md
[V389]: visual-motor-agent/00389-livecost/README.md
[V390]: visual-motor-agent/00390-lagfive/README.md
[V391]: visual-motor-agent/00391-tencontest/README.md
[V392]: visual-motor-agent/00392-cliptime/README.md
[V393]: visual-motor-agent/00393-patchvote/README.md
[V394]: visual-motor-agent/00394-motiontime/README.md
[V395]: visual-motor-agent/00395-driftmap/README.md
[V396]: visual-motor-agent/00396-patchlearn/README.md
[V397]: visual-motor-agent/00397-tilemix/README.md
[V398]: visual-motor-agent/00398-tileratio/README.md
[V399]: visual-motor-agent/00399-tilelife/README.md
[V400]: visual-motor-agent/00400-newcomer/README.md
[V401]: visual-motor-agent/00401-thirdworld/README.md
[V402]: visual-motor-agent/00402-longthird/README.md
[V403]: visual-motor-agent/00403-salience/README.md
[V404]: visual-motor-agent/00404-ratecontrol/README.md
[V405]: visual-motor-agent/00405-writebudget/README.md
[V406]: visual-motor-agent/00406-longabsence/README.md
[V407]: visual-motor-agent/00407-cursor/README.md
[V408]: visual-motor-agent/00408-cursor-switch/README.md
[V409]: visual-motor-agent/00409-cursor-return/README.md
[V410]: visual-motor-agent/00410-cursor-rates/README.md
[V411]: visual-motor-agent/00411-cursor-squares/README.md
[V412]: visual-motor-agent/00412-direction-probe/README.md
[V413]: visual-motor-agent/00413-direction-center/README.md
[V414]: visual-motor-agent/00414-double-depth/README.md
[V415]: visual-motor-agent/00415-growth-rates/README.md
[V416]: visual-motor-agent/00416-grow-again/README.md
[V417]: visual-motor-agent/00417-cursor-width/README.md
[V418]: visual-motor-agent/00418-cursor-million/README.md
[V419]: visual-motor-agent/00419-self-play/README.md
[V420]: visual-motor-agent/00420-cursor-loops/README.md
[V421]: visual-motor-agent/00421-cursor-familiarity/README.md
[V422]: visual-motor-agent/00422-cursor-obstacles/README.md
[V423]: visual-motor-agent/00423-visible-practice/README.md
[V424]: visual-motor-agent/00424-click-boost/README.md
[V425]: visual-motor-agent/00425-eligibility/README.md
[V426]: visual-motor-agent/00426-temperature/README.md
[V427]: visual-motor-agent/00427-on-repeat/README.md
[V428]: visual-motor-agent/00428-click-dip/README.md
[V429]: visual-motor-agent/00429-teachers/README.md
[V430]: visual-motor-agent/00430-mean-penalty/README.md
[V431]: visual-motor-agent/00431-cold-teachers/README.md
[V432]: visual-motor-agent/00432-long-teachers/README.md
[V433]: visual-motor-agent/00433-detour-context/README.md
[V434]: visual-motor-agent/00434-soft-ramp/README.md
[V435]: visual-motor-agent/00435-grown-practice/README.md
[V436]: visual-motor-agent/00436-dream-horizon/README.md
[V437]: visual-motor-agent/00437-board-vision/README.md
[V438]: visual-motor-agent/00438-vision-loop/README.md
[V439]: visual-motor-agent/00439-many-obstacles/README.md
[V440]: visual-motor-agent/00440-command-texture/README.md
[V441]: visual-motor-agent/00441-flat-feedback/README.md
[V442]: visual-motor-agent/00442-two-pass-vision/README.md
[V443]: visual-motor-agent/00443-pass-depth/README.md
[V444]: visual-motor-agent/00444-moving-board/README.md
[V445]: visual-motor-agent/00445-eight-moves/README.md
[V446]: visual-motor-agent/00446-wan-vision/README.md
[V447]: visual-motor-agent/00447-frozen-eight/README.md
[V448]: visual-motor-agent/00448-maze-moves/README.md
[V449]: visual-motor-agent/00449-maze-temperature/README.md
[V450]: visual-motor-agent/00450-paired-vision/README.md
[V451]: visual-motor-agent/00451-paired-vision-tuning/README.md
[V452]: visual-motor-agent/00452-paired-moves/README.md
[V453]: visual-motor-agent/00453-wall-moves/README.md
[V454]: visual-motor-agent/00454-long-dreams/README.md
[V455]: visual-motor-agent/00455-wan-cursor/README.md
[V456]: visual-motor-agent/00456-wan-scale/README.md
[V457]: visual-motor-agent/00457-wan-middle/README.md
[V458]: visual-motor-agent/00458-wan-discs/README.md
[V459]: visual-motor-agent/00459-maze-veto/README.md
[V460]: visual-motor-agent/00460-maze-five/README.md
[V461]: visual-motor-agent/00461-maze-paths/README.md
[V462]: visual-motor-agent/00462-maze-value/README.md
[V463]: visual-motor-agent/00463-live-maze/README.md
[V464]: visual-motor-agent/00464-maze-teacher/README.md
[V465]: visual-motor-agent/00465-long-mentor/README.md
[V466]: visual-motor-agent/00466-random-directions/README.md
[V467]: visual-motor-agent/00467-board-queries/README.md
[V468]: visual-motor-agent/00468-double-queries/README.md
[V469]: visual-motor-agent/00469-dream-reliability/README.md
[V470]: visual-motor-agent/00470-midgame-dreams/README.md
[V471]: visual-motor-agent/00471-dream-lessons/README.md
[V472]: visual-motor-agent/00472-code-distance/README.md
[V473]: visual-motor-agent/00473-latent-dreams/README.md
[V474]: visual-motor-agent/00474-route-value/README.md
[V475]: visual-motor-agent/00475-dream-planner/README.md
[V476]: visual-motor-agent/00476-moving-target/README.md
[V477]: visual-motor-agent/00477-control-switch/README.md
[V478]: visual-motor-agent/00478-command-adapter/README.md
[V479]: visual-motor-agent/00479-equal-lamps/README.md
[V480]: visual-motor-agent/00480-centered-lamps/README.md
[V481]: visual-motor-agent/00481-second-rule/README.md
[V482]: visual-motor-agent/00482-vision-drift/README.md
[V483]: visual-motor-agent/00483-slow-vision/README.md
[V484]: visual-motor-agent/00484-visual-choice/README.md
[V485]: visual-motor-agent/00485-visual-range/README.md
[V486]: visual-motor-agent/00486-cursor-memory/README.md
[V487]: visual-motor-agent/00487-cursor-patches/README.md
[V488]: visual-motor-agent/00488-cursor-flash/README.md
[V489]: visual-motor-agent/00489-cursor-index/README.md
[F590]: llm-fundamentals/00590-memory-reader/README.md
[F591]: llm-fundamentals/00591-memory-bridge/README.md
[F592]: llm-fundamentals/00592-memory-ground/README.md
[F593]: llm-fundamentals/00593-memory-transfer/README.md
[F594]: llm-fundamentals/00594-memory-objective/README.md
[F595]: llm-fundamentals/00595-memory-reuse/README.md
[F596]: llm-fundamentals/00596-memory-covariance/README.md
[F597]: llm-fundamentals/00597-memory-index/README.md
[F598]: llm-fundamentals/00598-memory-recall/README.md
[F599]: llm-fundamentals/00599-memory-repair/README.md
[F600]: llm-fundamentals/00600-memory-width/README.md
[F601]: llm-fundamentals/00601-memory-insufficient/README.md
[F602]: llm-fundamentals/00602-memory-transfer-roles/README.md

[F603]: llm-fundamentals/00603-memory-transfer-history/README.md

[F604]: llm-fundamentals/00604-memory-reader-choices/README.md

[F605]: llm-fundamentals/00605-memory-role-display/README.md

[F606]: llm-fundamentals/00606-memory-question-program/README.md

[F607]: llm-fundamentals/00607-memory-concrete-queries/README.md

[F608]: llm-fundamentals/00608-memory-reading/README.md

[F609]: llm-fundamentals/00609-memory-note-rank/README.md

[F610]: llm-fundamentals/00610-memory-pickup/README.md
[F611]: llm-fundamentals/00611-associative-memory/README.md
[F612]: llm-fundamentals/00612-e5-retrieval/README.md
[F613]: llm-fundamentals/00613-e5-tree/README.md
[F614]: llm-fundamentals/00614-e5-pairs/README.md
[F615]: llm-fundamentals/00615-e5-short/README.md
[F616]: llm-fundamentals/00616-e5-direct/README.md
[F617]: llm-fundamentals/00617-e5-parents/README.md
[F618]: llm-fundamentals/00618-e5-octets/README.md
[F619]: llm-fundamentals/00619-e5-routing/README.md
[F620]: llm-fundamentals/00620-e5-geometry/README.md
[F621]: llm-fundamentals/00621-e5-repair/README.md
[F622]: llm-fundamentals/00622-e5-middle/README.md
[F623]: llm-fundamentals/00623-e5-budget/README.md
[F624]: llm-fundamentals/00624-e5-growth/README.md
[F625]: llm-fundamentals/00625-e5-latent/README.md
[F626]: llm-fundamentals/00626-e5-links/README.md
[F627]: llm-fundamentals/00627-e5-reader/README.md
[F628]: llm-fundamentals/00628-e5-bridge/README.md
[F629]: llm-fundamentals/00629-e5-explicit/README.md
[F630]: llm-fundamentals/00630-e5-prefix/README.md
[F631]: llm-fundamentals/00631-e5-graph/README.md
[F632]: llm-fundamentals/00632-e5-dual/README.md
[F633]: llm-fundamentals/00633-e5-second/README.md
[F634]: llm-fundamentals/00634-e5-codes/README.md
[F635]: llm-fundamentals/00635-e5-rolecodes/README.md
[F636]: llm-fundamentals/00636-e5-drift/README.md
[F637]: llm-fundamentals/00637-e5-moments/README.md
[F638]: llm-fundamentals/00638-e5-lexical/README.md
[F639]: llm-fundamentals/00639-e5-cap/README.md
[F640]: llm-fundamentals/00640-e5-placement/README.md
[F641]: llm-fundamentals/00641-e5-vocab/README.md
[F642]: llm-fundamentals/00642-e5-edge/README.md
[F643]: llm-fundamentals/00643-e5-continue/README.md
[F644]: llm-fundamentals/00644-e5-canonical/README.md
[F645]: llm-fundamentals/00645-e5-expand/README.md
[F646]: llm-fundamentals/00646-e5-acquire/README.md
[F647]: llm-fundamentals/00647-e5-certify/README.md
[F648]: llm-fundamentals/00648-e5-colors/README.md
[F649]: llm-fundamentals/00649-e5-pending/README.md
[F650]: llm-fundamentals/00650-e5-actors/README.md
[F651]: llm-fundamentals/00651-e5-identity/README.md
[F652]: llm-fundamentals/00652-e5-deferred/README.md
[F653]: llm-fundamentals/00653-e5-folded/README.md
[F654]: llm-fundamentals/00654-e5-persist/README.md
[F655]: llm-fundamentals/00655-e5-walk/README.md
[F656]: llm-fundamentals/00656-e5-mixed/README.md
[F657]: llm-fundamentals/00657-e5-stages/README.md
[F658]: llm-fundamentals/00658-e5-quant/README.md
[F659]: llm-fundamentals/00659-e5-slots/README.md
[F660]: llm-fundamentals/00660-e5-held/README.md
[F661]: llm-fundamentals/00661-e5-orders/README.md
[F662]: llm-fundamentals/00662-e5-cues/README.md
[F663]: llm-fundamentals/00663-e5-six/README.md
[F664]: llm-fundamentals/00664-e5-partners/README.md
[F665]: llm-fundamentals/00665-e5-confirm/README.md
[F666]: llm-fundamentals/00666-e5-absent/README.md
[F667]: llm-fundamentals/00667-e5-colorcheck/README.md
[F668]: llm-fundamentals/00668-event-roles/README.md
[F669]: llm-fundamentals/00669-event-geometry/README.md
[F670]: llm-fundamentals/00670-event-writer/README.md
[F671]: llm-fundamentals/00671-event-features/README.md
[F672]: llm-fundamentals/00672-event-pointer/README.md
[F673]: llm-fundamentals/00673-event-fusion/README.md
[F674]: llm-fundamentals/00674-event-confirm/README.md
[F675]: llm-fundamentals/00675-event-windows/README.md
[F676]: llm-fundamentals/00676-event-duo/README.md
[F677]: llm-fundamentals/00677-event-spacing/README.md
[F678]: llm-fundamentals/00678-s4-probe/README.md
[F679]: llm-fundamentals/00679-s4-objectives/README.md
[F680]: llm-fundamentals/00680-s4-readers/README.md
