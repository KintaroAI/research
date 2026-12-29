# c/00119 · Can a protected selector learn two changed symbol meanings?

**Complete · 2026-12-29** · Source `c/00119` (`e82985e2`) · [Plan](../tasks/00110-selector-swap.md) (`ad55572e`) · [Runner](../dev/selector_swap.py) · [Makefile](Makefile)

**The slower selector failed on all four starts.** After the
two top symbols traded meanings, the slower selector learned one
new address on two starts and neither on the other two by 480
updates. Three starts also lost an untouched address during
training. The ordinary rate failed to learn both on any start.
In [C118](../00118-selector-rate/README.md), the slower rate
kept every address on the same first 192 practice questions
with their original symbol meanings.

**The feedback identified the change.** A control that allowed
any permutation of the four outputs recovered the correct one
after the first question with 256 labels. It kept both untouched
addresses throughout. Restarting the neural selector recovered
the new mapping on every start by 480 but disrupted the
untouched symbols during training.

[Replay the symbols and try the 24 keys](/home/user/data/research/column/exp_00119/001_selector_swap/comparison.html) · [Results by start](/home/user/data/research/column/exp_00119/001_selector_swap/summary.json) · [Independent numerical reconstruction](/home/user/data/research/column/exp_00119/001_selector_swap/run_verified.json)

| Method | Acquired at 192 | Protected through 192 | Acquired at 480 | Protected through 480 |
|---|---:|---:|---:|---:|
| Frozen | 0/4 | 4/4 | 0/4 | 4/4 |
| Standard | 0/4 | 0/4 | 0/4 | 0/4 |
| Small | 0/4 | 1/4 | 0/4 | 1/4 |
| Restart | 0/4 | 0/4 | 4/4 | 0/4 |
| Rekey | 4/4 | 4/4 | 4/4 | 4/4 |

The primary test required both acquisition and protection on
all four Small starts by 192. At that budget none of the neural
arms demonstrated sustained acquisition. The later test establishes
that the same neural interface could learn at the larger budget.

## Only the top symbol meanings change

Each 40 × 40 board shows four striped markers. The frozen
[C113](../00113-patch-logic/README.md) sender reads overlapping
16 × 16 windows and writes three numbers at each of 16 positions.
A selector reads two pictured symbols per board and chooses one
of 12 ordered corner pairs. The frozen comparison cell reads
the two selected groups of four positions. It publishes a
positive number if the markers differ and a negative number
if they match.

The upper reader learns from scratch during the warmup. It
gets the two numbers and their roles.
It answers **A only** or **B only** if just one board shows
a difference and **equal** when both comparisons agree.

Use the four [C118](../00118-selector-rate/README.md) starts and
two fitted [C115](../00115-all-endpoints/README.md) All selectors
from step 512, each paired with its frozen C113 Contrast cells.
Reproduce the 48 upper-only steps. Then exchange which pictured
symbols mean NW and NE on both boards. The symbols for SW and
SE stay fixed. Keep the intended corners, marker images and
answer labels fixed. Exchange only the tiles used to ask
the question.

| Request | What an unchanged selector does |
|---|---|
| Top | Reads the two intended corners in reverse. The comparison is still correct. |
| Bottom | Reads both in order. This is the untouched request. |
| Vertical or diagonal | Reads one wrong top corner. Half of the 16 assignments give a different comparison. |

Keep C118's remaining 192 practice questions and all 24 held scenes.
Give another 288 questions on fresh scenes for a separate late test.
The first budget covers eight complete rounds of 24 cross-family
questions. The full budget covers 20. In each round every individual
request appears four times per board role. Each changed
symbol appears eight times in informative vertical or diagonal
requests per role per round. The first budget therefore gives 64
such presentations for each switched symbol per role. The later
budget gives 160.

Every question supplies **256 final labels**, one for each of the
16 × 16 crossed assignments of the eight markers. No address or
individual comparison labels enter the update. Score hard choices
before feedback. Group requests by horizontal, vertical or
diagonal orientation. Withhold all 12 pairs from the same
family. In the 24 held scenes each marker and symbol covers each
placement twice. Test offsets have odd sums and training offsets
have even sums. The 73,728 withheld and 147,456 practiced answers
share scenes and upper weights.

## Five ways to respond

The four neural arms kept the upper optimizer running at 0.005.
They used Adam and the same [C116](../00116-recursive-reuse/README.md)
marginal final-answer loss over 36 candidate combinations. Before
the change, their weight sequences, clocks and predictions matched
the 48 steps in C118. Each trainable selector starts with a fresh
optimizer clock at the change.

| Arm | Selector after the change |
|---|---|
| Frozen | Keep the fitted selector fixed. Only the upper reader can learn. |
| Standard | Update the fitted selector at 0.005. |
| Small | Update the fitted selector at 0.0005. This was the primary test. |
| Restart | Replace the selector with its original untrained weights and update at 0.005. |

**Rekey** freezes both fitted readers at the end of warmup. It
allows any of the 24 permutations of the four visual outputs.
It starts with the original assignment. For each of the first
24 answer tables it counts errors for every candidate. It locks
a map as soon as only one has zero cumulative errors. The
selected map applies to future questions. This control
knows when the intervention begins and assumes a
single shared permutation. It gets no cue about which corners
changed. It tests whether the final answers identify a solution
under that restriction.

## Is the feedback informative?

All [260 setup checks](/home/user/data/research/column/exp_00119/001_selector_swap/evidence.json)
passed. On all four starts the original visual path recovered every
marker, symbol, ordered route and comparison on both offset groups.
The warmup reader got every held answer and swapped-role
target right. With changed cues, before feedback, the selector got
0/96 changed and 96/96 untouched single addresses. It read 48/288
ordered requests and 96/288 unordered pairs correctly. This gave
43,008/73,728 withheld and 67,584/147,456 practiced answers. All
48 top requests were reversed. A known exchange of the output
addresses restored every subgroup, role swap and complement test.

**One complete answer table uniquely identified the permutation
on each start.** The next best candidate missed 128 of the first
256 answers, and 3,328 of 6,144 over the first 24 questions. The
correct permutation missed none. Rekey recovered all held routes
and upper answers after the first update. The control reproduced
this result from a fresh error counter in the main run.

Why can one table resolve all four symbols? Each comparison is
balanced over 16 marker assignments. With classes encoded as
1 + A − B for the two difference bits, averaging the table over
B gives 0.5 or 1.5 according to A. Columns likewise reveal B.
Each resulting XOR pattern identifies a unique unordered pair.
Two requests from different families share exactly one corner.
Their common symbol must name that corner. This fixes the other
two requested symbols and the unused symbol follows by elimination.
One isolated three-way answer would carry far less information.

### Local feedback at release

On the first round, hold the warmup weights fixed and differentiate
the marginal final-answer loss. Raise the score of the new corner
and lower the old one equally for a presented changed symbol. The
table shows the median predicted **decrease** in loss per unit
change. The derivative is with respect to displayed symbol logits,
before accounting for weight sharing between tiles.

| Start | Informative requests, 32 endpoints | Top requests, 16 endpoints |
|---|---:|---:|
| 11601 | 0.004609 | 0.00006576 |
| 11602 | 0.000003288 | 0.00004344 |
| 11701 | 0.01313 | 0.00005752 |
| 11702 | 0.000004579 | 0.00001197 |

All 128 informative directions and all 64 top directions had
positive values. Some were tiny. The smallest informative value
was 7.50 × 10⁻¹¹. A direct sum over 12 × 12 ordered posterior
weights agreed with automatic differentiation to within 1.12 ×
10⁻¹⁵ across all 1,536 tile logits. A top comparison by itself
cannot resolve the order of its endpoints. Its marginal loss
also depends on the other candidate pairs. These derivatives
are local observations and do not guarantee useful changes to
the shared weights.

## Measure acquisition and protection separately

At each budget require the [C116 final gates](../tasks/00107-recursive-reuse.md)
on both splits, including ≥99% answers and reversed-role targets,
≥95% in every ordered outcome subgroup, ≥96% perfect tables,
and ≥99% on addresses and ordered routes per board.
Complementing either request must leave 48–52% correct original
answers and produce ≥98% of the required changes and stable
responses separately. Require ≥99% on each changed symbol and
on ordered choices per role throughout the last 24 updates.
This defines acquisition.

Protection requires ≥99% on each untouched symbol and the bottom
request on each board at **every** state from the switch through
the budget. A single error among 24 examples therefore counts as
a loss. Count affected states even if the selector later recovers.
Restart's initial loss includes replacing the fitted weights.

### What changed during learning

Each entry below gives **192 / 480**. The first four columns of
measurements count correct held decisions at the two checkpoints.
The last three cover every state so far, including zero. A loss is
one state where either bottom address or the bottom request falls
below threshold in either role. Minima are out of 24.

| Start | Method | Top /96 | Bottom /96 | Ordered /288 | Unordered /288 | Losses | Worst bottom symbol | Worst bottom request |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 11601 | Small | 48 / 48 | 96 / 96 | 144 / 144 | 192 / 192 | 0 / 0 | 24 / 24 | 24 / 24 |
| 11602 | Small | 0 / 0 | 64 / 62 | 48 / 48 | 96 / 96 | 181 / 469 | 0 / 0 | 22 / 22 |
| 11701 | Small | 0 / 48 | 74 / 96 | 48 / 144 | 96 / 192 | 77 / 101 | 7 / 7 | 24 / 24 |
| 11702 | Small | 0 / 0 | 65 / 61 | 48 / 48 | 96 / 96 | 178 / 466 | 0 / 0 | 24 / 24 |
| 11601 | Standard | 48 / 48 | 96 / 96 | 144 / 144 | 192 / 192 | 19 / 19 | 0 / 0 | 0 / 0 |
| 11602 | Standard | 0 / 0 | 64 / 79 | 48 / 41 | 96 / 96 | 181 / 388 | 0 / 0 | 0 / 0 |
| 11701 | Standard | 0 / 0 | 0 / 0 | 0 / 0 | 48 / 48 | 100 / 388 | 0 / 0 | 0 / 0 |
| 11702 | Standard | 0 / 0 | 0 / 4 | 0 / 0 | 48 / 48 | 192 / 480 | 0 / 0 | 0 / 0 |
| 11601 | Restart | 96 / 96 | 96 / 96 | 288 / 288 | 288 / 288 | 170 / 170 | 0 / 0 | 0 / 0 |
| 11602 | Restart | 49 / 96 | 96 / 96 | 194 / 288 | 194 / 288 | 169 / 169 | 0 / 0 | 0 / 0 |
| 11701 | Restart | 96 / 96 | 73 / 96 | 242 / 288 | 242 / 288 | 173 / 183 | 0 / 0 | 0 / 0 |
| 11702 | Restart | 96 / 96 | 96 / 96 | 288 / 288 | 288 / 288 | 169 / 169 | 0 / 0 | 0 / 0 |

Small reached at most 48/96 changed addresses at **any** update.
Where it got 48 at 192 or 480, both changed symbols pointed
to NE on all held tiles. Standard's 48 came from both pointing
to NW. At either budget Frozen, Standard and Small each read all
48 top requests in reverse. Restart and Rekey had no such reversals.
Subtract unordered hits from 288 for requests missing a necessary
marker. A correct bottom request can hide damage to a single
symbol because the two chosen addresses must be distinct.
Small on 11702 demonstrates this at both budgets.

Frozen stayed at the initial damaged counts with all bottom
symbols and requests intact. Rekey made every choice correctly
from step one. Each recorded zero affected states and 24/24
worst bottom counts.

### When Restart caught up

Each entry is the end of the first 24 consecutive good updates.
The last column includes all addresses and ordered choices.
These are routing measures only.

| Start | Changed addresses | Full routing |
|---|---:|---:|
| 11601 | 205 | 206 |
| 11602 | 233 | 233 |
| 11701 | 229 | 229 |
| 11702 | 129 | 221 |

Rekey reached both windows at 24. Frozen, Small and Standard
never reached either. On 11601 and 11702 Restart answered every
held case correctly at 192, but lost ordered routing within the
last 24 updates, as late as 182 and 187 respectively. The first
window of correct changed addresses on 11702 was also temporary.

## Are both inputs reaching the upper reader?

At 192 and 480, the 40 evaluations had seven distinct sets of
scores. An eligible answer uses both intended unordered pairs.
An empty group means that no table supplied both. Counts are
correct answers, with 73,728 withheld and 147,456 practiced.
Perfect tables and worst subgroup scores give withheld / practiced
counts, out of 288 / 576 tables and 1,536 cases per group.

| Cases | Withheld | Eligible withheld | Practiced | Eligible practiced | Perfect tables | Worst group |
|---|---:|---:|---:|---:|---:|---:|
| All correct | 73,728 | 73,728 / 73,728 | 147,456 | 147,456 / 147,456 | 288 / 576 | 1,536 / 1,536 |
| 48 changed hits | 53,760 | 36,864 / 36,864 | 102,912 | 61,440 / 61,440 | 144 / 240 | 384 / 384 |
| Restart 11602 at 192 | 54,080 | 37,376 / 37,376 | 103,744 | 62,976 / 62,976 | 146 / 246 | 400 / 400 |
| Restart 11701 at 192 | 62,912 | 52,736 / 52,736 | 124,864 | 102,912 / 102,912 | 206 / 402 | 880 / 880 |
| Small 11702 at 192 | 39,888 | 18,368 / 24,576 | 70,672 | Empty | 0 / 0 | 0 / 0 |
| Standard 11701 and 11702 | 36,864 | 3,072 / 6,144 | 73,728 | Empty | 0 / 0 | 0 / 0 |
| Remaining cases | 36,864 | 12,288 / 24,576 | 73,728 | Empty | 0 / 0 | 0 / 0 |

The perfect group comprises all Rekey evaluations, all Restart
at 480 and Restart 11601 and 11702 at 192. Every complement
changed the route. The answer changed on every required case and
stayed fixed on every other case, leaving exactly 50% correct on
original targets. Swapped roles gave the right answer throughout.
For the other rows the swapped score matched the listed count
except Small 11702 at 192, with 39,876 and 70,692 correct.

The networks in the last two rows answered **equal** on every
case, including when the inputs were both available. The adapting
upper reader lost the original distinction too. All five
evaluations with 48 changed hits got every eligible
answer right. The [full record](/home/user/data/research/column/exp_00119/001_selector_swap/summary.json)
includes both complement interventions and altered route counts
at 0, 1, 24, 48, 120, 192, 240, 360 and 480. Between those points
we scored only held addresses and routes.

## Practice errors and cost

Count hard prediction errors before feedback through 192 / 480,
out of 49,152 / 122,880 answers after the change. The last
column gives final Euclidean selector displacement from each
fit's state at zero, after any reset.

| Start | Frozen | Small | Standard | Restart | Rekey | Distance Small / Standard / Restart |
|---|---:|---:|---:|---:|---:|---:|
| 11601 | 24,900 / 61,764 | 19,020 / 41,292 | 15,744 / 38,016 | 19,552 / 19,552 | 160 / 160 | 0.549 / 0.856 / 7.081 |
| 11602 | 25,024 / 61,888 | 25,136 / 62,000 | 25,456 / 62,320 | 22,432 / 23,488 | 128 / 128 | 0.200 / 1.293 / 7.691 |
| 11701 | 24,948 / 61,936 | 25,104 / 48,304 | 22,460 / 59,324 | 23,968 / 24,768 | 128 / 128 | 0.544 / 0.796 / 7.359 |
| 11702 | 25,280 / 62,192 | 26,168 / 63,796 | 25,296 / 62,160 | 20,800 / 20,928 | 160 / 160 | 0.285 / 0.698 / 7.371 |

Each trainable selector moved on all 480 updates. Frozen stayed
fixed. The neural arms used 528 upper updates including warmup.
The two boards share 920 frozen lower weights and 474 selector
weights. The upper reader has 467 parameters. The final Adam
state used 953 scalars with Frozen and 1,920 with a learning
selector.

Per start the practice cache cost 270,336 patch and 101,376
comparison calls. Each neural fit used 2,112 tile reads and
4,866,048 upper evaluations. Rekey loaded the fitted warmup
weights. It used the same post-change 1,920 tile reads and
4,423,680 upper evaluations, then selected from these outputs.
Its first 24 questions scored 147,456 candidate answers across
24 maps, including the active one, followed by 116,736 answers
from the locked map. It stored 24 error counts and the active
index. The extra first-round scores after locking served the
diagnostic. Rekey uses a restricted hypothesis and different
work per update.

The four fits per method took 38.21 CPU seconds for Frozen,
41.25 for Small, 41.81 for Standard and 41.41 for Restart.
Rekey and its derivatives took 14.62 CPU seconds. With data
preparation, evaluation and archiving the main run used 266.76
CPU seconds and 391.28 wall seconds on one compute thread.

## Implications

A small selector rate preserved the old task in C118. Here
it failed to learn the exchanged symbols and often damaged
unaffected ones. The mapping was identifiable with a fixed
reader, and the same neural interface could learn from the
original untrained initialization at the longer budget. These
controls leave open how much of the failure came from sharing
weights across symbols, confident old choices or simultaneous
changes to the upper reader.

Rekey suggests testing a small learned mapping on top of frozen
visual outputs. A separate experiment could remove the known
switch time or reduce the 256 labels per question to test how
much the discrete control depends on these advantages. These
results cover one permutation and four previously examined starts
sharing two visual systems. No unannounced switch, arbitrary
new cue or return to an earlier mapping was tested.

## Self-review and reproduction

A [separate NumPy implementation](../dev/check_selector_swap.py)
by the same author rebuilt images, candidate choices, feedback,
derivatives, held predictions and the acquisition and protection
decisions. It
confirmed all 260 setup measures [before admission](/home/user/data/research/column/exp_00119/001_selector_swap/setup_verified.json).
It verified all 9,600 post-change practice records, 1,847,040
held addresses, 2,770,560 ordered choices, 39,813,120 held
answers and as many swapped answers. For 24,956 missing-marker
checks, flipping a required but unread marker changed the target
comparison while leaving the selected message fixed. The checker
uses saved weights and optimizer counts. It does not reconstruct
the full Adam gradients.

All 71 tests passed, including [five new tests](../dev/test_selector_swap.py).
The [offline replay](../dev/selector_swap_view.py) passed 520
browser state checks and layout checks from 320 to 1,280 pixels.
From this directory use `make test verify view` on the archive.
For a separately authorized repeat pass a new absolute `OUT` to
every command. Run `make setup`, use the [pinned specification](../tasks/00110-selector-swap.json)
to admit the resulting evidence and run `make run verify view`.
See the [run record](/home/user/data/research/column/exp_00119/001_selector_swap/run.json)
for the CPU configuration and source hashes. The model calls
use float64. The closed exam stayed sealed.
