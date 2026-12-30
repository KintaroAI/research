# Learning from missing information and slower teachers

**Working hypotheses 9 and 10 · 2026-12-27** · [Communication](COMMUNICATION.md) · [Transformer plane](TRANSFORMER_PLANE.md) · [Memory](BRAIN.md#memory-systems) · [Toolbox](TOOLBOX.md)

**Can one Transformer supply what another is missing?** The missing information might be behind a
mask right now, or it might be something the student knew 60,000 decisions ago. In both cases we can
intervene on the other model's answer and check what changes. The comparisons below are proposals.

## Restoring a missing region from another model's tokens

On a cursor board, cover the two squares immediately left and right of the cursor. One Transformer
can see the walls. The other knows which way the player wants to move.

```text
Sender sees          Receiver sees       Command        Correct result
wall   +   clear     ?    +    ?         Right          Move right
clear  +   wall      ?    +    ?         Right          Stay put
```

Keep every other pixel identical. The sender transmits one discrete symbol before the receiver gets
the command. Only the symbol crosses between models. The receiver restores the two squares and predicts
the result of the move. The simulator supplies the clean training targets. Test on unseen layouts.

Use all four wall configurations equally often, with Left and Right equally likely and chosen
independently. This gives us exact limits for predicting whether the move succeeds.

| Sender's vocabulary | Best possible move accuracy | Why |
|---|---:|---|
| Silent | 50% | Either requested square is equally likely to be blocked. |
| Two symbols | 75% | The sender can describe one side perfectly and leave the other to chance. |
| Four symbols | 100% | One symbol can identify each complete pair of squares. |

With two symbols the receiver has only two possible pairs of answers. At most two of the four wall
patterns can match exactly. Each remaining pattern costs at least one error across its two queries,
so at most six of eight answers can be correct. Test both commands for every layout. Beating this
limit would expose another information path, such as passing full logits or revealing the command early.

**The decisive test is a swap.** Leave the receiver's pixels and command fixed. Substitute the
sender's symbol from a board where only the requested square changed. The predicted move should flip.
Changing only the other square should alter its reconstruction while leaving the move alone. Compare
with silence and randomly shuffled messages. If the two models communicate, try reversing their roles.

### Where to remove information

| Intervention | What success would tell us |
|---|---|
| Add noise or cut out pixels before encoding. Only the sender sees the clean region. | Its tokens can convey private evidence. Mask every receiver history frame that could reveal the answer. |
| Hide the same area from both models before encoding. | Context can support an inference when the answer is predictable. The balanced wall task should fall to chance. Try a moving disc whose trajectory was visible earlier. |
| Erase a region of the first model's [activation plane](TRANSFORMER_PLANE.md#a-plane-of-intermediate-results) after attention. Give the second model only the surviving tokens and locations. | A second Transformer can recover information distributed across tokens. Earlier attention may already have copied the missing content elsewhere. |

In the last case, save the intact activations as targets and block access to all unmasked copies,
including residual paths. Score both the recovered vectors and what happens when we put them back into
the frozen continuation of the first model. Compare with zeros, the mean vector and genuine activations.

### Pixels, representations and sorting

For a future video test, see [the tree of neighboring patches](LEARNED_SUMMARIES.md#can-objects-emerge-from-a-tree-of-neighboring-patches).
Measure object discovery, category structure and scene understanding separately.

[Masked autoencoders][mae] predict missing pixels. [I-JEPA][ijepa] predicts representations of hidden
image regions using visible context. [iBOT][ibot] uses a teacher to provide targets for masked patch
tokens. These objectives give us different ways to train the receiver. **Sorting is a separate test.**

Keep the same visible information, message budget and training examples. Compare predicting clean
pixels with predicting the clean target encoder's vectors at hidden locations. The target branch
receives the intact image and no gradients. Keep it fixed for the first comparison. A moving target
can be a later change. Score both systems using the same frozen evaluation procedure for blocked
moves and cursor position. A constant vector can look deceptively good if the target representation
loses variation.

Then freeze the encoders. Find nearest neighbors of each predicted patch across unfamiliar boards.
Does a wall retrieve other walls at different locations? Can we distinguish a blocked move from a
legal one when the surrounding board changes? Balance positions and compare with raw pixels and
shuffled features. For the [thalamus sorter](THALAMUS.md), a separate test is to hide patch addresses,
sort channels by their activity across time, and score whether spatial neighbors are recovered.
Similarity of function and physical proximity can give different answers.

### What already worked

- In [vm-00106][V106], filling blind-spot training targets from earlier observations using known
  motion reduced mean error from 27.03 to 3.67 gray levels. Complete targets reached 1.56.
- In [vm-00443][V443], fresh noise on the second training pass kept 782/792 speckled-command boards
  correct through 1,000 reconstructions at noise level σ 25. Ordinary two-pass training kept 753.
- In [vm-00177][V177], masking observed tokens improved early Breakout forecasting. The longer
  [vm-00180][V180] comparison left the advantage uncertain.
- Our [JEPA-inspired maze experiment][V476] predicted future codes from actions. It adapted the last
  visual projection and used a moving target. Planning went from 83 to 93 solves out of 288 in one
  run. Both versions still kept 860/864 scripted paths intact at 32 moves. Spatial completion and
  representation sorting remain open.

## A student and two teachers

In [vm-00464][V464], only the student acted and received gradients. It learned from the real board
and a penalty for disagreeing with the teacher's forecasts. After each update the teacher moved
0.01% toward the student's weights. The two directions carry different information.

```text
                 weights              weights
 Student  ─────────────────▶ Teacher ────────────────▶ Very slow teacher
    ▲                          │                             │
    └──── prediction targets ──┴───── prediction targets ────┘
```

The reason to try another timescale appears in [vm-00465][V465]. Both models started with 363/387
correct predictions for attempts to walk into a wall.

| Decisions | Student wall predictions | Teacher wall predictions | Student / teacher mazes solved out of 288 |
|---:|---:|---:|---:|
| 12,000 | 342 | 368 | 288 / 287 |
| 24,000 | 274 | 345 | 288 / 288 |
| 60,000 | 200 | 244 | 287 / 288 |

The teacher kept the rare skill longer. Its own performance eventually deteriorated. Successful
play seldom exposed either model to collisions. Even a very accurate teacher has little opportunity
to correct its student on actions that neither ever considers.

### How slowly should information move?

Start all three models from the same competent checkpoint. For a first comparison use exponential
moving averages of **weights**. Update the ordinary teacher first and the very slow copy second.

```text
teacher   += 0.0001  × (student − teacher)
very_slow += 0.00001 × (teacher − very_slow)
```

Suppose a single student weight changes from zero to one and stays there. The table gives the
percentage of that change absorbed by each copy. These are calculated responses, not model accuracies.

| Updates | Existing teacher | Ten times slower, directly from student | Very slow copy of the teacher |
|---:|---:|---:|---:|
| 2,000 | 18.13% | 1.98% | 0.19% |
| 12,000 | 69.88% | 11.31% | 4.80% |
| 60,000 | 99.75% | 45.12% | 39.05% |
| 200,000 | 100.00% | 86.47% | 84.96% |

The extra stage strongly filters a short change. A persistent change eventually reaches every copy,
including a persistent mistake. The individual averaging half-lives are about 6,931 and 69,314 updates.
Neither number tells us the lifetime of a skill.

The [branching proposal](BRANCHING.md#how-slow-is-a-year) gives each branch its own clock.
It calculates what changes when a teacher follows every tick or only when that branch is used.

For **prediction distillation** in the proposed direction, let the very slow model learn to reproduce
the ordinary teacher's outputs on current observations using its own small optimizer steps. Compare this
separately with weight averaging. An output loss only constrains situations on which we ask for outputs.
[CLS-ER][cls] is a related design with two averages of a common learner and stored examples. Here we
want to test a chain without replay.

### Does the extra teacher help the student?

1. Keep the existing student and teacher unchanged. Track a very slow copy silently. Compare it
   with a single slow average of the student. A silent copy can preserve a skill without helping play.
2. Feed the very slow forecasts back. Split the existing disagreement penalty evenly between teachers
   so that adding a teacher does not double its strength. Compare with feedback from each teacher alone.
   Also compare two teachers averaging the student directly to isolate the effect of the chain.
3. Test every model alone, with learning off. Record old wall stops, legal moves, maze solves and
   how quickly the student learns an unfamiliar control rule. Track recovery on return. The older
   [vm-00429][V429] task illustrates the risk of excessive stability. Students with frozen and moving
   teachers both kept 180/180 familiar games, but solved 0/144 and 44/144 forced detours respectively.

If the slow teacher retains collisions and the student still loses them, test whether teaching on
occasional alternative commands closes that gap. Hold the query budget fixed across controls and
separate this change from the averaging test.

## Choosing a Transformer by reconstruction error

**Lowest-error competition already exists here.** In [vm-00391][V391], two active Transformers
trained every tick and a random challenger forecast every 16 ticks. Four of ten took 95.93% of the
last 180,000 ticks' updates. The final Breakout pair averaged 5.48% on letters. A separate frozen
test chose among all ten by forecasting already observed frames 17–24 from frames 1–16. That recovered
75.08% on letters. The comparison also changed the number of candidates and how predictions were combined.

The new question is whether **restoring part of the current observation** can choose a good predictor
before its next forecast comes due. Start with frozen candidates that can all perform the same restoration
task. Give each the same hidden patches in observed frames. Score the missing pixels against the withheld
originals. Choose one model, give it the complete history and score its forecast on a separate future.
Compare with recent forecast error and random selection using the same candidates and inference budget.
Track performance just after a switch as well as within a long visit. Check moving objects separately
because an empty background can be easy to reconstruct.

Keep the right to predict separate from the opportunity to learn. In [vm-00402][V402], the experienced
pair trained together on 99.46% of eligible ticks. The newcomer had little chance to improve. A later
test could reserve occasional practice for an idle model while the best predictor continues to act.

[mae]: https://arxiv.org/abs/2111.06377
[ijepa]: https://arxiv.org/abs/2301.08243
[ibot]: https://arxiv.org/abs/2111.07832
[cls]: https://arxiv.org/pdf/2201.12604#page=4
[V106]: visual-motor-agent/00106-blind-spot-teacher/README.md
[V177]: visual-motor-agent/00177-court-regularization/README.md
[V180]: visual-motor-agent/00180-long-mask/README.md
[V391]: visual-motor-agent/00391-tencontest/README.md
[V402]: visual-motor-agent/00402-longthird/README.md
[V429]: visual-motor-agent/00429-teachers/README.md
[V443]: visual-motor-agent/00443-pass-depth/README.md
[V464]: visual-motor-agent/00464-maze-teacher/README.md
[V465]: visual-motor-agent/00465-long-mentor/README.md
[V476]: visual-motor-agent/00476-moving-target/README.md
