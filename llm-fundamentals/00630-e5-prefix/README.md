# F630 · Preserving direction in a hidden state did not preserve usable ownership

[Plan](../tasks/00618-e5-prefix.md) · [Outputs and weights](/home/user/data/research/llm-fundamentals/exp_00630/001_prefix/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Negative.** Every one of 192 held-out pairs had a positive
teacher-aligned direction in the intact model. Yet the reader got
only 392/1,024 owners right, behind 440 from the direction-damaged
control and 1,014 with supervised transcription. Neither new model
solved even one complete panel. In the intact arm just five of 512
events got both the previous and the new owner right.

## What the four slots learn

[F627](../00627-e5-reader/README.md) aligned five positions directly
to input word embeddings. Here the student never gets a word or
answer target. It receives the same single E5-base-v2 vector of a
transfer before hearing the owner question. Four learned positions
and a shared period with newline replace eight original Qwen event
positions. Every question goes into the same frozen context. The
original event address and the question template are supplied.

**Teacher.** Take a transfer and exchange the two names without
changing anything else. Frozen Qwen2.5-3B-Instruct reads the two
events independently. At the last position, after blocks 12 and
24 and after the final normalization at 36, take the hidden states
for each order. This position has the same punctuation input across
every event. Subtracting contextual states cancels that common input.

**Student.** A 768→256→8,192 projection with GELU reads an E5 vector
standardized on training data. Normalize the RMS of each slot to
that of the training input embeddings. Use BF16 for the frozen
reader and float32 for the projection and loss. [The model](../dev/e5_memory/prefix_model.py)
runs each event alone. Teacher states are a training target and
a diagnostic. Inference receives no counterpart event, no word
slots and no teacher activations.

For a reversal pair with teacher states a and b, use the center
m = (a + b)/2 and direction d = (a − b)/2. Compute M and U analogously
from the student. Average the following two terms equally at each
of three layers.

1. Mean squared error of M against m divided by V, the mean squared
   deviation of m from the training center.
2. Mean squared error of U against d divided by D, the mean squared
   magnitude of training directions.

The intact arm computes the second term twice using the same target.
The damaged arm averages the error to d and −d. Its expected optimum
for U is zero. This is an explicit pressure toward order invariance.
Pairing is counterfactual supervision even without a lexical target.
Keep the same initialization, batch stream, teacher, positions and
number of computations in both arms. Evaluate the initial projection
as a third reference.

## Can these targets distinguish who did what?

[The setup](../dev/e5_memory/prefix_gate.py) verified layer identities
with hooks, exact state equality with ID and embedding inputs, and
nonzero directions in every pair. Check each transfer's directional
cosine against the average for the other seven colors. All 672
comparisons were positive in every verb by layer cell. The six cells
share examples.

| Layer | V | D | D / V | Median cosine, gave | Median cosine, received |
|---|---:|---:|---:|---:|---:|
| 12 | .02443 | .00426 | .174 | .963 | .962 |
| 24 | .04302 | .00574 | .133 | .933 | .915 |
| 36 | .81339 | .10875 | .134 | .942 | .930 |

Known correct, reversed and identical outputs gave direction losses
of zero, four and one. The damaged objective was unchanged by a swap.
A disposable fit on 16 training pairs reduced loss from 5,617.85 to
1.11 in 64 updates. It got the sign right on all eight pairs per verb.
We discarded those weights. The test does not require a decoder to
recover words by their nearest vocabulary embedding.

## Training

[Both fits](../dev/e5_memory/prefix_fit.py) used the F627 training
split of 84 name pairs × eight colors × two verbs × two orders, no
overlap of name pairs with the pilot or test. Each of the 1,024
updates used eight pair-color groups, both verbs and both orders.
No questions or answers entered the loss. One seed 630, AdamW .0003,
weight decay .01, clipping at one. Qwen weights remained fixed.
No checkpoint selection. Use the initial projection and both terminal
checkpoints for all held-out decisions.

| Checkpoint | Last center loss | Signed direction error | Direction sign, gave / received | Fit seconds |
|---|---:|---:|---:|---:|
| Intact | .600 | .594 | 100% / 100% | 137.69 |
| Damaged | .433 | 1.003 | 52.3% / 45.3% | 138.67 |

These are means over the last 64 training updates. Direction error
always uses the intact signs for comparability. A zero change would
score one. The damaged model preserved more of the center while
losing direction. The first batches were unstable. At the interval
ending on step 32 the intact combined loss reached 7,821, declining
to 1.32 in the interval ending on step 512 and .597 at the end.
Neither curve alone establishes that the reader can answer.

Writing the three-layer targets used 29,568 teacher positions
(4.36 seconds) and 63 MiB on disk. Each fit used 262,144 student
positions and 7.35 GB peak allocated on a single 3090, excluding
the setup probes. There are 2,302,208 trainable parameters plus
input statistics, 9,214,980 bytes in total. Reader prompts shrank
from 32 positions to 29. This saves three input positions on a tiny
task. The E5 payload remains 3,072 bytes. Caching the four BF16
slots themselves would take 16 KiB before the constant punctuation.
No storage or speed improvement was demonstrated.

## What survived in the internal states?

Measure both orders of each transfer with the same frozen reader,
separately from answering. The sign counts a positive dot product
between teacher and student differences, normalized by D and
averaged over layers. A sign test uses both orderings and the
teacher. It cannot decode a name from one observation.

| Held-out prefix | Center error | Signed direction error | Positive, gave / 96 | Positive, received / 96 | Relative direction energy at 12 / 24 / 36 |
|---|---:|---:|---:|---:|---:|
| Initial | 2,796 | 5,632 | 46 | 38 | 9,365 / 7,520 / 5.49 |
| Intact | .685 | .730 | 96 | 96 | .306 / .351 / .365 |
| Damaged | .530 | 1.118 | 59 | 49 | .016 / .025 / .036 |

All three projections produced 384 distinct float outputs of
384 unique events. Each slot had norm about 1.006 by construction.
Intact mean nearest training vocabulary cosines per unassigned slot
were .159, .103, .096 and .057. The damaged arm gave .163, .156,
.105 and .082. The nearby words have no assigned correct targets
here. These scores alone say little about meaning.

## Unrestricted owner answers

[Readout](../dev/e5_memory/prefix_run.py) uses one question and one
event at a time, scored by the best next token, with ties counted
as misses. The 128 panel occurrences cover 24 held-out name pairs
and 96 distinct panels. Each panel has eight questions. A role pair
requires answering before and after for the same event. A reversal
pair requires both actor orders correct for the same time and verb.

| Prompt | Correct / 1,024 | Before / after | Gave / received | Both roles / 512 | Reversals / 512 | Panels / 128 |
|---|---:|---:|---:|---:|---:|---:|
| Original text | 1,015 | 512 / 503 | 512 / 503 | 503 | 503 | 119 |
| F627 transcription | 1,014 | 512 / 502 | 512 / 502 | 502 | 502 | 118 |
| Empty or initial | 0 | 0 / 0 | 0 / 0 | 0 | 0 | 0 |
| Intact | **392** | 132 / 260 | 205 / 187 | 5 | 22 | 0 |
| Damaged | 440 | 176 / 264 | 229 / 211 | 38 | 13 | 0 |

For before-gave, before-received, after-gave and after-received
respectively, intact got 62, 70, 143 and 117 of 256. Damaged got
90, 86, 139 and 125. Across 768 distinct event-question combinations
intact got 295 and damaged 330. Of the repeated 1,024 decisions,
intact had 24 ties and 226 answers outside the two correct names,
including ties. The corresponding damaged counts were 11 and 128.

With reversed records, fixed actor order and an unrelated pair, the
intact prefix got 406, 394 and ten. Damaged got 456, 446 and ten.
Both variants and all interventions returned zero full panels.
All interventions select an already evaluated event-question pair
by exact address and identical prompt suffix. The audit compared
both highest logits and IDs after every substitution.

**All planned gates missed on answers.** Intact needed at least
70% rows, at least half the original successful panels and positive
lower paired bounds over damaged, fixed and unrelated controls.
It gained 94 rows and lost 142 against damaged. Complete panel
differences against all three controls were exactly zero. Against
text the interval was −100 to −80 percentage points, and against
transcription −100 to −79.17. Resample all 24 name clusters 20,000
times with seed 630. These intervals do not include fitting variation.

## What to take forward

The student matched a local difference in a contextual representation.
A later question can attend to the rest of the event prefix too.
Neither this objective nor the sign test requires the same answer
distribution. The comparison with F627 changes both the length and
the supervision. It cannot isolate the effect of shortening alone.
Preserve F627 as a reference. A useful follow-up would distill
the reader's responses to training-only continuations at the same
four positions. Verify on different question forms and the original
panels before adding any new facts.

## Reproduction

[Model](../dev/e5_memory/prefix_model.py) · [CPU audit](../dev/e5_memory/prefix_audit.py)
· Verified 1 January 2027 · Tag `exp/00630`. Fit at `b9c2abeb`,
readout at `f1e14fa7`, audit at `211826ae`. One 3090. No closed exam.

The 20 setup checks also reproduced earlier unrestricted decisions,
checked frozen parameter versions and verified known panel failures.
The independent audit recounted all teacher margins, fixed training
order, signed controls, actor reversals and paired intervals. Test
replay after loading both checkpoints reproduced the two highest
logits, decisions and contextual diagnostics exactly. Flash Attention
warned that backward execution may be nondeterministic, so repeating
the training process need not produce identical weights.

With F627 and the local pinned Qwen model, from the root

```sh
make -C llm-fundamentals/00630-e5-prefix all OUT="$(mktemp -d)"
```
