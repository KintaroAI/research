# F00104 · Can two writers use a frozen parent's hidden state?

**Complete · 27 December 2026** · Source `exp/00104` (`fc3b9d25`) · [Plan](../tasks/00092-writing-together.md) · [Reproduce](Makefile)

**The children used the message. It helped most inside words.** The best
pair scored 2.83446 bits per character on real Shakespeare. Against the
same training schedule without the link the gain was 0.00986, just under
the planned 0.01. With only the last eight characters matching in the
parent's history, loss was 2.83598. No model sustained an idea across
two clauses in the masked writing review.

[Compare samples and controls](/home/user/data/research/llm-fundamentals/exp_00104/comparison.html) · [Prediction scores](/home/user/data/research/llm-fundamentals/exp_00104/summary.json) · [Ratings](/home/user/data/research/llm-fundamentals/exp_00104/ratings.json)

## What did each writer learn from?

In [F103](../00103-writing-tree/README.md) two copies of one small Shakespeare
writer competed to learn each row. The winner had lower prediction loss on
the first 32 characters. Averaging both writers' next-character probabilities
helped on real text. Here we replay their **training assignments**. Random
shuffles them within each batch, changing 59,620 of 125,000 assignments but
keeping exactly 64,019 rows for one writer and 60,981 for the other. Every
variant reads the same characters in the same order. Assignments stay fixed
even when a different child would now win. This isolates the allocation
of training data. The test does not measure a live router adapting to messages.

| Input between blocks | What reaches the second block in each child |
|---|---|
| Plain | The child's first-block output |
| Self | Add a learned projection of that same output after normalization and detachment |
| Parent | Add a learned projection of the frozen parent's final normalized hidden state |

Each child learns its own projection, initialized to zero so all three
versions make identical predictions at the start. The parent reads the same
prefix and sends one 48-number vector per position. No gradient reaches the
parent. Both children see its message even when just one learns a given row.
Self controls for extra trainable weights. It uses the child's own earlier
layer, so the comparison still includes differences in depth and computation.

## Does competition explain why averaging helped?

Each pair contributes equally to the next-character distribution. Lower
loss in bits per character is better. The first two columns use 384 open
windows. The last two score 12,800 next characters with rolling context,
the primary test. For the final column, fit a temperature separately
for each model or pair on development passages only.

| Assignment | Input | 24M open | 32M open | Rolling | Rolling calibrated |
|---|---|---:|---:|---:|---:|
| Solo | Plain | 2.82121 | 2.82197 | 2.85791 | 2.84678 |
| Compete | Plain | 2.81471 | 2.80484 | 2.84431 | 2.84145 |
| Random | Plain | 2.81523 | 2.81092 | 2.84743 | 2.84306 |
| Compete | Self | 2.81315 | 2.80780 | 2.84784 | 2.84499 |
| Random | Self | 2.81399 | 2.81474 | 2.84956 | 2.84382 |
| Compete | Parent | 2.80516 | 2.79628 | 2.83446 | 2.83161 |
| Random | Parent | 2.80561 | 2.81174 | 2.84423 | 2.83969 |

The plain competitive average saved 0.01359 over the raw single. Raising
the single's temperature from 1 to 1.035 recovered 0.01112 of that.
The remaining saving was 0.00247 [−0.00271, 0.00790]. Against a random
division of rows the competitive advantage was 0.00312 [0.00018, 0.00602].
Both fell short of the planned 0.01 gain. After calibrating both pairs
the difference fell to 0.00161 [−0.00117, 0.00432].

**Competition increased the value of averaging.** Compare the average
of the two individual losses to the loss after averaging probabilities.
This gap was 0.02938 for competitive and 0.01783 for random. Yet competition
made the individual writers worse by 0.00844 on average. That consumed
most of the extra 0.01155 benefit. This [decomposition](../dev/duet_audit.py)
describes the forecast distributions. It cannot establish that the writers
learned different linguistic skills.

## Does a parent's message help beyond the extra weights?

The competitive pair with Parent gained 0.01338 [0.00815, 0.01884] over
Self and 0.00986 [0.00424, 0.01550] over Plain. Both estimates remained
similar after calibration. On random assignments Parent gained 0.00533 over
Self and 0.00319 over Plain. Compete with Parent also led Random with
Parent by 0.00978 [0.00592, 0.01362]. Both children's individual losses
on the competitive schedule improved with the message, from 2.85477 and
2.89262 to 2.84287 and 2.89032.

**The parent narrowly missed the predeclared prediction criterion.**
The point estimate against Plain was short by 0.00014. The interval includes
both smaller and larger benefits. A matching signal mattered more than the
choice of which passages the children practiced.

| Assignment | Parent present | Muted after training | Parent sees another passage |
|---|---:|---:|---:|
| Compete | 2.83446 | 2.94894 | 3.05843 |
| Random | 2.84423 | 2.95783 | 3.06569 |

Children always see their real context. Muting removes just the projected
message. Wrong uses the preceding prompt in the batch, with wraparound,
at the same step. The large costs of disrupting a learned dependency
cannot measure the benefit of adding the parent. That comparison requires
training the Plain and Self controls.

### How far back did the message help?

In an [exploratory breakdown](../dev/duet_context.py), 7,390 of the 12,800
targets were letters following letters. They contributed 82% of the total
competitive Parent gain over Plain. The gain per such letter was 0.01401
[0.00665, 0.02145]. On the 2,394 letters following a nonletter the gain
was 0.00428 [−0.00107, 0.00997]. Apostrophes and hyphens break letter
sequences. This is an approximation of word boundaries.

We then [varied only the parent's history](../dev/duet_history.py), replacing
the earlier text with another prompt's history. Recompute all messages at
each step. Both trained children still receive their full correct inputs.

| Matching characters out of 128 | Compete BPC | Random BPC |
|---:|---:|---:|
| 0 | 3.05843 | 3.06569 |
| 1 | 3.00327 | 3.00880 |
| 4 | 2.86701 | 2.87986 |
| 8 | 2.83598 | 2.84697 |
| 16 | 2.83588 | 2.84585 |
| 32 | 2.83463 | 2.84436 |
| 64 | 2.83374 | 2.84350 |
| 96 | 2.83400 | 2.84374 |
| 128 | 2.83446 | 2.84423 |

With eight matching characters the competitive penalty was 0.00152
[−0.00097, 0.00388] against full agreement. With four it was 0.03256
[0.02641, 0.03909]. Small nonmonotonic changes occur at longer lengths.
This intervention creates an unnatural join in the text. The child may
also have its own long-range signal. These results suggest short-range help
from the parent without establishing a fixed limit on either model's memory.

## Did anyone write better?

Nine fresh AI readers scored [masked samples](../dev/duet_read.py).
Each saw exactly one continuation per prompt, with the actual prompt
and no author name. Every prompt appeared once per system across readers.
Each reader saw 11 or 12 examples from each condition. This removes the
repeated-prompt shortcut in F103. There was one judgment per passage.
These subjective rates describe the [rubric](rubric.md), with no human
evaluation or repeated reading of the same output.

| System | Grammatical clause | Understandable thought | Specific relevance | Sustained continuity |
|---|---:|---:|---:|---:|
| Single | 9 | 4 | 1 | 0 |
| Calibrated single | 8 | 8 | 2 | 0 |
| Compete | 9 | 6 | 3 | 0 |
| Random | 6 | 6 | 2 | 0 |
| Compete + Self | 3 | 0 | 0 | 0 |
| Random + Self | 10 | 4 | 1 | 0 |
| Compete + Parent | 8 | 1 | 1 | 0 |
| Random + Parent | 4 | 1 | 0 | 0 |
| Actual Shakespeare | 100 | 100 | 100 | 100 |

Each cell counts passages out of 100. Neither comparison met the writing
criterion. Competitive minus random was 0 percentage points [−6, +6] on
understandable thoughts. Parent minus Plain under competitive assignment
was −5 [−10, 0]. This does not establish lasting harm. With so few
positive readings and different readers for each version of a prompt,
small differences are difficult to resolve.

No sample copied 48 consecutive training characters or repeated a
12-character span within its own passage. The competitive pair with
Parent used 72.1% familiar words against 72.2% for Plain. Here is the
first continuation from the best predictor on the primary loss measure.

> Thy mands up it them rito by reace beseed\
> The lackin he rece neeth cold for strice,\
> To care but istrouch the will the ambuth wit

**Next proposed test.** Give the parent an earlier cue that identifies
a name or object. Make the last 32 characters identical across conflicting
cues and give only those characters to the children. Can changing just
the parent's earlier cue change the predicted answer correctly? Compare
with the full-context single writer, a child alone and swapped messages.
Hold out name and object combinations. Establish whether the connection
can carry something the child needs before increasing depth.

## Reproduction and limits

Use the [F103 archive](/home/user/data/research/llm-fundamentals/exp_00103/),
the [topic environment](../CLAUDE.md), two GPUs in PCI order and a fresh
output directory. For example, from this report's directory run

```sh
export OUT=/tmp/f104-reproduction
make test
make train
make score
make history
make packets
make verify
make page
```

For the ratings, each reader gets only the [rubric](rubric.md) and one
packet under `blind/`. Record four binary digits per trial in a corresponding
`.ratings` file. Run `make grades verify page` to include the judgments.
Keep previous judgments only for identical packets. The [archive](/home/user/data/research/llm-fundamentals/exp_00104/)
contains the original draws, grades, weights, optimizer states, assignment
schedules, logits and independent checks. Reproduction uses F103 for the
original draw table, corpus windows, single models and frozen parent.

The [trainer](../dev/duet.py) loads the [F103 model](../dev/verse_model.py)
at 16M targets. Both children inherit independent copies of AdamW state
and opposing 0.1% perturbations per parameter tensor (seed 2932). Train 2,500
batches of 25 rows with 128 targets each on the RTX 4090, then 2,500 on
the RTX 3090, all at 0.0003. These are 16M additional targets across
the pair, drawn with replacement from a small corpus. Average over each
writer's own rows. Both writers had rows in every batch. Checkpoints are
at 24M and 32M total exposure. The RTX 4090 scores all arms.

Each child has 68,801 parameters. A 48 by 48 bias-free projection adds
2,304 trainable weights per child. Both augmented systems train 142,210
parameters. Including the frozen parent, the message version stores
211,011 weights. Two sets of Adam moments add 284,420 FP32 values during
training. Parent messages require another forward pass, shared across the
two writers. This test cannot establish a compute advantage.

The [scorer](../dev/duet_score.py) uses the same open data as F103.
There are 384 disjoint development and 384 separate test windows. Compare
the last 96 targets of each given the earlier characters. Fit a scalar
temperature on development from 0.700 to 1.300 in steps of 0.005. For
pairs, apply the same temperature to both softmaxes before averaging.
The main test starts on 100 other 128-character prompts and rolls forward
128 positions, always giving the real next character **after** scoring.
Generation starts on the same prompts and rolls forward on the writers'
own samples, using matched uniform draws and temperature 0.8. The calibrated
single samples at 0.8 times its development temperature.

This is a single initialization on one book with repeated open evaluation.
Bootstrap intervals use 4,000 resamples of whole prompts. They are conditional
on these weights, readers and draws, and omit training variation. Nearby
passages may be related. Multiple secondary comparisons are exploratory.
No closed exam or additional tree level was used.

### Verification

The competitive reconstruction matched the two F103 writers exactly at
24M. At 32M their largest absolute parameter differences were 0.00953 and
0.00828. The original pair scored 2.84469 and the new pair 2.84431.
Assignments and update counts matched. The cause of the numerical drift
was not isolated. Use the fresh pairs for all comparisons. The single
control uses its original F103 checkpoints.

The [independent CPU implementation](../dev/duet_verify.py) checked
assignments, clocks, selected forecasts, temperatures, sampling from the
recorded distributions, interventions and all 900 grades. The parent
had no gradient and its tensors were checked unchanged at each stage.
Repeating evaluation from saved weights reproduced the scores, logits,
samples and packets for the main comparison. The history diagnostic was
added afterward and checked against independently computed logits at
selected positions and the full endpoints. All ten [model](../dev/test_duet.py)
and [reading](../dev/test_duet_read.py) tests and the CUDA suites passed.
The [offline viewer](../dev/duet_page.py) was checked at five browser widths.
