# F440 · Can a learned message beat the language embedding mean?

**Both learned writers passed. Both syntax controls blocked.**
· [Plan](../tasks/00428-subword-courier.md)
· [Gates](../tasks/00428-subword-courier.json)
· [Study](../dev/subword_courier.py)
· [Messages](../dev/courier_model.py)
· [Training](../dev/courier_train.py)
· [Inputs](../dev/courier_panel.py)
· [Scores](../dev/courier_score.py)
· [Tests](../dev/test_subword_courier.py)
· [CPU check](../dev/audit440.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00440/001_courier/verified.json)

**A frozen writer trained with one language model improved the
next-subword predictions of a second model after interface training.**
On two open panels Joint saved 0.1988 and 0.2028 bits per subword
against the strongest simple average. Predict saved a little more.
Adding reconstruction to writer training raised the second
reader's ordered recall by **30.88 and 29.42 percentage points**
at a cost of **0.0123 and 0.0111 bits** per forecast target.

## Separate listener B

The first panel is [F418](../00418-subword-bridge/README.md)'s
8,192 open stories. The second uses 4,096 open passages from
[F430](../00430-subword-trust/README.md) at a different offset.
The first three numeric columns are bits per subword on the next
eight, the first only, and eight more after 16 visible IDs. Lower
is better. Ordered scores exact ID matches across the first 15
positions. Whole counts fully correct 15-ID sequences.

| Panel | Message | Next 8 | First | Delayed | Ordered | Whole |
|---|---|---:|---:|---:|---:|---:|
| F418 | MeanA | 3.8685 | 5.0797 | 2.9848 | 16.38% | 0 |
| F418 | MeanB | 3.8582 | 5.1133 | 2.9745 | 15.58% | 0 |
| F418 | Recent | 3.7796 | 4.6655 | 2.9922 | 31.38% | 0 |
| F418 | Joint | 3.5808 | 4.3116 | 2.9642 | 87.39% | 2,037 |
| F418 | Predict | 3.5685 | 4.2650 | 2.9645 | 56.51% | 41 |
| F430 | MeanA | 3.6475 | 4.6998 | 2.7584 | 17.66% | 0 |
| F430 | MeanB | 3.6331 | 4.7237 | 2.7416 | 16.65% | 0 |
| F430 | Recent | 3.5523 | 4.2752 | 2.7604 | 34.35% | 0 |
| F430 | Joint | 3.3495 | 3.9214 | 2.7332 | 89.51% | 1,323 |
| F430 | Predict | 3.3384 | 3.8951 | 2.7344 | 60.09% | 29 |

With all 16 literal inputs B scored **3.0636 and 2.8503** on
immediate targets. Even the better learned summary still cost
about half a bit more per target. B's Joint reconstruction
accuracy ranged from 86.25% to 89.90% across the 15 positions
on F418 and 88.53% to 92.29% on F430. For Predict it rose
from 41.61% and 46.48% in the first position to 90.21% and
92.60% in the last.

## What earlier evidence did B use?

Joint savings per target. Brackets show paired 95% intervals.
Exchange replaces the message with one ending in the same two
source IDs, over 4,441 and 1,937 eligible stories. Neither
uses only the 24,799 and 10,772 targets absent from both
original and exchanged sources. Strict excludes whole stories
with any ID shared by context and immediate target. It retains
1,053 and 496. Reversal flips only the first 13 subwords.

| Baseline or intervention | F418 | F430 |
|---|---:|---:|
| MeanA | 0.2876 [0.2777, 0.2974] | 0.2980 [0.2845, 0.3115] |
| MeanB | 0.2774 [0.2673, 0.2876] | 0.2836 [0.2699, 0.2975] |
| Recent | 0.1988 [0.1894, 0.2082] | 0.2028 [0.1903, 0.2154] |
| Exchange | 1.3019 [1.2567, 1.3484] | 1.3639 [1.2987, 1.4310] |
| Exchange, neither | 1.3817 [1.3281, 1.4354] | 1.3998 [1.3273, 1.4716] |
| MeanB, strict | 0.2602 [0.2325, 0.2886] | 0.2610 [0.2237, 0.2994] |
| MeanB, held word present | 0.2682 [0.2456, 0.2914] | 0.3073 [0.2735, 0.3413] |
| Reversal | 0.3909 [0.3789, 0.4030] | 0.4499 [0.4331, 0.4668] |
| Predict | −0.0123 [−0.0162, −0.0084] | −0.0111 [−0.0160, −0.0058] |

On both panels both learned writers saved at least 0.02 bits
against the two means, Recent and the matched exchange. Both
showed positive gains for Strict and Neither. They also beat
each mean by over two percentage points on ordered readback.
Every required lower bound was positive. Joint was primary,
Predict a prespecified comparison. We used 5,000 paired draws
by story or whole ending group. Reversal changed unweighted
mean forecasts by less than 0.0001 bits.

## Held words reveal a remaining gap

The 476 types excluded from B's interface training occupied
1,826 and 848 source positions across 1,596 and 754 stories.
Table entries show B's ordered accuracy on **only** those
positions. Subwords excluded here were already known during
language pretraining and could appear during writer training.

| Reader B received | F418 | F430 |
|---|---:|---:|
| MeanA | 0.77% | 0.35% |
| MeanB | 5.31% | 3.30% |
| Recent | 13.03% | 11.08% |
| Joint | 36.80% | 41.04% |
| Predict | 10.35% | 10.50% |

A's own Joint decoder recovered 92.00% and 92.57% of those
same positions. It could learn directly from their labels.
B saw such IDs only as output alternatives during interface
training, so the gap can include suppression of never-correct
labels. These measurements cannot isolate a failure to encode
the words. Joint still helped predict continuations containing
held words in their source.

## From one language model to another

A and B are [F428](../00428-subword-peer/README.md)'s two frozen
TinyStories language models. They share a tokenizer, architecture
and pretraining stream. Their initial weights differ. The question
is whether learning what to transmit with A helps a separate B
reader more than simply averaging embeddings.

A new writer embeds 15 subwords with A. It adds learned
position-specific projections to the mean and a projected last
state from two trainable causal layers copied from A. Normalize
the result and send 256 FP16 components. Provide the sixteenth
subword as an exact ID. The recipient looks it up locally. A
two-layer adapter turns the pair into two positions and the
reader predicts eight targets, receiving each true subword after
scoring it. A separate decoder can predict all 15 source IDs in
order from only the first vector. No original source ID, final
literal or true preceding answer enters this decoder.

The message uses 514 bytes with a two-byte literal. The original
16 IDs require only 32 bytes. This saves **reader positions**,
at a cost in stored bytes and additional work to write a message.

* **Joint** trains the writer and A's adapter on continuation.
  Add one quarter of the mean cross-entropy for reconstructing
  the 15 words. **Predict** has identical initial writer and
  forecast weights and trains without reconstruction.
* Freeze each writer, set aside its A heads and train B's fresh
  forecast adapters and independent reconstruction heads.
  B cannot change either writer. Compare the same listener
  training with **MeanA**, **MeanB** and **Recent**. Recent
  averages B's embeddings with a four-ID half-life. Match the
  first slot's RMS to MeanB before rounding.
* Writer training uses the first 210 million subwords. Listener
  training starts at 212 million. Sample different 24-ID offsets
  without replacement, on an eight-ID grid. Within a region
  some windows overlap. Exclude line breaks and starts matching
  the first eight IDs of any evaluation or pilot source.
* Hold 476 subword types out of all listener training examples.
  Both language models already had them in their vocabularies.
  They remain available to the writer and in the output tables.
  Report reconstruction on held positions separately from
  forecasting when such an ID occurs in the summary.

## Two syntax controls blocked before training

The full-text B reader had to choose *was* and *were* correctly
for both variants of a pair. Each pair had identical bags of
words and matched final three IDs. The two relevant nouns swapped
positions. Both setups failed the same 40% floor on 2,048 pairs.

| Probe | Both right | Individual accuracy |
|---|---:|---:|
| Intervening noun, such as “The boy near the trees” | 21.92% | 60.96% |
| Relative clause, such as “The boy who came back” | 0.39% | 50.20% |

With a nearer noun, Full was correct 99.51% when its number
agreed with the subject and 22.41% otherwise. With the relative
clause only eight pairs passed. Each three-ID ending had
exactly balanced labels. These failures concern the uncompressed
reader. No syntax claim follows for any learned writer.
The [first log](/home/user/data/research/llm-fundamentals/exp_00440/blocked/original/preflight.log)
and [second log](/home/user/data/research/llm-fundamentals/exp_00440/blocked/clause/preflight.log)
are archived with both setups and their code.

The [separate natural-text qualification](../tasks/00428-subword-courier.md#scope-after-two-blocked-syntax-controls)
retained the original training, panels and thresholds. The actual
writer and listener offsets were identical to the second setup.
Native B replayed [F428](../00428-subword-peer/README.md) exactly.
Full saved 1.8131 and 1.8183 bits per target over displacing
the first 13 IDs while fixing the last three, above the required
0.02 on both panels.

## Repeat and limits

Use source `bbe87c9b` with the F434 archive, its dependencies
and F430. On the RTX 4090 with fresh OUT, run `make test preflight`,
check admission and run `make run verify`. Both writers received
32,768 updates with batch 256. Each listener received 16,384
updates on its own stream in exactly the same order as the
other listeners. The writer has 2,626,048 trainable parameters.
Each fresh B interface has 526,336 forecast and 2,102,528
readback parameters. No gradient passes from B to A.

A's own Joint head scored 3.5077 and 3.2769 bits with 96.13%
and 97.20% ordered accuracy. A's Predict scored 3.5027 and
3.2740 bits. Both writer runs and all five listener runs
cleared the pilot controls at 4,096 steps and again at the
end. On 512 pilot stories each forecast head beat a displaced
message by at least .02 bits and each decoder gained at least
two points in ordered accuracy. Writer loops took 206 and
167 seconds. Listener loops ranged from 85 to 122 seconds,
excluding message preparation and report scoring. Shared
GPU use makes these approximate durations.

Five CPU tests, both development suites and a fresh replay of
all terminal models passed. An independent CPU audit checked
training windows, held types, sample logits, costs, eligibility,
ordered accuracy, paired intervals and both decisions. The
closed exam stayed sealed.

This is learned communication with millions of supervised
examples on shared text. It cannot establish a shared language,
spontaneous interpretation or generalization beyond TinyStories.
The next step is to give B several consecutive messages and
test whether the earliest ones help at all.
