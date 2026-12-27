# F00062 · Can 20,000 tiny Transformers retain more than 200?

**Complete · 2026-12-27** · [Plan](../tasks/00049-private-transformers.md) · [Decoder](../dev/private_decoder.py) · [Training](../dev/private_transformers.py) · [Makefile](Makefile)

**20,000 private Transformers beat 200 on both final tests. The earlier
20,000 feed-forward networks still did better.** More routes reduced
forgetting overall, but the larger bank lost more ground where the two
texts shared a four-character ending.

[Inspect predictions and attention](/home/user/data/research/llm-fundamentals/exp_00062/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00062/summary.json) · [CPU audit](/home/user/data/research/llm-fundamentals/exp_00062/audit.json)

## One complete Transformer per route

[F00042](../00042-small-networks/README.md) used independent feed-forward
networks (MLPs) with 3,931 parameters. We gave each route a complete
**3,935-parameter decoder Transformer**. One active model predicts each
next character. The learned parameters and the optimizer belong entirely
to that model. Every route starts with identical numbers in separate
storage. No weights are tied and there is no dropout.

| Component | Private parameters |
| --- | ---: |
| 27 symbols and eight positions, width 16 | 560 |
| Query, key, value and attention output, one head | 1,088 |
| GELU feed-forward layer, 16 to 52 to 16 | 1,732 |
| Two pre-normalizations and final LayerNorm | 96 |
| Output projection to 27 characters | 459 |
| **Total per Transformer** | **3,935** |

Only the last position predicts a target. In this single causal block
its query attends to keys and values from all eight inputs. We compute
the attention output, feed-forward layer and logits at the last position
only. Earlier queries would have no path to those logits. This shortcut
depends on having one block.

The fixed routing table shuffles all 531,441 possible four-character
endings with seed 2742. Each of 20,000 models receives 26 or 27 types.
The smaller bank groups every 100 consecutive model IDs together.
The answer and source identity never enter the routing decision.
This balances possible endings. Actual traffic depends on their frequency.

## Matched training

We used [F00033](../00033-matched-writing/README.md)'s normalized Tiny
Shakespeare (S) and GPT-4 TinyStories (G). Each position has eight
preceding lowercase letters or spaces from the same split. Each arm
sees four passes of S then four of G. Each pass shuffles 786,425 targets
and uses batches of 128 targets. The last of 6,144 batches has 121 targets. Every represented
model takes one Adam step on the mean of its own losses in the batch.
Unrepresented models keep their weights, moments and clocks. Learning
rate 0.003, betas 0.9 and 0.99, epsilon 1e-8. No weight decay or clipping.

The two banks use the same shuffles and per-model optimizer schedule
as their F00042 counterparts. The 200-model bank stores 787,000
parameters, 3.00 MiB in float32. The 20,000-model bank stores 78,700,000,
300.22 MiB. Training adds two moment arrays, an integer clock per model
and temporary computation. We compared different storage budgets at a
fixed number of active predictors. A larger bank also takes more local
optimizer steps and separates more contexts.

## What changed after stories?

Each open test contains 65,529 targets. Lower bits per character are better.
The first two rows are the new Transformers. S1 and S4 are Shakespeare
scores after one and four passes on S. G1 and Final G are story scores
after one and four passes on G. Final S uses the same checkpoint as Final G.
S loss is the increase from S4 to Final S. The last column averages both
final tests equally.

| Predictor | S1 | S4 | G1 | Final G | Final S | S loss | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 Transformers | 2.82409 | 2.66819 | 1.81516 | 1.74076 | 3.49822 | +0.83003 | 2.61949 |
| 20,000 Transformers | 2.67131 | 2.53186 | 1.60917 | 1.52795 | 3.26004 | +0.72818 | 2.39400 |
| 1 MLP | 2.96870 | 2.92568 | 2.41392 | 2.36644 | 3.37949 | +0.45381 | 2.87296 |
| 200 MLPs | 2.62614 | 2.75241 | 1.64495 | 1.63548 | 4.20501 | +1.45260 | 2.92024 |
| 20,000 MLPs | 2.80171 | 2.49674 | 1.61138 | 1.47809 | 3.12160 | +0.62485 | 2.29984 |
| Counts | 2.46891 | 2.51873 | 1.86073 | 1.71224 | 2.57153 | +0.05280 | 2.14189 |

**The larger Transformer bank passed all three growth criteria.** It could
cost up to 0.05 on S at the switch and on final G. It saved 0.13633 and
0.21280 respectively. On final S it had to save 0.05 and saved 0.23818.
Of that final lead, 0.13633 was already present at the switch. The
remaining 0.10184 came from a smaller increase in loss.

At 20,000 routes the earlier MLPs beat these Transformers by 0.13844 on
final S and 0.04986 on final G. With 200 routes the result was mixed.
The Transformers saved 0.70680 on final S and cost 0.10528 on final G.
Counts, a cumulative four-character table with 0.1 added per answer,
achieved the best final S and equal-weight mean. The count and MLP
results are the original F00042 measurements.

| Training completed | 200 on S | 200 on G | 20,000 on S | 20,000 on G |
| --- | ---: | ---: | ---: | ---: |
| Before training | 4.97084 | 4.89138 | 4.97084 | 4.89138 |
| Shakespeare 1 | 2.82409 | 2.88258 | 2.67131 | 2.79073 |
| Shakespeare 4 | 2.66819 | 2.78323 | 2.53186 | 2.68802 |
| Stories 1 | 3.29698 | 1.81516 | 2.88719 | 1.60917 |
| Stories 4 | 3.49822 | 1.74076 | 3.26004 | 1.52795 |

No early stop triggered. Both banks beat the uniform 4.75489 bits per
character by the first pass on each source. After the first story pass,
three more passes improved story prediction by 0.08122 for 20,000 and
cost 0.37285 on Shakespeare. Mean pre-update training loss fell
from 1.77061 to 1.35647 on stories for this bank.

## Which memories benefited?

A four-character ending always chooses the same route. We grouped S
test positions by the exposure of the assigned **model in the larger
bank** during G training. Both columns use these same groups. In the first
group only the smaller bank updated the corresponding predictor. In the
second, the larger bank updated it on other endings. The last three groups
all share the final four characters with at least one G training example.

Positive changes mean worse S predictions. The last column weights the
larger bank's change by each group's fraction of all S targets. Repeated
positions count separately.

| Story training overlap | Targets | 200 change | 20,000 change | 20,000 contribution |
| --- | ---: | ---: | ---: | ---: |
| No G updates to model | 4,130 | +1.72339 | +0.00000 | +0.00000 |
| Same model only | 3,630 | +1.74907 | +0.68277 | +0.03782 |
| Same four, new eight | 40,018 | +0.81362 | +0.83977 | +0.51284 |
| Same eight, answer absent | 6,892 | +1.29661 | +1.86730 | +0.19639 |
| Same eight and answer | 10,859 | -0.05265 | -0.11388 | -0.01887 |

**The reduction in forgetting came from the 11.84% of positions whose
four-character ending never appeared in stories.** Those contributed
0.20551 to total loss growth with 200 and 0.03782 with 20,000. Their
0.16769 advantage was partly offset by an extra 0.06584 of loss growth
on the remaining positions. Where the ending appeared in both sources,
20,000 began stronger and still ended stronger, yet lost more ground
per target, 0.78310 versus 0.70841.

The clearest conflict concerns the 6,892 cases where stories contained
the same eight-character input but never the Shakespeare answer. On
these, 20,000 ended worse than 200 by 0.46099. Under fixed dispatch, extra routes still
send identical inputs to the same model. Frequencies and difficulty
also vary across the groups, so the breakdown describes where loss
changed without isolating a cause.

### An example in the viewer

The history `·neighbo` begins with a space. In each Shakespeare training
pass, all 17 occurrences continued with **u**. In each story pass, all
12 continued with **r**. Both spellings went to model 17,356 in the large
bank. Its probability of **u** dropped from 93.15% to 0.53%. After
stories it put 93.60% on **r**. The test answer was **u**.

The viewer shows the first two S positions in each overlap group. It opens
on this spelling example to illustrate conflicting targets. Switch banks
and examples to inspect local training counts, attention at all eight
positions and the predicted next-character distributions. Attention
weights alone do not identify which characters caused a prediction.

## Training traffic

| Bank | Used on S | Used on G | Used on both | Local Adam steps | Median steps per model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 200 | 200 | 200 | 4,469,414 | 21,936.5 |
| 20,000 | 12,821 | 9,995 | 9,201 | 5,929,659 | 24.0 |

In the larger bank, 6,385 models received no updates at all. The busiest
200 handled 26.18% of S and 35.72% of G positions, counting separately
on each source. Exactly 1,442 models saw one position per S pass and
990 saw one per G pass. All 4,130 S targets routed to models untouched
during G retained their losses exactly.

## Scope and verification

These are the same open tests and source texts as F00042. Short histories
can recur across splits. This single seed tests a fixed routing table,
short character histories and one source order. It leaves learned routing, long-form generation,
a reverse-order comparison and generalization to other corpora open.

Run `make test run verify audit page OUT=/tmp/F00062` in this directory
with the F00042 archive under `ROOT`. Training and verification each
use one GPU. Audit uses the separate [CPU reference](../dev/check_private_transformers.py)
with all positions and a triangular attention mask. Saved checkpoints
include inference weights and clocks at the switch and end. Replaying
the run regenerates the optimizer moments.

All 20 tests passed. They covered float32 logits and all gradients against
a complete causal decoder, repeated IDs, independent Adam updates and
inactive state. The end-to-end optimizer comparison used float64 to
avoid amplifying numerical cancellation in the key bias. A separate
float32 check applied identical gradients to both optimizers. Training
used float32 throughout.

A second full GPU run reproduced all held-out losses and training
means. At the four trained checkpoints per bank the parameter, moment
and optimizer clock hashes matched exactly. Every local update count
matched F00042 after every pass.

A CPU audit recomputed all 524,232 predictions across both banks, both
tests and both saved checkpoints. The largest absolute difference was
below 0.00001514 bits. A separate cumulative count calculation reproduced the
baseline means within 0.000000000001. Browser checks covered eight chart
settings and twenty example views at each of three screen widths.
