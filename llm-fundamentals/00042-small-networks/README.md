# F00042 · One, 200 or 20,000 complete predictors?

**Complete · 2026-12-27** · [Plan](../tasks/00029-small-networks.md) · [Model](../dev/independent_mlp.py) · [Training](../dev/small_networks.py) · [CPU check](../dev/check_networks.py) · [Makefile](Makefile)

**20,000 beat 200 on both final tests.** After learning stories the larger bank
scored 3.1216 on Shakespeare versus 4.2050 for 200. It also scored 1.4781 on
stories versus 1.6355. Yet a table of next-character counts retained Shakespeare
better than any neural model. More storage helped these small networks without
eliminating forgetting.

[Type four letters to find the model that receives them](/home/user/data/research/llm-fundamentals/exp_00042/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00042/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00042/audit.txt)

## What is an expert here?

[F00023](../00023-wide-bank/README.md) activated 200 hidden units in a shared
Transformer. Here every active expert is a complete feed-forward character model.
It reads eight preceding lowercase letters or spaces, represented as eight
27-way one-hot vectors, uses a hidden layer of 16 units with GELU and predicts
the 27 next-character probabilities. Each model has 3,931 private parameters,
two Adam moment arrays and a local step counter. No shared embedding, head,
attention or other learned component.

The last four characters index a fixed seeded permutation of 531,441 possible
endings. Each of 20,000 routes gets 26 or 27 types. For the 200-network bank
each consecutive group of 100 route IDs becomes one model. The single network
handles all types. Initial numbers and predictions match across banks.
Exactly one model predicts each position. A batch has 128 targets, except the
last at 121. Each represented network takes one local Adam update on the mean
of its own losses. Inactive parameters and optimizer clocks stay fixed.
Rate 0.003, betas 0.9 and 0.99, epsilon 1e-8, no weight decay or clipping.

## What the models learned

Use the normalized [F00033](../00033-matched-writing/README.md) Shakespeare (S)
and GPT-4 TinyStories (G) streams. Seed 2742. Each arm sees 786,425 target
positions per pass, four passes of S followed by four of G. All use identical
shuffles. Each held-out test has 65,529 targets. Lower bits per character
are better. S loss is the change from the switch to the end. Counts uses
the preceding four characters and cumulative next-character frequencies
with 0.1 added to every possible answer.

| Models | S after 1 | S after 4 | G after 1 | Final G | Final S | S loss |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2.9687 | 2.9257 | 2.4139 | 2.3664 | 3.3795 | +0.4538 |
| 200 | 2.6261 | 2.7524 | 1.6449 | 1.6355 | 4.2050 | +1.4526 |
| 20,000 | 2.8017 | 2.4967 | 1.6114 | 1.4781 | 3.1216 | +0.6249 |
| Counts | 2.4689 | 2.5187 | 1.8607 | 1.7122 | 2.5715 | +0.0528 |

The larger bank learned S more slowly on pass one. By the switch it was 0.2557
better than 200. It scored 0.1574 better on G and 1.0834 better on final S.
All three margins passed the prespecified 0.05 tests. No model stopped early.
Of the final S lead, 0.2557 was already present at the switch and 0.8277 came
from a smaller loss increase. The G lead was already 0.2392 before G training
and shrank to 0.1574. Repeating G from pass one through four improved G by
0.1333 while costing the larger bank another 0.3903 on S.

The 200-model bank got worse on held-out S from pass one to four, while its
pre-update training loss fell from 2.5428 to 1.8460. This is consistent with
overfitting. A smaller increase in loss for the single model came with a much
weaker starting score. Counts still won on final S by 0.5501 against 20,000
and lost on G by 0.2342. An equal-weight mean of final S and G
favored Counts at 2.1419 over the larger bank at 2.2998. A system designed for
both tasks should have to beat that simple memory too.

## Where did the traffic go?

| Models | Total parameters | Used on S | Used on G | Used on both | Median positions S / G per pass | Local Adam updates, all passes |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3,931 | 1 | 1 | 1 | 786,425 / 786,425 | 49,152 |
| 200 | 786,200 | 200 | 200 | 200 | 3,709.5 / 3,454 | 4,469,414 |
| 20,000 | 78,620,000 | 12,821 | 9,995 | 9,201 | 3 / 0 | 5,929,659 |

For 20,000, a total of 6,385 models saw neither text. Exactly 1,442 saw one
training position per S pass and 990 saw one per G pass. The busiest 200
received 26.18% of S traffic and 35.72% of G traffic. Most examples still
visited models exposed to both texts, 94.48% on S and 98.77% on G. Only
4,130 out of 65,529 S test positions used models that never trained on G.
All those losses stayed identical. On the other positions the average loss
increase was 0.6669. This rules out a simple explanation in which most old
examples were isolated on unused networks.

## What still interferes?

A [follow-up recount](../dev/network_overlap.py) grouped all saved S probe
positions by whether G training included the same ending. For the 20,000
networks, 57,769 positions (88.16%) shared their four-letter ending with G.
These positions account for 0.61741 of the 0.62485 increase in overall S loss.
For another 3,630 positions only the assigned model overlapped. They lost
0.13436 each on average, contributing 0.00744 overall. The other 4,130
positions contributed zero.

For 6,892 positions the entire eight-character input also appeared on G,
but never with this answer. Those lost 2.2904 on average. The
10,859 positions with a matching input and answer improved by 0.1955.
These groups differ in frequency and difficulty. This exploratory comparison
suggests testing information from further back to distinguish the same
ending in two contexts. Run `make overlap OUT=/tmp/networks42` to recount.

## Scope and verification

Twenty thousand models use 100 times the neural storage of 200 and take more
total local optimizer steps. The larger bank also separates four-letter
contexts more finely. It never learned which expert to recruit. After both
sources just 2.82% of S test positions and 0.18% of G positions had an unseen
four-character ending. This one seed tests short-context prediction, with
no evidence of coherent story generation or of scaling independent Transformers.
Repeat on a different seed and reverse the order before treating the advantage
as stable.

Run `make test run verify page audit OUT=/tmp/networks42`. The 15 tests cover
repeated IDs, direct comparison with independent Adam models, exact inactivity
and data ordering. Verification retrains every arm, compares state hashes
including optimizer moments, verifies saved weights and per-model clocks at
the switch and end, and checks every held-out loss. The CPU audit expands
the one-hot inputs and unpacks a full model for 800 sampled predictions at
each of three checkpoints or source combinations per bank. All 7,200 agreed
to within 0.0002 bits. The archive stores weights and counters for inference.
Regenerate the training trajectory to recover Adam moments.
