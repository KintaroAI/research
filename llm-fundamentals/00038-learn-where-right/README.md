# F00038 · Let the better predictor learn

**Complete · 2026-12-27** · [Plan](../tasks/00025-learn-where-right.md) · [Code](../dev/winner_learns.py) · [Tests](../dev/test_winner_learns.py) · [Makefile](Makefile)

**Learning changed hands at every real transition and nowhere else. Both orders
still failed.** The model saved as an average made worse predictions after training
on its own returning source. That loss offset most or all of the gain from leaving
the other model alone.

[Watch the switches](/home/user/data/research/llm-fundamentals/exp_00038/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00038/summary.json)

## The comparison

Both models start from [F00037](../00037-second-visit/README.md). The live model
continues AdamW. The saved average gets its own fresh AdamW with a 64-update warm-up
to 0.001. Both predict. After each batch the higher total likelihood wins one full
update. Losers keep their weights and optimizer state unchanged. Prediction weights
use past bytes only, including earlier bytes within the batch. The mechanism never
sees the source. **Keep** is the matched F00037 control that always trains the live
network and keeps the first skill frozen.

Each direction resumes for 173 more updates on the current source. Then the first
returns for 257 and the second for 317. Each update has 16 excerpts of 128 targets
from the same source. The saved branch got all 257 first-return batches and zero
others in each order. It never updated on either 747-batch uninterrupted control.
The two policies had exactly matching control traces and matching prediction losses
through the first returning batch. Two forwards, two optimizer states and one
backward per update were needed. Keep uses one optimizer and only one computation
graph for gradients.

## Before each update

S is normalized Shakespeare. G is normalized TinyStories from the GPT-4 subset.
Each pair of columns compares the same text in bits per byte. Lower is better.
Scores on the training stream include repeated passages.

| Return order | Period | Keep | Routed |
|---|---|---:|---:|
| S then G | First eight S | 2.1393 | 2.1392 |
| S then G | All S | 2.1121 | 2.1769 |
| S then G | First eight G | 2.0368 | 1.5009 |
| S then G | All G | 1.5508 | 1.4906 |
| S then G | Both | 1.8021 | 1.7979 |
| G then S | First eight G | 1.5947 | 1.5918 |
| G then S | All G | 1.5968 | 1.6705 |
| G then S | First eight S | 2.4577 | 2.0014 |
| G then S | All S | 2.0160 | 1.9568 |
| G then S | Both | 1.8283 | 1.8286 |

Benefits over both visits were 0.00424 and −0.00034, below the 0.03 requirement.
Both first-eight checks and the uninterrupted controls passed.

## Held-out probes

At the end of the first return, the cost of routing on the first skill exceeded
the 0.03 allowance in both directions. The second skill at that same point was
well protected. Each score uses 65,536 held-out next-byte targets.

| Order | Update | Keep S | Routed S | Keep G | Routed G |
|---|---:|---:|---:|---:|---:|
| S then G | 430 | 2.4714 | 2.5450 | 2.2209 | 1.5864 |
| S then G | 747 | 2.5004 | 2.5468 | 1.5795 | 1.5713 |
| G then S | 430 | 2.8941 | 2.4826 | 1.6367 | 1.7183 |
| G then S | 747 | 2.4671 | 2.4790 | 1.6541 | 1.7167 |

On its own held-out source, the saved model alone went from 2.5118 to 2.5609
for S and 1.6655 to 1.7339 for G. The best next check is a smaller learning
rate on that copy. The experiment does not establish why resuming is costly.
The fresh optimizer, averaging and update rate could all matter. This was one
seed and two large, homogeneous return visits.

## Checks

Run `make test run verify page OUT=/tmp/winner38` with the F00034, F00036 and
F00037 archives. The 21 tests include tie handling, no update to the loser, prefix
causality and replay of the optimizer calculation. The verifier repeats every
training run, compares both models and optimizers, checks the recorded winner on
each batch, reruns held-out probes and verifies the full summary.
