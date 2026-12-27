# F00039 · Wake the stored model slowly

**Complete · 2026-12-27** · [Plan](../tasks/00026-slow-return.md) · [Code](../dev/slow_return.py) · [Tests](../dev/test_slow_return.py) · [Makefile](Makefile)

**Both orders passed the two-return test.** Reducing just the saved model's rate
by ten improved held-out prediction on its original skill in both cases. The major
benefit over always updating the live model came when the other skill returned.

[Explore the training and probe scores](/home/user/data/research/llm-fundamentals/exp_00039/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00039/summary.json)

## What changed

Same models, starting weights, AdamW states, 64-update warm-up for the restored
copy, shuffled batches and decision rules as [F00038](../00038-learn-where-right/README.md).
The restored model now peaks at 0.0001. The live one stays at 0.001. Both predict,
combining probabilities based on past errors. After the entire batch has been
observed, only the predictor that assigned it higher likelihood learns. Neither
sees the source ID, switch timing or held-out probes during learning.

Each model got the same updates as in F00038. The saved copy got 257 consecutive
batches of its own returning source, and the live one learned on the other 490.
Each batch contains 2,048 next-byte targets. Each uninterrupted control made
747 updates to the live branch and matched F00038 exactly.

## Before learning on each batch

S is normalized Shakespeare. G is a GPT-4 subset of TinyStories. **Keep** is
[F00037](../00037-second-visit/README.md)'s control with one stored model fixed
and updates always going to the live one. **Ordinary** and **Slow** both update
the winner. Results are bits per byte, lower is better.

| Return order | Period | Keep | Ordinary | Slow |
|---|---|---:|---:|---:|
| S then G | First eight S | 2.1393 | 2.1392 | 2.1389 |
| S then G | All S | 2.1121 | 2.1768 | 2.1041 |
| S then G | First eight G | 2.0368 | 1.5009 | 1.4996 |
| S then G | All G | 1.5508 | 1.4906 | 1.4901 |
| S then G | Both | 1.8021 | 1.7979 | 1.7650 |
| G then S | First eight G | 1.5947 | 1.5918 | 1.5930 |
| G then S | All G | 1.5968 | 1.6705 | 1.5869 |
| G then S | First eight S | 2.4577 | 2.0014 | 2.0000 |
| G then S | All S | 2.0160 | 1.9568 | 1.9562 |
| G then S | Both | 1.8283 | 1.8286 | 1.7909 |

Across the 257 and 317 updates on the two returns, benefits over Keep were
0.03713 and 0.03743. Both cleared 0.03 even with equal visit weights (about
0.034 and 0.035). The gains over Ordinary were 0.03289 and 0.03777. The first
eight updates of each return also cleared the noninferiority limit.

## Held-out memory

The stored branch **on its own** improved from 2.5118 to 2.5073 on Shakespeare
and from 1.6655 to 1.6391 on stories. Each row below uses the pair. The largest
endpoint penalty against Keep was 0.02609 in S then G and 0.00496 in G then S.
The limit was 0.03. In the closer case the margin was less than 0.004.

| Order | Update | Keep S | Slow S | Keep G | Slow G |
|---|---:|---:|---:|---:|---:|
| S then G | 430 | 2.4714 | 2.4974 | 2.2209 | 1.5854 |
| S then G | 747 | 2.5004 | 2.4989 | 1.5795 | 1.5703 |
| G then S | 430 | 2.8941 | 2.4753 | 1.6367 | 1.6317 |
| G then S | 747 | 2.4671 | 2.4721 | 1.6541 | 1.6302 |

## Scope and verification

This was one seed, two existing skills, a large homogeneous batch and two long
visits to texts the models had seen before. Two forwards, two optimizers, one
backward per update. No replay buffer. Keep continues training and might itself
be forgetting. A stronger test should compare against freezing both models on
new excerpts and require many correct returns with much less evidence.

Run `make test run verify page OUT=/tmp/slow39` using the F00034, F00036, F00037
and F00038 archives. All 23 tests passed. Verification reruns training, checks
all winning decisions, rates, model and optimizer tensors, and recomputes all
traces, probes and decisions. The live branch traces and final weights matched
F00038. Its S first-visit score is 2.1768 at four decimals. The earlier report's
rounding was corrected here without changing any archived scores.
